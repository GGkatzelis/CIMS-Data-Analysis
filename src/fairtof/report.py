"""Quality report of one processed file: the checks of `evaluation` with figures, as one HTML file.

The file needs nothing else to be opened (the figures are stored inside it).
Drawing needs matplotlib, which is an optional dependency (``pip install fairtof[report]``).
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from urllib.parse import quote

import numpy as np

from fairtof.baseline import DEFAULT_WINDOW
from fairtof.evaluation import LIMITS, isotope_ratio_ok

INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
BLUE_RAMP = ["#84b9f3", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # light to dark, for ordered series
GOOD, SERIOUS = "#0aac23", "#f18a59"


def _limits(ev):
    """The limits an `evaluation.Evaluation` was made with."""
    return ev.limits or LIMITS


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        raise RuntimeError("the report needs matplotlib: pip install matplotlib") from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "axes.titlesize": 10, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": SECONDARY,
        "ytick.color": SECONDARY, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.markersize": 6,
        "figure.dpi": 150, "savefig.bbox": "tight", "text.color": INK,
    })
    return plt


def _png(plt, figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _clipped(axis, x, y, limit, color, label, names=None, marker="o", annotate=True):
    """Plot points; those beyond +-limit are drawn at the edge as triangles and labelled with name and value."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    inside = np.abs(y) <= limit
    axis.plot(x[inside], y[inside], marker, color=color, label=label, markeredgecolor="white", markeredgewidth=1.0)
    for k in np.flatnonzero(~inside & np.isfinite(y)):
        up = y[k] > 0
        axis.plot(x[k], limit if up else -limit, "^" if up else "v", color=color, markeredgecolor="white", markeredgewidth=1.0,
                  clip_on=False)
        if not annotate:
            continue
        text = f"{names[k]} {y[k]:+.0f}" if names is not None else f"{y[k]:+.0f}"
        axis.annotate(text, (x[k], limit if up else -limit), xytext=(4, -9 if up else 5), textcoords="offset points",
                      fontsize=7, color=SECONDARY)


def _figure_calibration(plt, fit, formulas):
    """Per calibration ion: median residual (dot) and the range holding 90 % of the blocks (bar)."""
    residual = fit.calibration_residual_ppm
    labels = [f"{formulas[k]}  ({mass:.3f})" if formulas else f"m/z {mass:.3f}" for k, mass in enumerate(fit.calibrant_masses)]
    rows = np.arange(len(labels))[::-1]
    with np.errstate(all="ignore"):
        low, middle, high = np.nanpercentile(residual, [5, 50, 95], axis=0)
    figure, axis = plt.subplots(figsize=(8, 0.9 + 0.3 * len(labels)))
    axis.axvline(0, color=AXIS, linewidth=0.8)
    axis.hlines(rows, low, high, color=SERIES[0], linewidth=2.5, alpha=0.45)
    axis.plot(middle, rows, "o", color=SERIES[0], markeredgecolor="white", markeredgewidth=1.0)
    axis.set_yticks(rows, labels)
    axis.set_ylim(-0.7, len(labels) - 0.3)
    axis.tick_params(axis="y", colors=INK)
    axis.grid(axis="y", visible=False)
    axis.set(xlabel="residual (ppm)", title="Calibration ions: distance from the fitted mass axis (dot: median, bar: 90 % of the blocks)")
    return _png(plt, figure)


def _figure_calibration_time(plt, fit):
    hours = (fit.time[fit.block_start] - fit.time[0]) / np.timedelta64(1, "h")
    with np.errstate(all="ignore"):
        worst = np.nanmax(np.abs(fit.calibration_residual_ppm), axis=1)
    figure, axis = plt.subplots(figsize=(8, 2.6))
    axis.plot(hours, worst, color=SERIES[0])
    axis.set(xlabel="hours since start of file", ylabel="largest residual (ppm)", ylim=(0, None),
             title="Largest residual among the calibration ions in each block")
    return _png(plt, figure)


def _figure_mass_error(plt, fit, ev):
    free = [p for p in ev.peaks if p.independent]
    limit, edge = _limits(ev)["mass_error_ppm"], 60.0
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.axhspan(-limit, limit, color="#efefef", zorder=0)
    axis.axhline(0, color=AXIS, linewidth=0.8)
    axis.plot(fit.calibrant_masses, np.nanmedian(fit.calibration_residual_ppm, axis=0), "s", color=SERIES[0],
              label="calibration ions (median residual)", markeredgecolor="white", markeredgewidth=1.0)
    _clipped(axis, [p.mass for p in free], [p.mass_error_ppm for p in free], edge, SERIES[1],
             "other strong, separate peaks (measured position)", [p.name for p in free])
    axis.set(xlabel="m/z", ylabel="measured − listed mass (ppm)", ylim=(-edge * 1.08, edge * 1.08),
             title=f"Mass error across the mass range (grey band: ±{limit:g} ppm)")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _png(plt, figure)


def _figure_resolution(plt, fit, ev):
    model = fit.peak_shape.model
    free = [p for p in ev.peaks if p.independent and np.isfinite(p.resolution)]
    low = min(fit.masses.min(), model.masses.min())
    grid = np.geomspace(low, fit.masses.max(), 200)
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.plot(grid, model.resolution(grid), color=SERIES[0], label="assumed in the fit")
    axis.plot(model.masses, model.resolutions, "s", color=SERIES[0], label="peak-shape ions", markeredgecolor="white",
              markeredgewidth=1.0)
    axis.plot([p.mass for p in free], [p.resolution for p in free], "o", color=SERIES[1], label="other strong, separate peaks",
              markeredgecolor="white", markeredgewidth=1.0)
    axis.set(xlabel="m/z", ylabel="resolution  m / FWHM", title="Peak width: measured against assumed")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _png(plt, figure)


def _figure_shapes(plt, fit):
    model = fit.peak_shape.model
    figure, axis = plt.subplots(figsize=(8, 3.2))
    colors = [BLUE_RAMP[int(round(i * (len(BLUE_RAMP) - 1) / max(len(model.masses) - 1, 1)))] for i in range(len(model.masses))]
    for mass, shape, color in zip(model.masses, model.shapes, colors):
        axis.plot(shape.grid, np.clip(shape.values / shape.values.max(), 1e-5, None), color=color, label=f"m/z {mass:.0f}")
    axis.set(yscale="log", ylim=(1e-4, 1.5), xlabel="distance from the peak centre (FWHM)", ylabel="signal relative to the apex",
             title="Measured peak shape of each peak-shape ion (light to dark: low to high mass)")
    axis.legend(loc="upper right", ncol=2)
    return _png(plt, figure)


def _figure_misfit(plt, ev):
    figure, axis = plt.subplots(figsize=(8, 3.2))
    y = np.clip(ev.unit_misfit * 100, 0, 100)
    for listed, color, label in ((True, SERIES[0], "unit masses with peaks in the list"), (False, SERIES[1], "no peak in the list")):
        pick = ev.unit_listed == listed
        axis.plot(ev.unit_mass[pick], y[pick], "o", color=color, label=label, markersize=5, markeredgecolor="white",
                  markeredgewidth=0.8)
    axis.axhline(_limits(ev)["misfit"] * 100, color=SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
    axis.annotate(f"{_limits(ev)['misfit'] * 100:g} %", (ev.unit_mass.max(), _limits(ev)["misfit"] * 100), xytext=(4, -3),
                  textcoords="offset points", fontsize=7, color=SECONDARY, annotation_clip=False)
    axis.set(xlabel="m/z (whole numbers)", ylabel="signal not reproduced (%)", ylim=(-3, 105),
             title="Share of the signal at each unit mass that the fitted peaks do not reproduce")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _png(plt, figure)


def _example_masses(ev, count=6):
    """Unit masses to show: the strongest with listed peaks, then those with the most signal not reproduced."""
    listed = np.flatnonzero(ev.unit_listed)
    strongest = listed[np.argsort(-ev.unit_signal[listed])][: count // 2]
    lost = ev.unit_signal * ev.unit_misfit
    worst = [k for k in listed[np.argsort(-lost[listed])] if k not in strongest][: count - len(strongest)]
    return [ev.unit_mass[k] for k in sorted(list(strongest) + worst)]


def _figure_examples(plt, fit, ev, peak_list):
    chosen = _example_masses(ev)
    if not chosen:
        return None
    cal, scale = fit.calibration, fit.counts_to_cps
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    for axis, nominal in zip(axes.ravel(), chosen):
        a, b = int(cal.bin(nominal - 0.25)), int(cal.bin(nominal + DEFAULT_WINDOW[0])) + 1
        mz = cal.mass(np.arange(a, b))
        data = fit.mean_spectrum[a:b] * scale
        fitted = (fit.mean_model[a:b] + fit.mean_baseline[a:b]) * scale
        axis.plot(mz, data, color=INK, linewidth=1.0, label="measured (file average)")
        axis.plot(mz, fitted, color=SERIES[0], label="fitted peaks + baseline")
        axis.plot(mz, data - fitted, color=SERIES[1], linewidth=1.0, label="measured − fitted")
        for mass in fit.masses[(fit.masses > mz[0]) & (fit.masses < mz[-1])]:
            axis.axvline(mass, color=AXIS, linewidth=0.8, zorder=0)
        k = int(np.flatnonzero(ev.unit_mass == nominal)[0])
        axis.set_title(f"m/z {nominal:.0f}: {ev.unit_misfit[k] * 100:.0f} % not reproduced", fontsize=9)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    for axis in axes.ravel()[len(chosen):]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("m/z")
    for axis in axes[:, 0]:
        axis.set_ylabel("cps per bin")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return _png(plt, figure)


def _figure_baseline_level(plt, ev):
    figure, axis = plt.subplots(figsize=(8, 3.0))
    ok = ev.node_baseline > 0
    axis.plot(ev.node_mass[ok], ev.node_baseline[ok], color=SERIES[0])
    axis.set(yscale="log", xlabel="m/z", ylabel="baseline (cps per bin)", title="Baseline level across the mass range (file average)")
    return _png(plt, figure)


def _figure_baseline_excess(plt, ev):
    edge = 30.0
    figure, axis = plt.subplots(figsize=(8, 3.2))
    order = np.argsort(ev.node_mass)
    band = 2 * 100 * ev.node_expected[order]
    axis.fill_between(ev.node_mass[order], -band, band, color="#efefef", zorder=0, linewidth=0)
    axis.axhline(0, color=AXIS, linewidth=0.8)
    for clean, color, label in ((True, SERIES[0], "windows without fitted peaks"), (False, SERIES[1], "windows reached by fitted peaks")):
        pick = (ev.node_clean == clean) & np.isfinite(ev.node_excess)
        if pick.any():
            _clipped(axis, ev.node_mass[pick], 100 * ev.node_excess[pick], edge, color, label, annotate=False)
    for line in axis.lines:
        line.set_markersize(4)
    axis.set(xlabel="m/z", ylabel="mean signal − baseline (% of baseline)", ylim=(-edge * 1.08, edge * 1.08),
             title="Peak-free windows: mean signal against the baseline\n(grey: twice the counting scatter; triangles: beyond the scale)")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _png(plt, figure)


def _figure_baseline_time(plt, fit):
    hours = (fit.time[fit.block_start] - fit.time[0]) / np.timedelta64(1, "h")
    wanted = [m for m in (30, 60, 100, 150, 250, 400) if fit.baseline_masses.min() <= m <= fit.baseline_masses.max()]
    figure, axis = plt.subplots(figsize=(8, 3.2))
    for mass, color in zip(wanted, BLUE_RAMP):
        k = int(np.argmin(np.abs(fit.baseline_masses - mass)))
        axis.plot(hours, np.clip(fit.baseline_nodes[:, k] * fit.counts_to_cps, 1e-9, None), color=color,
                  label=f"m/z {fit.baseline_masses[k]:.1f}")
    axis.set(yscale="log", xlabel="hours since start of file", ylabel="baseline (cps per bin)",
             title="Baseline during the file at selected masses (light to dark: low to high mass)")
    axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _png(plt, figure)


def _figure_noise(plt, ev):
    pick = [p for p in ev.peaks if p.mean_cps > 0 and np.isfinite(p.noise_ratio)]
    figure, axis = plt.subplots(figsize=(8, 3.2))
    low, high = _limits(ev)["noise_ratio"]
    axis.axhspan(low, high, color="#efefef", zorder=0)
    axis.axhline(1, color=AXIS, linewidth=0.8)
    axis.plot([p.mean_cps for p in pick], np.clip([p.noise_ratio for p in pick], 0, 4), "o", color=SERIES[0], markersize=5,
              markeredgecolor="white", markeredgewidth=0.8)
    axis.set(xscale="log", ylim=(0, 4.1), xlabel="file-average signal of the peak (cps)", ylabel="scatter / counting uncertainty",
             title=f"Scatter of each time series against its counting uncertainty (grey band: {low:g} to {high:g})")
    return _png(plt, figure)


def _table(header, rows, numeric=()):
    cells = "".join(f"<th{' class=n' if i in numeric else ''}>{html.escape(h)}</th>" for i, h in enumerate(header))
    body = "".join("<tr>" + "".join(f"<td{' class=n' if i in numeric else ''}>{c if str(c).startswith('<span') else html.escape(str(c))}</td>"
                                    for i, c in enumerate(row)) + "</tr>" for row in rows)
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"


def _candidates_table(candidates, selection):
    rows = [(formula, f"{mass:.4f}", '<span class="s good">\u2713 used</span>' if used else '<span class="s info">\u2013 not used</span>',
             remark, _number(ions, ".3g"), _number(resolution, ".0f"), _number(offset, "+.1f"))
            for formula, mass, used, remark, ions, resolution, offset in zip(
                candidates, selection.masses, selection.used, selection.remark, selection.ions, selection.resolution,
                selection.offset_ppm)]
    return ("<p>The calibration ions were chosen for this file from the candidates in the settings: an ion is used if it is "
            "present, strong, of normal width and on the mass axis that the others define. "
            f"{int(selection.used.sum())} of {len(rows)} qualified.</p><div class=wrap>"
            + _table(["Candidate", "m/z", "", "Why not", "ions per block", "resolution", "offset (ppm)"], rows, numeric=(1, 4, 5, 6))
            + "</div>")


def _status(passed, informative):
    if passed is None:
        return '<span class="s none">○ not tested</span>'
    if informative:
        return '<span class="s info">– for information</span>'
    return '<span class="s good">✓ within limit</span>' if passed else '<span class="s look">⚠ look at this</span>'


def _number(value, pattern):
    return "" if not np.isfinite(value) else format(value, pattern)


_STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1000px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:36px 0 6px} p{line-height:1.5;margin:6px 0 10px}
.sub{color:#666}
section{background:#fff;border:1px solid #e7e7e7;border-radius:8px;padding:14px 18px;margin-top:14px}
img{max-width:100%;height:auto;display:block;margin:8px 0}
table{border-collapse:collapse;font-size:13px;width:100%;margin:8px 0} th,td{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid #e7e7e7;vertical-align:top}
th{color:#666;font-weight:600} .n{text-align:right;font-variant-numeric:tabular-nums}
.s{white-space:nowrap;font-weight:600} .good{color:#006c10} .look{color:#a8430f} .info,.none{color:#666;font-weight:400}
.wrap{overflow-x:auto} details{margin:6px 0} summary{cursor:pointer;color:#666}
"""


def write_report(path, title, fit, peak_list, evaluation, calibration_ions=(), unexplained=None, doubtful=None,
                 candidates=(), selection=None, landing="", fits=""):
    """Write the quality report of one file as HTML; return the path.

    ``title`` names the raw file. ``calibration_ions`` are the formulas of the
    calibration ions, for the legend. ``unexplained`` (from
    `diagnostics.unexplained_signal`) and ``doubtful`` (from
    `diagnostics.peak_checks`), if given, are summarised too. ``candidates`` and
    ``selection`` (formulas and `masscal.CalibrantSelection`) add the table of ions
    that were offered as calibration ions and which of them qualified. ``landing``
    (from `overview.landing_html`) is the first screen: what the file provides, in the
    form that is the same for every file; with it the table of all checks is folded.
    ``fits`` names the page beside the report that shows every unit mass with its fitted
    peaks (`fitpage.write_fits`); the report links to it.
    """
    plt = _pyplot()
    ev = evaluation
    out = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{html.escape(title)} quality report</title>"
           f"<style>{_STYLE}</style></head><body><main>",
           f"<h1>Quality report</h1><p class=sub>{html.escape(title)} &middot; {len(fit.time)} spectra, "
           f"{np.datetime_as_string(fit.time[0], unit='s')} to {np.datetime_as_string(fit.time[-1], unit='s')} UTC &middot; "
           f"{len(fit.masses)} peaks fitted</p>"]

    def image(data, text):
        return f'<img alt="{html.escape(text)}" src="data:image/png;base64,{data}">' if data else ""

    rows = [(c.step, c.question, c.result, c.limit, _status(c.passed, c.limit == "for information")) for c in ev.checks]
    looks = sum(1 for c in ev.checks if c.passed is False)
    checks = "<div class=wrap>" + _table(["Step", "Check", "Result", "Limit", ""], rows) + "</div>"
    out.append(landing + "<section><h2 style='margin-top:4px'>" + ("All checks" if landing else "Summary") + "</h2>"
               f"<p>{looks} of {len(ev.checks)} checks need a look. All numbers come from this file alone; no reference result "
               "is used. The signal is in ions counted per second, without correction for duty cycle or transmission. "
               "The limits are first choices.</p>"
               + (f"<details><summary>Table: every check of this file</summary>{checks}</details>" if landing else checks) + "</section>")

    out.append("<section><h2 style='margin-top:4px'>Mass calibration and mass assignment</h2>"
               "<p>The calibration ions define the mass axis, so their residuals only show that the axis fits them. The "
               "independent test is the position of strong peaks that were not used: a peak far from zero is either not the "
               "ion the list says, or has a neighbour that is missing from the list.</p>"
               + image(_figure_calibration(plt, fit, list(calibration_ions)), "Calibration residuals per ion")
               + image(_figure_calibration_time(plt, fit), "Largest calibration residual during the file")
               + (_candidates_table(candidates, selection) if selection is not None else "")
               + image(_figure_mass_error(plt, fit, ev), "Mass error against m/z"))
    free = [p for p in ev.peaks if p.independent]
    out.append("<details><summary>Table: strong, separate peaks</summary><div class=wrap>" + _table(
        ["Peak", "m/z", "cps", "mass error (ppm)", "resolution", "assumed", "not reproduced (%)"],
        [(p.name, f"{p.mass:.4f}", f"{p.mean_cps:.3g}", f"{p.mass_error_ppm:+.1f}", _number(p.resolution, ".0f"),
          f"{p.resolution_assumed:.0f}", _number(p.misfit * 100, ".1f")) for p in free], numeric=range(1, 7))
        + "</div></details></section>")

    out.append("<section><h2 style='margin-top:4px'>Peak shape and resolution</h2>"
               "<p>The fit takes shape and width from the peak-shape ions and interpolates between them. Other strong peaks "
               "should have the same width; a peak that is clearly wider (lower resolution) is usually two peaks.</p>"
               + image(_figure_resolution(plt, fit, ev), "Resolution against m/z")
               + image(_figure_shapes(plt, fit), "Peak shapes") + "</section>")

    lost = ev.unit_signal * ev.unit_misfit
    worst = [k for k in np.argsort(-lost) if ev.unit_listed[k]][:12]
    missing = [k for k in np.argsort(-ev.unit_signal) if not ev.unit_listed[k]][:12]
    out.append("<section><h2 style='margin-top:4px'>Peak fit</h2>"
               "<p>For each whole-number mass, the fitted peaks and baseline are compared with the file-average spectrum. "
               "&ldquo;Not reproduced&rdquo; is the summed absolute difference beyond counting noise, as a share of the "
               "signal. It rises when a peak is missing from the list, when a listed mass is wrong, or when the peak shape "
               "does not match.</p>"
               + image(_figure_misfit(plt, ev), "Share of signal not reproduced per unit mass")
               + image(_figure_examples(plt, fit, ev, peak_list), "Measured and fitted spectrum at six unit masses")
               + "<p class=sub>Shown are the three strongest unit masses with listed peaks and the three with the most signal "
               "not reproduced, in order of mass. Vertical lines: listed peaks.</p>"
               + (f'<p><a href="{quote(fits)}">Every unit mass with the fitted peak of each formula</a> (a page of its own beside this report).</p>'
                  if fits else "")
               + "<details open><summary>Table: unit masses with listed peaks and the most signal not reproduced</summary><div class=wrap>"
               + _table(["m/z", "signal (cps)", "not reproduced (%)", "not reproduced (cps)", "net left over (%)"],
                        [(f"{ev.unit_mass[k]:.0f}", f"{ev.unit_signal[k]:.3g}", f"{ev.unit_misfit[k] * 100:.1f}", f"{lost[k]:.3g}",
                          f"{ev.unit_leftover[k] * 100:+.1f}") for k in worst], numeric=range(0, 5))
               + "</div></details><details><summary>Table: strongest unit masses without any peak in the list</summary><div class=wrap>"
               + _table(["m/z", "signal (cps)"], [(f"{ev.unit_mass[k]:.0f}", f"{ev.unit_signal[k]:.3g}") for k in missing],
                        numeric=(0, 1)) + "</div></details>")
    if unexplained is not None or doubtful is not None:
        parts = []
        if unexplained is not None:
            parts.append(f"{len(unexplained)} places with unexplained signal ({sum(u.cps for u in unexplained):.0f} cps in total)")
        if doubtful is not None:
            parts.append(f"{sum(1 for c in doubtful if c.remarks)} of {len(doubtful)} peaks marked doubtful")
        out.append(f"<p>Review lists written with this file: {'; '.join(parts)}.</p>")
    out.append("</section>")

    out.append("<section><h2 style='margin-top:4px'>Baseline</h2>"
               f"<p>The baseline is measured between {DEFAULT_WINDOW[0]:g} and {DEFAULT_WINDOW[1]:g} above each whole-number mass, "
               "as the median of eight parts of that range. The test compares it with the plain mean of the same range: a "
               "baseline that is too low or too high shows as a difference away from zero.</p>"
               + image(_figure_baseline_excess(plt, ev), "Mean signal against baseline in the peak-free windows")
               + image(_figure_baseline_level(plt, ev), "Baseline level against m/z")
               + image(_figure_baseline_time(plt, fit), "Baseline during the file") + "</section>")

    out.append("<section><h2 style='margin-top:4px'>Uncertainty</h2>"
               "<p>Each value has a counting uncertainty. If it is right, the point-to-point scatter of a steady time series "
               "equals it (ratio 1). Higher values mean real fast changes of the signal or an uncertainty that is too small.</p>"
               + image(_figure_noise(plt, ev), "Scatter against counting uncertainty") + "</section>")

    if ev.isotope_ratios:
        out.append("<section><h2 style='margin-top:4px'>Isotopes</h2>"
                   "<p>Where the list holds an ion and an isotope peak of the same ion, both are fitted freely and their ratio "
                   "can be compared with natural abundance. A ratio that is too high means the isotope peak also collects "
                   "signal of another ion.</p><div class=wrap>"
                   + _table(["Isotope peak", "Main peak", "measured", "±", "natural", "difference (%)", ""],
                            [(r.heavy, r.light, f"{r.measured:.4f}", f"{r.uncertainty:.4f}", f"{r.expected:.4f}",
                              f"{(r.measured / r.expected - 1) * 100:+.1f}", _status(isotope_ratio_ok(r, _limits(ev)["isotope_ratio"]), False))
                             for r in ev.isotope_ratios], numeric=range(2, 6)) + "</div></section>")
    out.append("</main></body></html>")
    Path(path).write_text("".join(out), encoding="utf-8")
    return Path(path)
