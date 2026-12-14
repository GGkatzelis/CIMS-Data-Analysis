"""Every unit mass of one processed file with its fitted peaks, as one HTML page.

Per unit mass that holds listed peaks: the file-average spectrum, the fitted peak
of every listed formula on its own, their sum with the baseline, and a line at the
mass of each formula. Each picture shows the range the peaks were fitted over and
no more, so that the fit can be judged by eye. The page needs nothing else to be
opened (the pictures are drawn as SVG inside it) and no matplotlib.
"""

from __future__ import annotations

import html
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fairtof.baseline import DEFAULT_WINDOW
from fairtof.fit import PeakFitter

INK, SECONDARY, GRID, FIT = "#191919", "#666666", "#e7e7e7", "#257de0"
PEAKS = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order, by mass within a unit mass
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 460, 250, 50, 10, 30, 24
STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:#191919;background:#fff;line-height:1.45}
main{margin:0 auto;padding:20px 24px 48px} h1{font-size:22px;margin:0 0 4px} .sub{color:#666;margin:0 0 12px}
.all{display:flex;flex-wrap:wrap;gap:14px} .one{flex:1 1 520px;max-width:780px;min-width:0;border:1px solid #e4e4e0;border-radius:6px;padding:8px 10px;content-visibility:auto;contain-intrinsic-size:460px 360px}
.one h2{font-size:14px;margin:0 0 2px} .one h2 span{font-weight:400;color:#666} .one h2 span.look{color:#a8430f;font-weight:600}
svg{display:block;width:100%;height:auto} svg text{font-size:10px;fill:#666} table{border-collapse:collapse;font-size:12px} td{padding:1px 16px 1px 0;vertical-align:top}
td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap} td.note{color:#666} .key{display:inline-block;width:22px;height:0;border-top:2px solid;vertical-align:middle;margin-right:4px}
.keys span.item{margin-right:16px;white-space:nowrap} input{width:70px;font:inherit}
"""


@dataclass(frozen=True)
class PeakCurve:
    """One listed peak in a picture: its name, m/z, mean ions per second, a note on it ("" if none) and its fitted peak in cps per bin."""

    name: str
    mass: float
    cps: float
    note: str
    values: np.ndarray


@dataclass(frozen=True)
class UnitFit:
    """What is drawn for one unit mass.

    nominal : the whole-number mass.
    mz : m/z of each bin shown: the range over which the peaks of this unit mass were fitted.
    measured, baseline, fitted : file averages per bin in cps: the data, the baseline, and the fitted peaks with the baseline.
    peaks : the listed peaks of this unit mass (`PeakCurve`), by mass; each peak without the baseline, at its mean size over the file.
    other : fitted signal of ``fitted`` that is none of ``peaks``: isotope peaks of lighter ions that are not in the
        list, and tails of peaks of the neighbouring unit masses.
    not_reproduced : share of the signal at this unit mass that the fit does not reproduce (nan if not evaluated).
    """

    nominal: int
    mz: np.ndarray
    measured: np.ndarray
    baseline: np.ndarray
    fitted: np.ndarray
    peaks: tuple
    other: np.ndarray
    not_reproduced: float


def unit_fits(fit, peak_list, isotope_peaks=None, tied=None, half_window=4.0, notes=None, not_reproduced=None):
    """Return the `UnitFit` of every unit mass that holds a fitted listed peak, in order of mass.

    ``fit`` is the `fit.FileFit` of the file; ``isotope_peaks``, ``tied`` and ``half_window`` are those it was made
    with. ``notes`` holds a note per listed peak ("" if none), ``not_reproduced`` maps a unit mass to the share of
    its signal the fit does not reproduce. The peaks are built as the fit builds them, on the bin axis of the file
    averages, each at its mean size over the file.
    """
    masses = np.asarray(peak_list.masses, dtype=float)
    tied = list(tied) if tied is not None else [None] * len(masses)
    free = np.flatnonzero([entry is None for entry in tied])
    satellites = [isotope_peaks[i] if isotope_peaks is not None else [] for i in free]
    n_bins, cal = len(fit.mean_spectrum), fit.calibration
    fitter = PeakFitter(masses[free], cal, fit.peak_shape.model, n_bins, half_window, satellites)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                   # a peak outside the recorded mass range has no value at all
        mean_cps = np.nanmean(fit.cps, axis=0)
    followers = {}
    for index, entry in enumerate(tied):
        if entry is not None:
            followers.setdefault(entry[0], []).append(index)
    pieces = {}                                                          # per listed peak: (first bin, its fitted peak in cps per bin)
    for at, i in enumerate(free.tolist()):
        own = fitter.own_piece(at)
        if own is None or not np.isfinite(mean_cps[i]):
            continue
        pieces[i] = (own[0], own[1] * mean_cps[i])
        for follower in followers.get(i, []):                             # a listed isotope peak that follows this peak
            mass, ratio = min(satellites[at], key=lambda item: abs(item[0] - masses[follower]), default=(None, None))
            piece = fitter.isotope_piece(at, mass, ratio) if mass is not None and abs(mass / masses[follower] - 1.0) < 1e-5 else None
            if piece is not None:
                pieces[follower] = (piece[0], piece[1] * mean_cps[i])
    scale = fit.counts_to_cps
    notes = notes if notes is not None else [""] * len(masses)
    shown = sorted(pieces, key=lambda i: masses[i])
    nominal = np.floor(masses[shown] + 0.2) if shown else np.zeros(0)  # as `evaluation`: a unit mass holds what lies from 0.2 below it
    nominal = np.where(masses[shown] - nominal < DEFAULT_WINDOW[0], nominal, np.nan) if shown else nominal
    out = []
    for unit in np.unique(nominal[np.isfinite(nominal)]).tolist():
        members = [i for i, here in zip(shown, nominal) if here == unit]
        a = max(min(pieces[i][0] for i in members), 0)
        b = min(max(pieces[i][0] + len(pieces[i][1]) for i in members), n_bins)
        curves, total = [], np.zeros(b - a)
        for i in members:
            first, values = pieces[i]
            curve = np.zeros(b - a)
            curve[first - a : first - a + len(values)] = values
            total += curve
            curves.append(PeakCurve(str(peak_list.names[i]), float(masses[i]), float(mean_cps[i]), str(notes[i]), curve))
        out.append(UnitFit(int(unit), np.asarray(cal.mass(np.arange(a, b)), dtype=float), fit.mean_spectrum[a:b] * scale, fit.mean_baseline[a:b] * scale,
                           (fit.mean_model[a:b] + fit.mean_baseline[a:b]) * scale, tuple(curves), fit.mean_model[a:b] * scale - total,
                           float((not_reproduced or {}).get(int(unit), np.nan))))
    return out


def _ticks(low, high, most=4):
    """Round numbers between ``low`` and ``high``, at most ``most`` of them."""
    span = high - low
    if not span > 0:
        return [low]
    step = 10.0 ** np.floor(np.log10(span / most))
    step *= next(factor for factor in (1, 2, 5, 10) if span / (step * factor) <= most)
    return [float(value) for value in np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step]


def _svg(unit):
    """The picture of one unit mass as SVG."""
    x0, x1 = float(unit.mz[0]), float(unit.mz[-1])
    left_over = unit.measured - unit.fitted
    top = max(float(np.max(unit.measured)), float(np.max(unit.fitted)), 1e-30) * 1.04
    bottom = min(0.0, float(np.min(left_over)), float(np.min(unit.measured)))
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    sx = lambda m: LEFT + (np.asarray(m) - x0) / max(x1 - x0, 1e-30) * plot_w
    sy = lambda v: TOP + (top - np.asarray(v)) / (top - bottom) * plot_h
    x = sx(unit.mz)

    def line(values, color, width, title, dash=""):
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, sy(values)))
        return (f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""} '
                f'points="{points}"><title>{html.escape(title)}</title></polyline>')

    parts = [f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="m/z {unit.nominal}: measured and fitted">']
    for value in _ticks(bottom, top / 1.04, 3):
        y = float(sy(value))
        parts.append(f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID if value else "#c2c2c2"}" stroke-width="0.8"/>'
                     f'<text x="{LEFT - 4}" y="{y + 3:.1f}" text-anchor="end">{value + 0.0:.3g}</text>')
    for value in _ticks(x0, x1, 4):
        px = float(sx(value))
        parts.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{HEIGHT - BOTTOM}" y2="{HEIGHT - BOTTOM + 3}" stroke="#c2c2c2"/>'
                     f'<text x="{px:.1f}" y="{HEIGHT - BOTTOM + 13}" text-anchor="middle">{value:.{max(0, int(np.ceil(-np.log10(max(x1 - x0, 1e-9) / 4))))}f}</text>')
    for k, peak in enumerate(unit.peaks):                                  # a line at the mass of each formula, numbered as in the table below
        color, px = PEAKS[k % len(PEAKS)], float(sx(peak.mass))
        high = TOP - 4 - 11 * (k % 2)                                       # neighbours stand at two heights, so that their numbers do not meet
        parts.append(f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{high + 2}" y2="{HEIGHT - BOTTOM}" stroke="{color}" stroke-width="0.9" stroke-dasharray="3 2"/>'
                     f'<text x="{px:.1f}" y="{high}" text-anchor="middle" style="fill:{INK};font-weight:600">{k + 1}</text>')
    if np.any(np.abs(unit.other) > (top - bottom) / plot_h):               # shown where it is more than a pixel high
        parts.append(line(unit.other + unit.baseline, SECONDARY, 1.0, "other fitted signal: isotope peaks of lighter ions, tails of neighbours", "1 2"))
    for k, peak in enumerate(unit.peaks):
        parts.append(line(peak.values + unit.baseline, PEAKS[k % len(PEAKS)], 1.3, f"{k + 1}: {peak.name}, m/z {peak.mass:.4f}, {peak.cps:.3g} ions per second",
                          "5 2" if k >= len(PEAKS) else ""))
    parts.append(line(left_over, "#999999", 0.9, "measured − fitted"))
    parts.append(line(unit.fitted, FIT, 1.6, "fitted: all peaks and the baseline"))
    points = "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.5"/>' for px, py in zip(x, sy(unit.measured)))
    parts.append(f'<g fill="{INK}"><title>measured (file average)</title>{points}</g></svg>')
    return "".join(parts)


def write_fits(path, title, units, limit=None):
    """Write the page of the `UnitFit`s of one file; return the path. ``limit``: the share not reproduced above which a unit mass is pointed out."""
    text = html.escape
    out = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{text(title)} fitted peaks</title><style>{STYLE}</style></head><body><main>",
           f"<h1>The fitted peaks at every unit mass</h1><p class=sub>{text(title)} &middot; {len(units)} unit masses with listed peaks, "
           f"{sum(len(unit.peaks) for unit in units)} peaks</p>",
           "<p>Each picture is the file average at one unit mass, over the range its peaks were fitted on. The peak of every formula is drawn "
           "on its own, at its mean size over the file and standing on the baseline; a numbered line marks the mass of the formula, and the "
           "table below the picture names it. Signal is in ions per second per bin. The pointer on a line says what it is.</p>"
           "<p class=sub>The blue line is the average of the fits of all spectra. A single peak is drawn once, at its mean size and with the peak "
           "shape of the file, so the two differ a little where the mass axis moved during the file; a peak with a negative size is drawn downwards.</p>",
           f"<p class=keys><span class=item><span class=key style='border-top:3px dotted {INK}'></span>measured</span>"
           f"<span class=item><span class=key style='border-color:{FIT}'></span>fitted: all peaks and the baseline</span>"
           f"<span class=item><span class=key style='border-color:{PEAKS[0]}'></span>the peak of one formula</span>"
           "<span class=item><span class=key style='border-color:#999'></span>measured &minus; fitted</span>"
           f"<span class=item><span class=key style='border-top:2px dotted {SECONDARY}'></span>other fitted signal (isotope peaks of lighter ions, tails of neighbours)</span></p>",
           "<p>Go to m/z <input type=number min=0 onchange=\"var e=document.getElementById('m'+this.value);if(e)e.scrollIntoView()\"></p><div class=all>"]
    for unit in units:
        share = "" if not np.isfinite(unit.not_reproduced) else (
            f" &middot; <span{' class=look' if limit is not None and unit.not_reproduced > limit else ''}>{100 * unit.not_reproduced:.0f} % not reproduced</span>")
        rows = "".join(
            f"<tr><td><span class=key style='border-color:{PEAKS[k % len(PEAKS)]}'></span>{k + 1}</td><td>{text(peak.name)}</td>"
            f"<td class=n>{peak.mass:.4f}</td><td class=n>{peak.cps:.3g}</td><td class=note>{text(peak.note)}</td></tr>" for k, peak in enumerate(unit.peaks))
        out.append(f"<div class=one id=m{unit.nominal}><h2>m/z {unit.nominal} <span>&middot; {len(unit.peaks)} peak{'s' if len(unit.peaks) != 1 else ''}</span>{share}</h2>"
                   f"{_svg(unit)}<table><tr><td></td><td class=note>formula</td><td class='n note'>m/z</td><td class='n note'>ions per second</td><td></td></tr>{rows}</table></div>")
    out.append("</div></main></body></html>")
    Path(path).write_text("".join(out), encoding="utf-8")
    return Path(path)
