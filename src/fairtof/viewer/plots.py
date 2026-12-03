"""The figures of the viewer, drawn on a matplotlib figure from a `results.Result`.

Nothing here knows about windows: each function takes a `matplotlib.figure.Figure`,
clears it and draws. The viewer puts the figures on screen; they can as well be
saved to a file from a script::

    from matplotlib.figure import Figure
    from fairtof.results import Result
    from fairtof.viewer import plots

    figure = Figure(figsize=(9, 5))
    plots.draw_unit_mass(figure, Result.open("file.fairtof.nc"), 59)
    figure.savefig("mz59.png", dpi=150)

One colour means one thing in every figure: grey is the measured signal, the dark
line the fit, blue what is in question, orange what it is compared with.
"""

from __future__ import annotations

import warnings

import numpy as np

INK, SECONDARY, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order
BLUE_RAMP = ["#84b9f3", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # light to dark, for ordered series
MAX_PARTS = 7  # peaks drawn in a colour of their own at one unit mass; further ones are drawn together in grey

STYLE = {
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": SECONDARY, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": SECONDARY,
    "ytick.color": SECONDARY, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.markersize": 5,
    "text.color": INK,
}


def _styled(function):
    """Draw with the viewer's style, whatever the style of the session."""
    def wrapper(figure, *arguments, **keywords):
        import matplotlib

        with matplotlib.rc_context(STYLE):
            figure.clear()
            out = function(figure, *arguments, **keywords)
        return out

    wrapper.__doc__, wrapper.__name__ = function.__doc__, function.__name__
    return wrapper


def _note(figure, text):
    """A figure that only says why there is nothing to show."""
    figure.text(0.5, 0.5, text, ha="center", va="center", color=SECONDARY, fontsize=10, wrap=True)


def _times(values):
    return np.asarray(values).astype("datetime64[ms]").astype(object)


def _time_axis(axis):
    import matplotlib.dates as dates

    locator = dates.AutoDateLocator(minticks=3, maxticks=7)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))


def ramp(count):
    """Return ``count`` blues from light to dark (repeating the darkest if there are more than six)."""
    if count <= 1:
        return [BLUE_RAMP[3]] * count
    return [BLUE_RAMP[min(int(round(k * (len(BLUE_RAMP) - 1) / (count - 1))), len(BLUE_RAMP) - 1)] for k in range(count)]


# ── Mass calibration ─────────────────────────────────────────────────────────

@_styled
def draw_calibration(figure, result):
    """Mass error of each calibration ion (in the fit, and left out of it) and the drift of the mass axis."""
    residual = result.calibration_residual
    if residual is None or residual.size == 0:
        return _note(figure, "This file holds no calibration residuals.")
    labels = [f"{name}  ({mass:.3f})" for name, mass in zip(result.calibration_ions, result.calibration_ion_masses)] \
        if result.calibration_ion_masses is not None else list(result.calibration_ions)
    rows = np.arange(len(labels))[::-1]
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.3, "left": 0.2, "right": 0.97,
                                                     "top": 0.82, "bottom": 0.13})
    left.axvline(0, color=AXIS, linewidth=0.8)
    series = [("in the fit", residual, SERIES[0], 0.15)]
    if result.calibration_leave_one_out is not None:
        series.append(("left out of the fit", result.calibration_leave_one_out, SERIES[1], -0.15))
    for label, values, colour, shift in series:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an ion that was used in no block: all nan, drawn as nothing
            low, middle, high = np.nanpercentile(values, [5, 50, 95], axis=0)
        left.hlines(rows + shift, low, high, color=colour, linewidth=2.5, alpha=0.45)
        left.plot(middle, rows + shift, "o", color=colour, markeredgecolor="white", markeredgewidth=1.0, label=label)
    left.set_yticks(rows, labels)
    left.set_xlabel("mass error, ppm (dot: median of the blocks; bar: 90 % of them)")
    left.set_title("Calibration ions")
    left.grid(axis="y", visible=False)
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=2)

    if result.calibration is None:
        right.set_axis_off()
        right.text(0.5, 0.5, "The mass axis of the blocks\nis not in this file.", ha="center", va="center", color=SECONDARY,
                   transform=right.transAxes)
        return None
    first = result.mass_axis(0)
    masses = np.array([30.0, 100.0, 300.0])
    colours = ramp(len(masses))
    for mass, colour in zip(masses, colours):
        shift = [(result.mass_axis(block).mass(first.bin(mass)) / mass - 1.0) * 1e6 for block in range(len(result.calibration))]
        right.plot(_times(result.block_time), shift, color=colour, label=f"m/z {mass:g}")
    right.axhline(0, color=AXIS, linewidth=0.8)
    _time_axis(right)
    right.set_ylabel("shift of the mass axis since the first block, ppm")
    right.set_title("Drift during the file")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=3)
    return None


# ── Baseline and peak shape ──────────────────────────────────────────────────

@_styled
def draw_baseline(figure, result):
    """Baseline against m/z (median and range over the file) and against time at a few masses."""
    if result.baseline is None:
        return _note(figure, "This file does not hold the baseline; process the raw file again to see it.")
    seconds = float(np.median(np.diff(result.time)) / np.timedelta64(1, "s")) if len(result.time) > 1 else np.nan
    left, right = figure.subplots(1, 2, gridspec_kw={"wspace": 0.28, "left": 0.08, "right": 0.97, "top": 0.8, "bottom": 0.15})
    low, middle, high = np.nanpercentile(result.baseline, [5, 50, 95], axis=0)
    left.fill_between(result.baseline_mass, low, high, color=SERIES[0], alpha=0.25, linewidth=0, label="90 % of the blocks")
    left.plot(result.baseline_mass, middle, color=SERIES[0], label="median")
    left.set_yscale("log")
    left.set_xlabel("m/z")
    left.set_ylabel("ions per bin and spectrum" + (f" ({seconds:.0f} s)" if np.isfinite(seconds) else ""))
    left.set_title("Baseline along the mass axis")
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=2)

    picks = np.unique(np.linspace(0, len(result.baseline_mass) - 1, 5).astype(int)[1:-1])
    for index, colour in zip(picks, ramp(len(picks))):
        right.plot(_times(result.block_time), result.baseline[:, index], color=colour, label=f"m/z {result.baseline_mass[index]:.1f}")
    _time_axis(right)
    right.set_yscale("log")
    right.set_ylabel("ions per bin and spectrum")
    right.set_title("Baseline during the file")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=3)
    return None


@_styled
def draw_shape(figure, result):
    """The peak shape of each shape ion, and the resolution used in the fit against the one measured."""
    left, right = figure.subplots(1, 2, gridspec_kw={"wspace": 0.28, "left": 0.08, "right": 0.97, "top": 0.8, "bottom": 0.15})
    model = result.shape
    for mass, shape, colour in zip(model.masses, model.shapes, ramp(len(model.masses))):
        left.plot(shape.grid, np.clip(shape.values, 1e-5, None), color=colour, label=f"m/z {mass:.1f}")
    left.set_yscale("log")
    left.set_ylim(1e-4, 1.5)
    left.set_xlabel("distance from the peak centre, peak widths (FWHM)")
    left.set_ylabel("height relative to the apex")
    left.set_title("Peak shape of the shape ions")
    left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=4)

    span = np.linspace(min(np.nanmin(result.masses), model.masses.min()), max(np.nanmax(result.masses), model.masses.max()), 200)
    right.plot(span, model.resolution(span), color=INK, label="used in the fit")
    right.plot(model.masses, model.resolutions, "s", color=INK, markeredgecolor="white", markeredgewidth=1.0, label="shape ions")
    measured = result.peak["resolution_measured"]
    seen = np.isfinite(measured)
    if seen.any():
        right.plot(result.masses[seen], measured[seen], "o", color=SERIES[0], markeredgecolor="white", markeredgewidth=1.0,
                   label="measured on strong, separate peaks")
    right.set_xlabel("m/z")
    right.set_ylabel("resolution, m/z over peak width")
    right.set_title("Resolution")
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncols=3)
    return None


# ── One unit mass, one ion ───────────────────────────────────────────────────

def _draw_window(top, bottom, result, low, high, highlight=None):
    """Signal, parts and fit between two masses on ``top``, what is left over on ``bottom``; returns the `Window`."""
    window = result.window(low, high)
    mass = window.mass
    top.fill_between(mass, window.signal, step="mid", color=MUTED, alpha=0.35, linewidth=0, label="signal less baseline")
    # Peaks centred in the range are always shown; those reaching in from outside (tails, isotope peaks)
    # only if they hold a thousandth of the fitted signal here.
    total = max(float(window.fit.sum()), 1e-300)
    order = [name for name in sorted(window.parts, key=lambda name: -window.parts[name].sum())
             if low <= result.masses[result.index(name)] <= high or window.parts[name].sum() >= 1e-3 * total or name == highlight]
    own = sorted(order[:MAX_PARTS], key=lambda name: result.masses[result.index(name)])
    if highlight is not None and highlight in window.parts and highlight not in own:
        own[-1] = highlight
    rest = [name for name in order if name not in own]
    for name, colour in zip(own, SERIES):
        emphasised = highlight is None or name == highlight
        top.plot(mass, window.parts[name], color=colour if emphasised else MUTED, linewidth=1.8 if emphasised else 1.0,
                 label=name, zorder=3 if name == highlight else 2)
    if rest:
        top.plot(mass, sum(window.parts[name] for name in rest), color=MUTED, linewidth=1.0, linestyle=":",
                 label=f"{len(rest)} smaller peaks together")
    top.plot(mass, window.fit, color=INK, linewidth=1.0, linestyle="--", label="fit, all peaks")
    for item in result.unexplained:
        if low <= item["mass"] <= high:
            top.axvline(item["mass"], color=SERIES[7], linewidth=0.8, linestyle=":")
            top.annotate("unexplained", (item["mass"], 1.0), xycoords=("data", "axes fraction"), xytext=(2, -9),
                         textcoords="offset points", fontsize=7, color=SECONDARY)
    top.set_ylabel("ions per second and bin")
    top.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    left_over = window.signal - window.fit
    bottom.axhline(0, color=AXIS, linewidth=0.8)
    bottom.plot(mass, left_over, color=INK, linewidth=0.9, drawstyle="steps-mid")
    bottom.set_ylabel("signal less fit")
    bottom.set_xlabel("m/z")
    reach = max(float(np.nanmax(np.abs(left_over))), 1e-12)
    bottom.set_ylim(-1.15 * reach, 1.15 * reach)
    return window


@_styled
def draw_unit_mass(figure, result, unit_mass, highlight=None):
    """The averaged signal at one whole-number m/z with the part of every fitted peak, and what is left over."""
    if not result.has_averages:
        return _note(figure, "This file does not hold the averaged spectrum; process the raw file again to see the fit.")
    grid = figure.add_gridspec(2, 1, height_ratios=[3.0, 1.0], hspace=0.08, left=0.08, right=0.76, top=0.93, bottom=0.11)
    top = figure.add_subplot(grid[0])
    bottom = figure.add_subplot(grid[1], sharex=top)
    try:
        window = _draw_window(top, bottom, result, unit_mass - 0.3, unit_mass + 0.7, highlight)
    except ValueError as problem:
        figure.clear()
        return _note(figure, str(problem))
    top.tick_params(labelbottom=False)
    listed = result.peaks_at(unit_mass)
    top.set_title(f"m/z {unit_mass:g}: {len(listed)} fitted peak{'s' if len(listed) != 1 else ''}"
                  + ("" if listed else " (the signal here belongs to isotope peaks or is not in the peak list)"))
    return window


@_styled
def draw_ion(figure, result, name):
    """One ion: its time series with the counting uncertainty, and the fit around it in the file average."""
    k = result.index(name)
    grid = figure.add_gridspec(3, 1, height_ratios=[2.2, 3.0, 1.0], hspace=0.5, left=0.08, right=0.76, top=0.94, bottom=0.09)
    series = figure.add_subplot(grid[0])
    times, cps, sigma = _times(result.time), result.cps[:, k], result.sigma[:, k]
    series.fill_between(times, cps - sigma, cps + sigma, color=SERIES[0], alpha=0.25, linewidth=0, label="counting uncertainty")
    series.plot(times, cps, color=SERIES[0], linewidth=1.2, label=name)
    series.axhline(0, color=AXIS, linewidth=0.8)
    _time_axis(series)
    series.set_ylabel("ions per second")
    tied = f" (tied to {result.tied_to[k]})" if result.tied_to[k] else ""
    series.set_title(f"{name}, m/z {result.masses[k]:.4f}{tied}")
    series.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    if not result.has_averages:
        figure.text(0.4, 0.3, "The averaged spectrum is not in this file;\nprocess the raw file again to see the fit.",
                    ha="center", va="center", color=SECONDARY)
        return None
    top = figure.add_subplot(grid[1])
    bottom = figure.add_subplot(grid[2], sharex=top)
    reach = 6.0 * result.fwhm(result.masses[k])
    try:
        window = _draw_window(top, bottom, result, result.masses[k] - reach, result.masses[k] + reach, highlight=name)
    except ValueError:
        return None
    top.tick_params(labelbottom=False)
    top.axvline(result.masses[k], color=SERIES[0], linewidth=0.8, alpha=0.6)
    top.set_title("Fit around the peak, file average")
    return window
