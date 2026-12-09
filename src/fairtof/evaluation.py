"""Evaluation of a fitted file: how well did each step of the processing work?

Everything here is computed from the file itself, without a reference result:

* mass calibration: residuals of the calibration ions, and - as an independent
  test - the measured position of strong, well separated peaks that were not used
  for the calibration, against the mass of their formula;
* peak shape and resolution: the measured width of the same peaks against the
  width the fit assumed;
* peak fit: how much of the signal around each peak and in each unit-mass interval
  the fitted peaks do not reproduce;
* baseline: the mean signal in the peak-free windows against the baseline, and how
  the baseline changes during the file;
* uncertainties: the scatter of each time series against its counting uncertainty;
* isotopes: the ratio of listed isotope peaks against natural abundance.

`evaluate` returns the numbers and a short list of checks against limits. The
limits are first choices and are meant to be changed with experience.
"""

from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np

from fairtof.baseline import DEFAULT_WINDOW
from fairtof.masscal import leave_one_out_ppm, peak_position
from fairtof.peaklist import isotope_peaks

# Limits of the checks in `evaluate` unless others are given: the defaults of the section [checks] of the settings.
LIMITS = {
    "calibration_ppm": 10.0,  # 95 % of the calibration residuals within this
    "mass_error_ppm": 10.0,  # 90 % of the independent peaks within this
    "mass_trend_ppm": 5.0,  # median mass error of the independent peaks within this
    "resolution_deviation": 0.10,  # median |measured / assumed - 1| of the independent peaks
    "misfit": 0.05,  # signal-weighted share of the signal that the fit does not reproduce
    "baseline_excess": 0.10,  # median relative difference of peak-free signal and baseline
    "noise_ratio": (0.8, 1.3),  # median scatter / counting uncertainty
    "isotope_ratio": 0.05,  # deviation of an isotope ratio from natural abundance
    "source_share": 0.05,  # a peak is beside an ion from the ion source if such ions hold more than this of its unit mass
    "doubtful_share": 0.05,  # peaks that a check speaks against (marked as not to be trusted) hold at most this of the compound signal
}


@dataclass(frozen=True)
class PeakEvaluation:
    """Quality numbers of one peak (nan where they cannot be given).

    mean_cps : file average.
    separation : distance to the nearest listed peak in FWHM.
    independent : strong and well separated, so position and width could be measured.
    mass_error_ppm : measured position minus listed mass (independent peaks only).
    resolution, resolution_assumed : measured m/FWHM and the one used in the fit.
    misfit : share of the signal within 1.5 FWHM that the fit does not reproduce,
        beyond what counting noise explains (sum of absolute differences).
    leftover : net difference data minus fit in the same range, as a share of the signal.
    baseline_share : baseline under the peak relative to the signal in the same range.
    noise_ratio : scatter of the time series (from differences of neighbouring
        points) divided by the counting uncertainty; about 1 if the uncertainty is right.
    """

    name: str
    mass: float
    mean_cps: float
    separation: float
    independent: bool
    mass_error_ppm: float
    resolution: float
    resolution_assumed: float
    misfit: float
    leftover: float
    baseline_share: float
    noise_ratio: float


@dataclass(frozen=True)
class IsotopeRatio:
    """Ratio of two listed peaks that are the same ion with different isotopes."""

    light: str
    heavy: str
    measured: float
    uncertainty: float
    expected: float


@dataclass(frozen=True)
class Check:
    """One line of the summary: what was tested, the result and whether it is within the limit."""

    step: str
    question: str
    result: str
    limit: str
    passed: bool | None  # None: could not be tested


def compound_signal(ev):
    """Signal of the peaks of an `Evaluation` apart from the ions from the ion source and the peaks beside them, in ions per second."""
    apart = ev.beside_source if ev.source_related is None else ev.source_related | ev.beside_source
    return float(sum(max(p.mean_cps, 0.0) for p, out in zip(ev.peaks, apart) if not out and np.isfinite(p.mean_cps)))


def off_their_mass(ev, limit=None):
    """The peaks of an `Evaluation` whose measured position lies further than ``limit`` ppm from the mass of their formula (a mask)."""
    limit = LIMITS["mass_error_ppm"] if limit is None else limit
    return np.array([bool(p.independent and abs(p.mass_error_ppm) > limit) for p in ev.peaks], dtype=bool)


def formula_check(names, problems, mean_cps, named=5):
    """Return the `Check` of the formulas: how many peaks have a formula that cannot exist as written.

    ``problems`` holds, per peak, the reason ("" if nothing speaks against the formula; see
    `peaklist.formula_problem`) and ``mean_cps`` its mean signal. Such a peak is fitted, so that
    its neighbours stay right, and marked as not reported. The check is for information: what is
    marked is left out, so it does not stand against passing on the rest.
    """
    question = f"Can the formula of every peak ({len(names)}) exist?"
    out = [k for k, problem in enumerate(problems) if problem]
    if not out:
        return Check("Formulas", question, "yes", "for information", True)
    signal = np.nan_to_num(np.asarray(mean_cps, dtype=float))
    out.sort(key=lambda k: -signal[k])
    total = float(np.sum(np.clip(signal, 0.0, None)))
    share = float(np.sum(np.clip(signal[out], 0.0, None))) / total if total > 0 else 0.0
    some = ", ".join(f"{names[k]} ({signal[k]:.3g} cps)" for k in out[:named]) + (f" and {len(out) - named} more" if len(out) > named else "")
    return Check("Formulas", question, f"{len(out)} cannot and are not reported ({100 * share:.2g} % of the signal): {some}",
                 "for information", True)


NOT_FOR_DELIVERY = "not for delivery"


def delivery_status(checks):
    """Return what the checks say about passing a result on: "for delivery ..." or "not for delivery: ...".

    A result is marked not for delivery if a check is outside its limit. The mark is a
    statement in the result file; nothing is held back by it.
    """
    outside = [check.step for check in checks if check.passed is False]
    untested = sum(1 for check in checks if check.passed is None)
    note = f"; {untested} could not be tested" if untested else ""
    if not outside:
        return f"for delivery: no check outside its limit{note}"
    steps = ", ".join(dict.fromkeys(outside))
    return f"{NOT_FOR_DELIVERY}: {len(outside)} check{'s' if len(outside) > 1 else ''} outside the limit ({steps}){note}"


@dataclass(frozen=True)
class Evaluation:
    """Result of `evaluate`.

    peaks : one `PeakEvaluation` per peak.
    unit_mass, unit_signal, unit_misfit, unit_leftover, unit_listed : per whole-number
        m/z with significant signal: the signal (cps), the shares the fit does not
        reproduce, and whether the peak list has a peak there at all.
    unit_source : per the same m/z, whether an ion from the ion source lies there or such ions and
        their isotope peaks hold more of the signal than the limit ``source_share`` (None: none named).
    source_related : per peak, True for the ions from the ion source and their listed isotope peaks (None: none named).
    source_share : per peak, the share of the fitted signal at its unit mass that the ions from the
        ion source and their isotope peaks hold (None: none named). A peak that is not one of them
        and has more than the limit beside it is uncertain: see `Evaluation.beside_source`.
    limits : the limits the checks were made with (keys as in `LIMITS`).
    node_mass, node_baseline, node_excess, node_expected, node_clean : per baseline
        window: m/z, baseline (cps per bin), relative difference between the mean
        signal and the baseline, the scatter of that difference expected from
        counting, and whether the window is free of fitted peaks.
    baseline_change : per baseline window, (95th - 5th percentile) / median over the file.
    isotope_ratios : list of `IsotopeRatio`.
    checks : list of `Check`.
    leave_one_out_ppm : mass error of each calibration ion in each block when the mass
        axis is fitted without it, array (n_blocks, n_calibrants); nan where the ion was
        not used in the block or too few ions remain. None if the fit holds no positions.
    """

    peaks: list
    unit_mass: np.ndarray
    unit_signal: np.ndarray
    unit_misfit: np.ndarray
    unit_leftover: np.ndarray
    unit_listed: np.ndarray
    node_mass: np.ndarray
    node_baseline: np.ndarray
    node_excess: np.ndarray
    node_expected: np.ndarray
    node_clean: np.ndarray
    baseline_change: np.ndarray
    isotope_ratios: list
    checks: list
    leave_one_out_ppm: np.ndarray | None = None
    unit_source: np.ndarray | None = None
    limits: dict | None = None
    source_related: np.ndarray | None = None
    source_share: np.ndarray | None = None

    @property
    def beside_source(self):
        """Per peak: True if it is no ion from the ion source but such ions hold more than the limit of its unit mass."""
        if self.source_share is None:
            return np.zeros(len(self.peaks), dtype=bool)
        return ~self.source_related & (self.source_share > (self.limits or LIMITS)["source_share"])


class _Sums:
    """Sums over ranges of bins of the file-average spectrum, its fit and its noise."""

    def __init__(self, fit):
        signal = fit.mean_spectrum - fit.mean_baseline
        residual = signal - fit.mean_model
        variance = np.clip(fit.mean_model + fit.mean_baseline, 0.0, None) * fit.units_per_ion / len(fit.time)

        def running(values):
            return np.concatenate(([0.0], np.cumsum(values)))

        self.n = len(signal)
        self.signal, self.residual, self.absolute = running(signal), running(residual), running(np.abs(residual))
        self.noise_absolute = running(np.sqrt(2.0 / np.pi * variance))  # mean |deviation| of a normal variable
        self.variance, self.baseline, self.model = running(variance), running(fit.mean_baseline), running(fit.mean_model)

    def edges(self, low, high):
        low = np.clip(np.rint(np.nan_to_num(low, nan=0.0)).astype(int), 0, self.n)
        high = np.clip(np.rint(np.nan_to_num(high, nan=0.0)).astype(int), 0, self.n)
        return low, np.maximum(high, low)

    def quality(self, low, high, significance=10.0):
        """Return (signal, misfit, leftover, baseline) for bin ranges; shares are nan without significant signal."""
        a, b = self.edges(low, high)
        signal = self.signal[b] - self.signal[a]
        ok = signal > significance * np.sqrt(self.variance[b] - self.variance[a])
        safe = np.where(ok, signal, 1.0)
        misfit = np.clip((self.absolute[b] - self.absolute[a]) - (self.noise_absolute[b] - self.noise_absolute[a]), 0.0, None)
        leftover = self.residual[b] - self.residual[a]
        return (signal, np.where(ok, misfit / safe, np.nan), np.where(ok, leftover / safe, np.nan),
                self.baseline[b] - self.baseline[a])


def _noise_ratio(cps, sigma):
    """Scatter of each time series, from differences of neighbouring points, over its counting uncertainty."""
    difference = np.diff(cps, axis=0)
    scatter = 1.4826 * np.nanmedian(np.abs(difference - np.nanmedian(difference, axis=0)), axis=0) / np.sqrt(2.0)
    typical = np.nanmedian(sigma, axis=0)
    return np.where(typical > 0, scatter / np.where(typical > 0, typical, 1.0), np.nan)


def isotope_ratios(fit, peak_list, significance=10.0):
    """Compare listed peaks that are the same ion with different isotopes with natural abundance.

    Only pairs in which both peaks are fitted freely and clearly detected are
    compared, and only where the abundances of the isotopes are tabulated.
    """
    mean = np.nanmean(fit.cps, axis=0)
    mean_sigma = np.sqrt(np.nansum(fit.sigma**2, axis=0)) / np.maximum(np.isfinite(fit.sigma).sum(axis=0), 1)
    ratios = []
    for members in peak_list._families().values():
        usable = [(index, abundance, isotopes) for index, abundance, isotopes in members
                  if fit.tied_to[index] < 0 and mean[index] > significance * mean_sigma[index]]
        if len(usable) < 2:
            continue
        first, first_abundance, first_isotopes = usable[0]
        for index, abundance, isotopes in usable[1:]:
            if isotopes == first_isotopes:
                continue
            measured = mean[index] / mean[first]
            uncertainty = measured * np.hypot(mean_sigma[index] / mean[index], mean_sigma[first] / mean[first])
            ratios.append(IsotopeRatio(peak_list.peaks[first].name, peak_list.peaks[index].name, float(measured),
                                       float(uncertainty), float(abundance / first_abundance)))
    return ratios


def source_shares(masses, mean, formulas, satellites, tied_to, source_masses, isotope_threshold=1e-4, same_ppm=1.0):
    """Say for each peak how much of the fitted signal at its unit mass belongs to the ions from the ion source.

    These ions are thousands of times stronger than the compounds measured, so a compound peak
    at the unit mass of one of them, or of one of their isotope peaks, stands on their tails
    and is as uncertain as the shape of those tails. ``satellites`` are the isotope peaks the
    fit added to each peak (``peak_list.isotope_peaks(tied=...)``), ``tied_to`` the main peak of
    each tied peak (-1: fitted freely). A unit mass is everything from 0.2 below to 0.8 above a
    whole number. Returns (related, share): ``related`` is True for the ions at
    ``source_masses`` and their listed isotope peaks; ``share`` is the part of the signal at
    the unit mass of each peak that those and the unlisted isotope peaks hold (negative
    signal counts as none).
    """
    masses, tied_to = np.asarray(masses, dtype=float), np.asarray(tied_to)
    signal = np.clip(np.nan_to_num(np.asarray(mean, dtype=float)), 0.0, None)
    source_masses = np.asarray(list(source_masses), dtype=float)

    def among(mass, others):
        return bool(len(others)) and bool(np.any(np.abs(np.asarray(others) / mass - 1.0) * 1e6 <= same_ppm))

    main = np.array([among(mass, source_masses) for mass in masses], dtype=bool)
    related = main | ((tied_to >= 0) & main[np.clip(tied_to, 0, None)])
    for k in np.flatnonzero(main):
        try:
            heavy = [mass for mass, _ in isotope_peaks(formulas[k], isotope_threshold)]
        except ValueError:
            heavy = []
        related |= np.array([among(mass, heavy) for mass in masses], dtype=bool)
    unit = np.floor(masses + 0.2)
    foreign, own = {}, {}
    for k in range(len(masses)):
        if related[k] and tied_to[k] < 0:
            foreign[unit[k]] = foreign.get(unit[k], 0.0) + signal[k]
        elif not related[k]:
            own[unit[k]] = own.get(unit[k], 0.0) + signal[k]
    for k in np.flatnonzero(main):
        for mass, ratio in satellites[k]:
            place = np.floor(mass + 0.2)
            foreign[place] = foreign.get(place, 0.0) + ratio * signal[k]
    share = np.zeros(len(masses))
    for k in range(len(masses)):
        there = foreign.get(unit[k], 0.0)
        share[k] = there / (there + own.get(unit[k], 0.0)) if there > 0 else 0.0
    return related, share


def evaluate(fit, peak_list, min_cps=5.0, min_separation=3.0, exclude_ppm=1.0, isotope_threshold=1e-4, blanked=(),
             source_masses=(), limits=None, leave_one_out=True):
    """Evaluate a `fit.FileFit` made with ``peak_list``; return an `Evaluation`.

    Position and width are measured for "independent" peaks: file average of at
    least ``min_cps``, at least ``min_separation`` FWHM from the nearest listed peak,
    no isotope peak of another ion of more than 2 % of their size within that
    distance, and neither a calibration ion nor an ion the mass axis follows (within ``exclude_ppm``). A neighbour that
    is missing from the peak list is not excluded: it shows as a mass error.
    A peak that is no ion from the ion source but has such ions, or their isotope peaks, holding more
    than the limit ``source_share`` of its unit mass is not independent either (`source_shares`).
    Unit masses within the m/z ranges ``blanked`` (pairs of low, high) are left out:
    there the instrument suppresses the signal and nothing is to be reproduced.
    ``source_masses`` are the m/z of ions that come from the ion source (reagent ions,
    their clusters, impurities such as O2+ and NO+). Their unit masses are evaluated
    like all others but summed up in a check of their own, together with the unit masses at which
    they or their isotope peaks hold more than the limit ``source_share``: these ions are strong and
    may have another peak shape than the ions formed in the reaction chamber, and
    would otherwise decide the number that is meant for the compounds measured.
    ``limits`` replaces limits of the checks (keys as in `LIMITS`); what is not
    given keeps its default. ``leave_one_out=False`` leaves out the test of the mass
    axis without each calibration ion in turn, which takes a few seconds.
    """
    limits = {**LIMITS, **(limits or {})}
    cal, shape_model, sums = fit.calibration, fit.peak_shape.model, _Sums(fit)
    masses, names = fit.masses, peak_list.names
    mean = np.nanmean(fit.cps, axis=0)
    resolution_assumed = np.asarray(shape_model.resolution(masses), dtype=float)
    fwhm = masses / resolution_assumed
    centre = np.asarray(cal.bin(masses), dtype=float)
    fwhm_bins = np.asarray(cal.bin(masses + fwhm / 2.0) - cal.bin(masses - fwhm / 2.0), dtype=float)

    signal, misfit, leftover, under = sums.quality(cal.bin(masses - 1.5 * fwhm), cal.bin(masses + 1.5 * fwhm))
    noise = _noise_ratio(fit.cps, fit.sigma)
    on_axis = fit.calibrant_masses if fit.followed is None else np.concatenate([fit.calibrant_masses, fit.followed[:, 0]])
    is_calibrant = np.array([np.any(np.abs(on_axis / mass - 1.0) * 1e6 <= exclude_ppm) for mass in masses])
    independent = (mean >= min_cps) & (fit.separation >= min_separation) & ~is_calibrant & (fit.tied_to < 0)
    tied = [None if main < 0 else (int(main), float(ratio)) for main, ratio in zip(fit.tied_to, fit.tied_ratio)]
    all_satellites = peak_list.isotope_peaks(isotope_threshold, tied=tied)
    related = share = None
    if len(list(source_masses)):
        source_masses = list(source_masses)
        related, share = source_shares(masses, mean, [peak.formula for peak in peak_list.peaks], all_satellites, fit.tied_to,
                                       source_masses, isotope_threshold)
        independent &= related | (share <= limits["source_share"])   # a peak on the tails of those ions tests nothing
    for parent, satellites in enumerate(all_satellites):
        for mass, ratio in satellites:
            near = np.abs(masses - mass) < min_separation * fwhm
            near[parent] = False
            independent &= ~(near & (ratio * mean[parent] > 0.02 * mean))
    net = fit.mean_spectrum - fit.mean_baseline
    peaks = []
    for k, mass in enumerate(masses):
        error = measured = np.nan
        if independent[k]:
            position, width = peak_position(net, centre[k], 0.5 * fwhm_bins[k])
            if np.isfinite(position):
                error = (float(cal.mass(position)) / mass - 1.0) * 1e6
                measured = mass / float(cal.mass(position + width / 2.0) - cal.mass(position - width / 2.0))
        peaks.append(PeakEvaluation(
            names[k], float(mass), float(mean[k]), float(fit.separation[k]), bool(independent[k] and np.isfinite(error)),
            float(error), float(measured), float(resolution_assumed[k]), float(misfit[k]), float(leftover[k]),
            float(under[k] / signal[k]) if signal[k] > 0 else np.nan, float(noise[k])))

    # Per whole-number m/z: everything between 0.2 below and 0.4 above it (the rest is baseline window).
    nominal = np.arange(int(np.ceil(masses.min())) - 1, int(np.floor(masses.max())) + 2, dtype=float)
    nominal = nominal[nominal >= 1]
    for low, high in blanked:
        nominal = nominal[(nominal < low) | (nominal > high)]
    unit_signal, unit_misfit, unit_leftover, _ = sums.quality(cal.bin(nominal - 0.2), cal.bin(nominal + DEFAULT_WINDOW[0]))
    keep = np.isfinite(unit_misfit)
    listed = np.array([np.any((masses >= m - 0.2) & (masses < m + DEFAULT_WINDOW[0])) for m in nominal], dtype=bool)
    source_masses = np.asarray(list(source_masses), dtype=float)
    source = np.array([np.any((source_masses >= m - 0.2) & (source_masses < m + DEFAULT_WINDOW[0])) for m in nominal], dtype=bool)
    if share is not None:  # and the unit masses where those ions or their isotope peaks hold more than the limit
        much = np.unique(np.floor(masses + 0.2)[share > limits["source_share"]])
        source |= np.isin(nominal, much)

    # Baseline windows: mean signal against baseline; only windows without fitted peaks are a fair test.
    low, high = sums.edges(cal.bin(fit.baseline_masses - np.mean(DEFAULT_WINDOW) + DEFAULT_WINDOW[0]),
                           cal.bin(fit.baseline_masses - np.mean(DEFAULT_WINDOW) + DEFAULT_WINDOW[1]))
    width = np.maximum(high - low, 1)
    baseline_sum = sums.baseline[high] - sums.baseline[low]
    usable = baseline_sum > 0
    safe = np.where(usable, baseline_sum, 1.0)
    excess = np.where(usable, (sums.signal[high] - sums.signal[low]) / safe, np.nan)
    expected = np.where(usable, np.sqrt(sums.variance[high] - sums.variance[low]) / safe, np.nan)
    clean = usable & ((sums.model[high] - sums.model[low]) < 0.02 * safe)
    typical = np.median(fit.baseline_nodes, axis=0)
    spread = np.percentile(fit.baseline_nodes, 95, axis=0) - np.percentile(fit.baseline_nodes, 5, axis=0)
    change = np.where(typical > 0, spread / np.where(typical > 0, typical, 1.0), np.nan)

    ratios = isotope_ratios(fit, peak_list)
    result = Evaluation(peaks, nominal[keep], unit_signal[keep] * fit.counts_to_cps, unit_misfit[keep], unit_leftover[keep], listed[keep],
                        fit.baseline_masses, baseline_sum / width * fit.counts_to_cps, excess, expected, clean, change,
                        ratios, [], calibration_leave_one_out(fit) if leave_one_out else None,
                        source[keep] if len(source_masses) else None, limits, related, share)
    result.checks.extend(_checks(fit, result, result.leave_one_out_ppm, limits))
    return result


def calibration_leave_one_out(fit):
    """Return the mass error in ppm of each calibration ion, per block, when the axis is fitted without it.

    A calibration ion that takes part in the fit is always reproduced well; left out,
    it is an unknown peak whose true mass is known. The lightest and the heaviest ion
    are then outside the range of the others (extrapolation), so their numbers are
    the largest. Returns None if the fit does not hold the located positions.
    """
    if fit.calibrant_bins is None or not fit.calibration_model:
        return None
    out = np.full(fit.calibrant_bins.shape, np.nan)
    for row, (bins, residual) in enumerate(zip(fit.calibrant_bins, fit.calibration_residual_ppm)):
        used = np.isfinite(residual) & np.isfinite(bins)
        out[row, used] = leave_one_out_ppm(bins[used], fit.calibrant_masses[used], fit.calibration_model)
    return out


def _checks(fit, ev, left_out=None, limits=None):
    """Summarise an `Evaluation` as a list of `Check`."""
    limits = {**LIMITS, **(limits or {})}
    checks = []

    def add(step, question, value, text, limit_text, passed):
        checks.append(Check(step, question, text if np.all(np.isfinite(value)) else "could not be tested", limit_text,
                            bool(passed) if np.all(np.isfinite(value)) else None))

    residual = np.abs(fit.calibration_residual_ppm)
    p95 = np.nanpercentile(residual, 95) if np.any(np.isfinite(residual)) else np.nan
    limit = limits["calibration_ppm"]
    add("Mass calibration", "Do the calibration ions lie on the fitted mass axis?", p95,
        f"95 % of residuals within {p95:.1f} ppm (largest {np.nanmax(residual):.1f} ppm)", f"{limit:g} ppm", p95 <= limit)
    short = int(np.sum(~np.all(np.isfinite(fit.calibration_residual_ppm), axis=1)))
    add("Mass calibration", "In how many blocks of spectra was a calibration ion missing or left out?", short,
        f"{short} of {len(fit.block_start)} blocks", "for information", True)
    low, high = float(np.min(fit.calibrant_masses)), float(np.max(fit.calibrant_masses))
    below, above = fit.masses < low, fit.masses > high
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a peak without any value
        signal = np.nan_to_num(np.nanmean(fit.cps, axis=0))
    share = 100.0 * signal[below | above].sum() / signal.sum() if signal.sum() > 0 else 0.0
    add("Mass calibration", f"How many fitted peaks lie outside the mass range of the calibration ions (m/z {low:.0f} to {high:.0f}), "
        "where the mass axis is carried on untested?", int(below.sum() + above.sum()),
        f"{int(below.sum())} below and {int(above.sum())} above, of {len(fit.masses)} peaks; they hold {share:.1f} % of the fitted signal",
        "for information", True)
    if fit.followed is not None:
        ions = ", ".join(f"m/z {mass:.3f} ({offset:+.0f} ppm)" for mass, offset in fit.followed)
        add("Mass calibration", "Outside that range, through which strong ions is the mass axis made to pass "
            "(with their median distance from the axis of the calibration ions)?", len(fit.followed), ions, "for information", True)
    if left_out is not None:
        inner = np.abs(left_out[:, np.argsort(fit.calibrant_masses)[1:-1]])  # without the two ions at the ends
        p95 = np.nanpercentile(inner, 95) if np.any(np.isfinite(inner)) else np.nan
        ends = np.abs(left_out[:, [int(np.argmin(fit.calibrant_masses)), int(np.argmax(fit.calibrant_masses))]])
        end_text = f"{np.nanmedian(ends):.1f} ppm" if np.any(np.isfinite(ends)) else "not testable"
        limit = limits["calibration_ppm"]
        add("Mass calibration", "How well is a calibration ion reproduced when the mass axis is fitted without it?", p95,
            f"95 % within {p95:.1f} ppm; the lightest and heaviest ion (outside the others): typically {end_text}",
            f"{limit:g} ppm", p95 <= limit)

    free = [p for p in ev.peaks if p.independent]
    errors = np.array([p.mass_error_ppm for p in free])
    if len(free) >= 3:
        limit = limits["mass_error_ppm"]
        off = [p for p in free if abs(p.mass_error_ppm) > limit]
        names = ", ".join(f"{p.name} ({p.mass_error_ppm:+.0f} ppm)" for p in off)
        # A peak off its mass is marked as not to be trusted; the file stands as long as such peaks hold little of the signal.
        compounds, most = compound_signal(ev), limits["doubtful_share"]
        share = sum(max(p.mean_cps, 0.0) for p in off) / compounds if compounds > 0 else float(bool(off))
        add("Mass assignment", f"Do strong, separate peaks that were not used for calibration ({len(free)}) sit at the mass of their formula?",
            len(off), f"{len(free) - len(off)} within {limit:g} ppm" + (
                f"; outside and marked as not to be trusted ({100 * share:.2g} % of the signal of the compounds): {names}" if off else ""),
            f"those outside hold at most {100 * most:g} % of the signal of the compounds", share <= most)
        middle, limit = (np.median(errors) if len(free) >= 5 else np.nan), limits["mass_trend_ppm"]  # too few say little
        add("Mass assignment", "Is the mass axis free of an overall shift (median error of those peaks)?", middle,
            f"{middle:+.1f} ppm", f"within {limit:g} ppm of zero", abs(middle) <= limit)
        deviation = np.nanmedian(np.abs(np.array([p.resolution / p.resolution_assumed for p in free]) - 1.0))
        limit = limits["resolution_deviation"]
        add("Peak shape", "Do the same peaks have the width the fit assumed?", deviation,
            f"median deviation {deviation * 100:.0f} %", f"{limit * 100:g} %", deviation <= limit)
    else:
        for step, question in (("Mass assignment", "Do strong, separate peaks sit at the mass of their formula?"),
                               ("Peak shape", "Do strong, separate peaks have the width the fit assumed?")):
            add(step, question, np.nan, "", "", None)

    if len(ev.unit_mass):
        total = np.sum(ev.unit_signal)
        missing = ~ev.unit_listed
        share = float(np.sum(ev.unit_signal[missing]) / total)
        largest = ", ".join(f"{m:.0f}" for m in ev.unit_mass[missing][np.argsort(-ev.unit_signal[missing])][:6])
        add("Peak list", "How much of the signal lies at unit masses without any peak in the list?", share,
            f"{share * 100:.1f} % of the signal" + (f"; largest at m/z {largest}" if largest else ""), "for information", True)
    listed = ev.unit_listed if len(ev.unit_mass) else np.zeros(0, dtype=bool)
    source = ev.unit_source if ev.unit_source is not None else np.zeros(len(listed), dtype=bool)
    have, apart = listed & ~source, listed & source
    if have.any():
        share = float(np.sum(ev.unit_misfit[have] * ev.unit_signal[have]) / np.sum(ev.unit_signal[have]))
        limit = limits["misfit"]
        where = "at unit masses with listed peaks" + (", those of the ions from the ion source and their isotope peaks apart," if ev.unit_source is not None else "")
        add("Peak fit", f"How much of the signal {where} does the fit not reproduce (signal-weighted)?", share,
            f"{share * 100:.1f} %", f"{limit * 100:g} %", share <= limit)
        poor = ev.unit_mass[have & (ev.unit_misfit > 2 * limit)]
        add("Peak fit", f"At how many of these {int(have.sum())} unit masses is more than {2 * limit * 100:g} % not reproduced?",
            len(poor), f"{len(poor)}", "for information", True)
    else:
        add("Peak fit", "How much of the signal does the fit not reproduce?", np.nan, "", "", None)
    if apart.any():
        share = float(np.sum(ev.unit_misfit[apart] * ev.unit_signal[apart]) / np.sum(ev.unit_signal[apart]))
        places = ", ".join(f"{m:.0f}" for m in ev.unit_mass[apart])
        add("Peak fit", f"And at the unit masses of the ions from the ion source and their isotope peaks (m/z {places})?", share,
            f"{share * 100:.1f} % of {np.sum(ev.unit_signal[apart]):.0f} cps", "for information", True)

    clean = ev.node_clean & np.isfinite(ev.node_excess)
    if clean.sum() >= 3:
        middle = float(np.median(ev.node_excess[clean]))
        limit = limits["baseline_excess"]
        add("Baseline", f"Does the baseline match the mean signal in peak-free windows ({int(clean.sum())} windows)?", middle,
            f"median difference {middle * 100:+.1f} %", f"within {limit * 100:g} %", abs(middle) <= limit)
        change = float(np.nanmedian(ev.baseline_change[clean]))
        add("Baseline", "How much does the baseline change during the file (5th to 95th percentile)?", change,
            f"median {change * 100:.0f} % of its level", "for information", True)
    else:
        add("Baseline", "Does the baseline match the mean signal in peak-free windows?", np.nan, "", "", None)

    ratio = np.array([p.noise_ratio for p in ev.peaks if p.mean_cps >= 1.0 and np.isfinite(p.noise_ratio)])
    if len(ratio) >= 3:
        middle = float(np.median(ratio))
        low, high = limits["noise_ratio"]
        add("Uncertainty", f"Is the scatter of the time series what counting predicts (peaks above 1 cps, {len(ratio)})?", middle,
            f"median scatter / uncertainty = {middle:.2f}", f"{low:g} to {high:g}", low <= middle <= high)
    else:
        add("Uncertainty", "Is the scatter of the time series what counting predicts?", np.nan, "", "", None)

    if ev.isotope_ratios:
        off = [r for r in ev.isotope_ratios if not isotope_ratio_ok(r, limits["isotope_ratio"])]
        names = ", ".join(f"{r.heavy} ({(r.measured / r.expected - 1) * 100:+.0f} %)" for r in off)
        add("Isotopes", f"Do listed isotope peaks ({len(ev.isotope_ratios)}) have the natural ratio to their main peak?", len(off),
            f"{len(ev.isotope_ratios) - len(off)} do" + (f"; not: {names}" if off else ""), "all", not off)
    return checks


def isotope_ratio_ok(ratio, limit=None):
    """True if an `IsotopeRatio` agrees with natural abundance within ``limit`` (default: that of `LIMITS`) or three times its uncertainty."""
    tolerance = max(LIMITS["isotope_ratio"] if limit is None else limit, 3.0 * ratio.uncertainty / ratio.expected)
    return abs(ratio.measured / ratio.expected - 1.0) <= tolerance
