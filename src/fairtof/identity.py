"""Which ion a peak is: two tests that a file makes possible on its own.

A peak list gives each peak a formula. Where another known ion lies within one peak
width (see `library.Library.alternatives`), the fit cannot tell the two apart. Two
measurements can, within stated limits:

1. Position. The centre of a peak is known far better than its width: to about the
   width divided by the square root of the number of ions counted, and no better
   than the mass axis itself. An ion whose mass is further from the measured centre
   than a few such uncertainties cannot be the main ion of the peak. A small share
   of it cannot be ruled out: a second ion at a distance d that holds the share f
   of the signal moves the centre by about f times d, so the measured position
   gives the largest share that each other ion can hold.
2. Isotope ratio. The peak one (or two) units above the ion holds its heavier
   isotopes at a ratio that the formula fixes: mostly 1.1 % per carbon atom, and
   more for sulfur, silicon, chlorine and bromine. Where that place holds no peak
   of the list, the ratio is measured from the signal there and compared with the
   ratio of each candidate formula. The test is one-sided. Other ions can lie at
   the place of the isotope peak, so more signal than the isotopes explain proves
   nothing about the formula. Less cannot be explained that way: a formula that
   needs more isotope signal than there is cannot be the main ion.

Both are measured on the file average. The position of a strong peak without a
close listed neighbour is measured directly (the "independent" peaks of
`evaluation`). For a peak with neighbours it is fitted (`fitted_position`): the
peak is moved in small steps, its neighbours are fitted anew at each step, and the
place where the signal is reproduced best is its position. Its uncertainty grows
as the neighbours come closer, up to the point where nothing can be said. The
isotope ratio needs a strong peak whose isotope place is free. What could not be
tested is said, not guessed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from fairtof.diagnostics import LeftOver
from fairtof.evaluation import Check
from fairtof.peaklist import _composition, ion_mass, isotope_peaks

FWHM_PER_SIGMA = 2.3548  # of a Gaussian
MORE = "more signal than its isotopes"
ROUNDS = 3  # how often the positions of peaks with neighbours are fitted again (see `identify`)


@dataclass(frozen=True)
class Verdict:
    """One ion that a peak could be, with what the two tests say about it.

    formula, offset_ppm : the ion and how far it lies from the listed m/z of the peak.
    position : "fits", "does not fit" or "" (position not measured).
    max_share : largest share of the signal it can hold by the measured position
        (nan if that cannot be said; 1 for an ion the position fits).
    isotope : "fits", "does not fit" (the formula needs more isotope signal than there is), "more signal than
        its isotopes" (which decides nothing) or "" (ratio not measured).
    expected_ratio : isotope ratio of this formula at the step that was measured (nan if none was).
    """

    formula: str
    offset_ppm: float
    position: str = ""
    max_share: float = float("nan")
    isotope: str = ""
    expected_ratio: float = float("nan")

    @property
    def ruled_out(self):
        """True if a test says this cannot be the main ion of the peak."""
        return "does not fit" in (self.position, self.isotope)


@dataclass(frozen=True)
class Identity:
    """What the tests say about one peak.

    position_ppm, position_sigma_ppm : measured centre less listed m/z, and its uncertainty (nan: not measured).
    position_method : "measured" (a peak standing alone), "fitted beside its neighbours" or "".
    isotope_step : 1 or 2, the isotope peak that was measured (0: none).
    isotope_ratio, isotope_sigma : measured ratio of that peak to the main peak, and its uncertainty.
    isotope_note : why the ratio was not measured ("" if it was).
    verdicts : the listed ion first, then the other ions it could be, each a `Verdict`.
    """

    name: str
    position_ppm: float = float("nan")
    position_sigma_ppm: float = float("nan")
    isotope_step: int = 0
    isotope_ratio: float = float("nan")
    isotope_sigma: float = float("nan")
    isotope_note: str = ""
    verdicts: tuple = ()
    position_method: str = ""

    @property
    def listed(self):
        return self.verdicts[0] if self.verdicts else None

    @property
    def text(self):
        """The outcome in one line, for a table or a result file ("" if nothing could be tested)."""
        parts = []
        if not self.verdicts:
            return ""
        own, others = self.verdicts[0], self.verdicts[1:]
        if own.position:
            how = " (fitted beside its neighbours)" if self.position_method.startswith("fitted") else ""
            line = f"position {self.position_ppm:+.0f} +- {self.position_sigma_ppm:.0f} ppm{how} {own.position} {own.formula}"
            also = [v.formula for v in others if v.position == "fits"]
            out = [f"{v.formula} (at most about {100 * v.max_share:.0f} %)" if np.isfinite(v.max_share) else v.formula
                   for v in others if v.position == "does not fit"]
            line += f"; fits as well: {', '.join(also)}" if also else ""
            line += f"; not the main ion: {', '.join(out)}" if out else ""
            parts.append(line)
        if own.isotope:
            said = {"fits": "fits", "does not fit": "is less than that of", MORE: "is more than that of"}[own.isotope]
            line = (f"isotope ratio (+{self.isotope_step}) {100 * self.isotope_ratio:.2f} +- {100 * self.isotope_sigma:.2f} % "
                    f"{said} {own.formula} ({100 * own.expected_ratio:.2f} %)")
            also = [f"{v.formula} ({100 * v.expected_ratio:.2f} %)" for v in others if v.isotope == "fits"]
            out = [f"{v.formula} ({100 * v.expected_ratio:.2f} %)" for v in others if v.isotope == "does not fit"]
            open_ = [v.formula for v in others if v.isotope == MORE]
            line += f"; fits as well: {', '.join(also)}" if also else ""
            line += f"; needs more isotope signal than there is: {', '.join(out)}" if out else ""
            line += f"; not decided (other signal at that place could add to theirs): {', '.join(open_)}" if open_ else ""
            parts.append(line)
        return ". ".join(parts)

    @property
    def remaining(self):
        """The formulas that no test rules out as the main ion (the listed one first if it is among them)."""
        return tuple(v.formula for v in self.verdicts if not v.ruled_out)


def pattern(formula, threshold=1e-3):
    """Return {step: (m/z, ratio)} of the isotope peaks one and two units above an ion, each summed over its isotopes.

    ``ratio`` is relative to the ion as written; a step whose ratio is below ``threshold`` is left out.
    """
    base, groups = ion_mass(formula), {}
    if any(count for counts in _composition(formula)[1].values() for count in counts):
        return {}  # written with a heavy isotope: a labelled ion, whose isotopes are not at natural abundance
    for mass, ratio in isotope_peaks(formula, threshold * 0.01):
        step = int(round(mass - base))
        if step in (1, 2):
            groups.setdefault(step, []).append((mass, ratio))
    found = {}
    for step, members in groups.items():
        total = sum(ratio for _, ratio in members)
        if total >= threshold:
            found[step] = (sum(mass * ratio for mass, ratio in members) / total, total)
    return found


def position_verdict(error_ppm, sigma_ppm, offset_ppm, n_sigma=3.0, floor_ppm=0.0):
    """Return ("fits" or "does not fit", largest share) for an ion ``offset_ppm`` from the listed m/z of a peak.

    ``error_ppm`` is the measured centre less the listed m/z and ``sigma_ppm`` its
    uncertainty. The ion fits if the centre lies within ``n_sigma`` uncertainties of
    it, or within ``floor_ppm`` (the mass error that is accepted for any peak). If not, the share is how much of the signal it can hold at most, should the
    rest lie at the listed m/z: the centre can have moved towards it by the measured
    error plus ``n_sigma`` uncertainties, of the distance between the two.
    """
    allowed = max(n_sigma * sigma_ppm, floor_ppm)
    if abs(error_ppm - offset_ppm) <= allowed:
        return "fits", 1.0
    if offset_ppm == 0:  # the listed ion itself: nothing to compare it with
        return "does not fit", float("nan")
    towards = error_ppm * np.sign(offset_ppm) + allowed
    return "does not fit", float(np.clip(towards / abs(offset_ppm), 0.0, 1.0))


def ratio_verdict(measured, sigma, expected, limit=0.05, n_sigma=3.0):
    """Compare a measured isotope ratio with that of a formula: "fits", "does not fit" or `MORE`.

    It fits within ``limit`` (relative) or ``n_sigma`` uncertainties, whichever is
    wider. Below that the formula does not fit; above it nothing is decided.
    """
    tolerance = max(limit * expected, n_sigma * sigma)
    return "fits" if abs(measured - expected) <= tolerance else ("does not fit" if measured < expected else MORE)


def axis_uncertainty_ppm(evaluation, fit):
    """How well the mass axis is known, in ppm: 68 % of the calibration ions lie this close to the axis fitted without them.

    Falls back on the residuals of the calibration where that test was not made; never below 1 ppm.
    """
    values = evaluation.leave_one_out_ppm if evaluation is not None and evaluation.leave_one_out_ppm is not None else None
    if values is None or not np.any(np.isfinite(values)):
        values = fit.calibration_residual_ppm
    values = np.abs(np.asarray(values, dtype=float))
    values = values[np.isfinite(values)]
    return max(float(np.percentile(values, 68.0)), 1.0) if len(values) else 1.0


def flank_misfit(fit, left_over, masses, mean, free, distance=1.5, min_places=5):
    """How well the fit reproduces the flanks of its peaks: 68 % of the places beside them are left over by less than this share.

    The left-over is taken ``distance`` peak widths below and above each freely fitted
    peak and divided by the fitted signal there (within 1.5 peak widths). Only places
    with so much signal that counting plays no part (below a tenth of a percent) are
    used. 0.0 if there are fewer than ``min_places``: then nothing is known beyond the
    counting.
    """
    resolution = fit.peak_shape.model.resolution
    shares = []
    for k in np.flatnonzero(free):
        width = masses[k] / float(resolution(masses[k]))
        for side in (-distance, distance):
            probe = left_over.at(masses[k] + side * width)
            if probe is not None and probe[3] > 0 and probe[2] < 1e-3 * probe[3]:
                shares.append(abs(probe[1]) / probe[3])
    return float(np.percentile(shares, 68.0)) if len(shares) >= min_places else 0.0


def neighbour_uncertainty(fit):
    """Return (share, values): what the flanks of the peaks beside it leave open of each peak, in ions per second.

    The peak shape is not exact, and beside a peak the fit is off by a share of the
    signal fitted there; ``share`` is that share as this file shows it (`flank_misfit`).
    A peak that lies under the flank of others cannot be known better than that share of
    their signal under it (the fitted signal within 1.5 peak widths of its place, less
    its own): the value of the peak. It is zero for a peak that stands alone and can be
    several times the peak itself beside a much larger one. It says nothing about the
    counting uncertainty, which `fit_file` gives, and is no scatter in time: it is the
    same in every spectrum, as a share of the neighbours.

    A listed isotope peak that is tied has the value of its main peak times its ratio.
    nan for a peak outside the recorded range. ``share`` is 0.0, and so are all values,
    where the file holds too few places to measure it.
    """
    masses, tied_to = np.asarray(fit.masses, dtype=float), np.asarray(fit.tied_to)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nan_to_num(np.nanmean(fit.cps, axis=0))
    left_over = LeftOver(fit)
    share = flank_misfit(fit, left_over, masses, mean, (tied_to < 0) & (mean > 0))
    values = np.full(len(masses), np.nan)
    for k in np.flatnonzero(tied_to < 0):
        probe = left_over.at(masses[k])
        if probe is None:
            continue
        shape = fit.peak_shape.model.shape(round(masses[k]))
        inner = np.abs(shape.grid) <= 1.5                  # the part of the peak itself within that distance
        inside = float(np.sum((shape.values[inner][1:] + shape.values[inner][:-1]) * np.diff(shape.grid[inner])) / 2.0) / shape.area_per_height
        values[k] = share * max(probe[3] * fit.counts_to_cps - inside * max(mean[k], 0.0), 0.0)
    for k in np.flatnonzero(tied_to >= 0):
        main = int(tied_to[k])
        if mean[main] > 0 and np.isfinite(values[main]):
            values[k] = values[main] * mean[k] / mean[main]
    return share, values


def neighbour_remark(mean, value, share, detection=3.0):
    """Return the remark for a peak that is smaller than ``detection`` times what its neighbours leave open, else ""."""
    if not (np.isfinite(value) and value > 0 and 0 < mean < detection * value):
        return ""
    return (f"not separable from the larger peaks beside it: the fit reproduces their flanks to {100 * share:.2g} % of the signal there, "
            f"which is {value:.2g} ions per second at this peak")


def fitted_position(fit, masses, mean, k, free, reach=3.0, span=1.0, steps=41, placed=None):
    """Fit the position of peak ``k`` beside its neighbours; return (offset, uncertainty) in ppm, or None if it cannot be said.

    The file average around the peak is fitted with the free peaks (``free``, a mask)
    within ``reach`` peak widths, once for each of ``steps`` places of peak ``k``
    between ``span`` peak widths below and above its listed m/z. The sizes of all of
    them are fitted anew at each place. The position is where the sum of squared,
    weighted differences is smallest; its uncertainty follows from how fast that sum
    grows to either side, enlarged by the misfit that remains at the best place (a
    peak shape that is not exact must not pass for knowledge of the position). None
    if the best place is at an end of the span, or if the peak comes out negative.

    A neighbour that is listed at a wrong m/z pulls the peak towards its own signal.
    ``placed`` gives the m/z at which the neighbours are fitted, if not the listed
    ones: `identify` fits the positions in `ROUNDS` rounds, each with the neighbours
    where they were found before.
    """
    placed = masses if placed is None else placed
    model, cal, n_bins = fit.peak_shape.model, fit.calibration, len(fit.mean_spectrum)
    mass = float(masses[k])
    width = mass / float(model.resolution(mass))
    first, last = int(cal.bin(mass - (reach + 1.0) * width)), int(cal.bin(mass + (reach + 1.0) * width)) + 1
    if first < 0 or last > n_bins or last - first < 8:
        return None
    bins = np.arange(first, last)

    def profiles(at):
        """Peaks of unit area at the m/z ``at``, one per row."""
        at = np.asarray(at, dtype=float)
        if not len(at):
            return np.empty((0, len(bins)))
        own = at / model.resolution(at)
        position, fwhm = cal.bin(at), cal.bin(at + own / 2.0) - cal.bin(at - own / 2.0)
        x = (bins[None, :] - position[:, None]) / fwhm[:, None]
        shapes = [model.shape(round(one)) for one in at.tolist()]         # the shape changes slowly with mass
        if all(shape is shapes[0] for shape in shapes):
            return shapes[0](x) / (fwhm * shapes[0].area_per_height)[:, None]
        return np.array([shape(row) / (width_here * shape.area_per_height) for shape, row, width_here in zip(shapes, x, fwhm)])

    near = np.asarray(free, dtype=bool) & (np.abs(np.asarray(masses, dtype=float) - mass) < reach * width)
    near[k] = False
    group = np.flatnonzero(near).tolist()
    residual = (fit.mean_spectrum - fit.mean_baseline - fit.mean_model)[first:last]
    target = 0
    for j, unit in zip(group + [k], profiles(np.asarray(masses, dtype=float)[group + [k]])):
        target = target + mean[j] / fit.counts_to_cps * unit
    target = residual + target
    variance = np.clip(fit.mean_model + fit.mean_baseline, 0.0, None)[first:last] * fit.units_per_ion / len(fit.time)
    weight = 1.0 / np.sqrt(np.maximum(variance, np.max(variance) * 1e-6 + 1e-30))
    offsets = np.linspace(-span, span, steps)
    others = list(profiles(np.asarray(placed, dtype=float)[group]))
    sums, sizes = [], []
    for own in profiles(mass + offsets * width):
        design = np.column_stack([own] + others) * weight[:, None]
        sizes_here, *_ = np.linalg.lstsq(design, target * weight, rcond=None)
        left = design @ sizes_here - target * weight
        sums.append(float(left @ left))
        sizes.append(float(sizes_here[0]))
    best = int(np.argmin(sums))
    if best in (0, steps - 1) or sizes[best] <= 0:
        return None
    step = offsets[1] - offsets[0]
    curvature = (sums[best - 1] - 2.0 * sums[best] + sums[best + 1]) / (2.0 * step**2)  # sum = least + curvature * distance^2
    if not curvature > 0:
        return None
    centre = offsets[best] - (sums[best + 1] - sums[best - 1]) / (4.0 * curvature * step)
    least = sums[best] - curvature * (centre - offsets[best])**2
    freedom = max(len(bins) - len(group) - 2, 1)
    sigma = np.sqrt(max(least / freedom, 1.0) / curvature)
    to_ppm = width / mass * 1e6
    return float(centre * to_ppm), float(sigma * to_ppm)


def identify(fit, peak_list, evaluation, alternatives=None, satellites=None, n_sigma=3.0, min_significance=5.0, ratio_limit=0.05,
             wing_fraction=3e-4, blanked=(), mass_error_ppm=10.0):
    """Test each peak of a fitted file for which ion it is; return one `Identity` per peak.

    ``evaluation`` is the `evaluation.Evaluation` of the file (it holds the measured
    positions), ``alternatives`` per peak the other ions it could be as (formula, ppm)
    (`library.Library.alternatives`; none if no library was looked up) and
    ``satellites`` per peak the isotope peaks that the fit added to it at the natural
    ratio (`peaklist.PeakList.isotope_peaks`, as given to the fit). ``mass_error_ppm`` is
    the mass error accepted for any peak (the limit of the check of mass assignment):
    a position within it fits, however small its uncertainty.

    The isotope ratio is measured from what the fit left over at the place of the
    isotope peak. Other peaks fitted under that place are reproduced only as well
    as the fit reproduces flanks in this file (`flank_misfit`): that share of their
    signal there adds to the uncertainty of the ratio, and an isotope peak too small
    beside it is not measured. Nor is a ratio taken as too small where all signal above
    the baseline at the place of the isotope peak would be enough for the formula: an
    isotope peak cannot be larger than that, and only then is it missing for certain.
    """
    masses = np.asarray(fit.masses, dtype=float)
    with np.errstate(invalid="ignore"):
        mean = np.nan_to_num(np.nanmean(fit.cps, axis=0))
    resolution = fit.peak_shape.model.resolution
    left_over = LeftOver(fit)
    axis = axis_uncertainty_ppm(evaluation, fit)
    free = (np.asarray(fit.tied_to) < 0) & (mean > 0)
    is_calibrant = np.array([np.any(np.abs(np.asarray(fit.calibrant_masses) / mass - 1.0) <= 1e-6) for mass in masses])
    ions_per_cps = len(fit.time) / (fit.counts_to_cps * fit.units_per_ion)  # ions counted in the file per ion per second
    misfit = flank_misfit(fit, left_over, masses, mean, free)
    # The position of each peak that has neighbours, fitted in rounds: each time with the neighbours where the round
    # before found them, so that a neighbour listed at a wrong m/z does not pull the others off.
    quarter = 0.25e6 / np.asarray(resolution(masses), dtype=float)  # in ppm; a position known worse than this is of no use
    scanned = (np.asarray([not (p is not None and p.independent) for p in (evaluation.peaks if evaluation is not None else [None] * len(masses))])
               & free & ~is_calibrant)
    placed = masses.copy()
    fitted_places = {k: fitted_position(fit, masses, mean, k, free) for k in np.flatnonzero(scanned)}
    order = sorted(fitted_places, key=lambda k: -abs(fitted_places[k][0]) if fitted_places[k] is not None else 0.0)
    for _ in range(ROUNDS):  # the peak furthest off first; each next one sees its neighbours where they were found
        for k in order:
            place = fitted_places[k] = fitted_position(fit, masses, mean, k, free, placed=placed)
            placed[k] = masses[k] * (1.0 + place[0] * 1e-6) if place is not None and place[1] < quarter[k] else masses[k]
    found = []
    for k, peak in enumerate(peak_list.peaks):
        others = list(alternatives[k]) if alternatives is not None else []
        try:
            own = ion_mass(peak.formula) if peak.formula else None
        except ValueError:
            own = None
        if own is None or abs(own / masses[k] - 1.0) > 1e-6:
            found.append(Identity(peak.name, isotope_note="no formula with the mass of the peak"))
            continue
        formulas = [(peak.formula, 0.0)] + others

        # 1. Position
        error = sigma = np.nan
        method = ""
        judged = {formula: ("", np.nan) for formula, _ in formulas}
        measured = evaluation.peaks[k] if evaluation is not None else None
        if measured is not None and measured.independent and np.isfinite(measured.mass_error_ppm) and mean[k] > 0:
            error, method = float(measured.mass_error_ppm), "measured"
            statistical = 1e6 / float(resolution(masses[k])) / FWHM_PER_SIGMA / np.sqrt(max(mean[k] * ions_per_cps, 1.0))
            sigma = float(np.hypot(statistical, axis))
        elif k in fitted_places:
            place = fitted_places[k]
            # of use only if it is known better than a quarter of the peak width: beyond that it tells no two candidates apart
            if place is not None and place[1] < quarter[k]:
                error, sigma, method = place[0], float(np.hypot(place[1], axis)), "fitted beside its neighbours"
        if method:
            judged = {formula: position_verdict(error, sigma, offset, n_sigma, mass_error_ppm) for formula, offset in formulas}
            if judged[peak.formula][0] != "fits":  # a share beside the listed ion says nothing if that ion is not there
                judged = {formula: (said, np.nan) for formula, (said, _) in judged.items()}

        # 2. Isotope ratio
        step, ratio, ratio_sigma, note, expected = 0, np.nan, np.nan, "", {}
        if fit.tied_to[k] >= 0:
            note = "the peak is itself tied to another as its isotope peak"
        elif mean[k] <= 0:
            note = "no signal"
        else:
            best = None
            steps = pattern(peak.formula)
            note = "" if steps else "its formula is written with a heavy isotope, or has no isotope peak of 0.1 % or more"
            for n, (place, natural) in steps.items():
                width = place / float(resolution(place))
                fitted = sum(r for m, r in (satellites[k] if satellites is not None else []) if int(round(m - own)) == n)
                if fitted < 0.5 * natural:
                    note = note or "its isotope peak is a peak of the list (see the check of listed isotope peaks)"
                    continue
                if any(low <= place <= high for low, high in blanked):
                    note = note or "its isotope peak lies in a blanked range"
                    continue
                if np.any(free & (np.abs(masses - place) < width)):
                    note = note or "a fitted peak lies within one peak width of its isotope peak"
                    continue
                probe = left_over.at(place)
                if probe is None:
                    note = note or "its isotope peak lies outside the recorded range"
                    continue
                extra, own_sigma = probe[1] * fit.counts_to_cps, probe[5] * fit.counts_to_cps
                reach = np.abs(masses - place) < 5.0 * width
                if natural * mean[k] < wing_fraction * (mean[reach].max() if reach.any() else 0.0):
                    note = note or "its isotope peak lies in the wing of a much larger peak"
                    continue
                if natural * mean[k] < min_significance * own_sigma:
                    note = note or "its isotope peak is too small to measure"
                    continue
                # The other peaks fitted under the isotope peak are reproduced only as well as flanks are in this file.
                under = max(probe[3] * fit.counts_to_cps - fitted * mean[k], 0.0)
                own_sigma = float(np.hypot(own_sigma, misfit * under))
                if natural * mean[k] < min_significance * own_sigma:
                    note = note or (f"its isotope peak lies under larger peaks, which the fit reproduces to {100 * misfit:.1g} % "
                                    "at their flanks: too small beside that")
                    continue
                # Less left over than the formula needs speaks against it only if all signal above the baseline at the place
                # falls short as well: otherwise the peaks fitted around it took what is there.
                short = natural - max(ratio_limit * natural, n_sigma * own_sigma / mean[k])
                if fitted + extra / mean[k] < short <= left_over.all_at(place) * fit.counts_to_cps / mean[k]:
                    note = note or ("the fit leaves too little at its isotope peak, but the signal there is enough for it: "
                                    "the peaks fitted around it took it")
                    continue
                strength = natural * mean[k] / own_sigma
                if best is None or strength > best[0]:
                    best = (strength, n, fitted + extra / mean[k], own_sigma / mean[k])
            if best is not None:
                _, step, ratio, ratio_sigma = best
                note = ""
                for formula, _ in formulas:
                    try:
                        expected[formula] = pattern(formula).get(step, (np.nan, np.nan))[1]
                    except ValueError:
                        expected[formula] = np.nan
        verdicts = []
        for formula, offset in formulas:
            natural = expected.get(formula, np.nan)
            isotope = "" if not step or not np.isfinite(natural) or natural <= 0 else ratio_verdict(
                ratio, ratio_sigma, natural, ratio_limit, n_sigma)
            verdicts.append(Verdict(formula, float(offset), judged[formula][0], float(judged[formula][1]), isotope, float(natural)))
        found.append(Identity(peak.name, error, sigma, step, float(ratio), float(ratio_sigma), note, tuple(verdicts), method))
    return found


def isotope_check(identities, limit=0.05, named=5, apart=None, signal=None, most=0.05):
    """Return the `evaluation.Check` of the isotope ratios: does a peak have at least the isotope signal its formula needs?

    A ratio below that of the formula is outside the limit: isotopes cannot be missing.
    One above it is counted for information: other ions can lie at the place of the
    isotope peak, and that is left-over signal, reported as such. The ``named``
    largest peaks of each kind are named. ``apart`` marks peaks (True) that are not
    judged: the ions from the ion source, whose isotope peaks are not as wide as
    they are, and the peaks beside them; how many of these fall short is told.

    A peak that falls short is marked as not to be trusted. With ``signal`` (the mean
    signal of each peak) the file stands as long as such peaks hold at most ``most``
    of the signal of the peaks that are judged or could be; without it, any peak that
    falls short is outside the limit.
    """
    apart = np.zeros(len(identities), dtype=bool) if apart is None else np.asarray(apart, dtype=bool)
    aside = [item for item, out in zip(identities, apart) if out and item.isotope_step and item.listed.isotope == "does not fit"]
    tested = [item for item, out in zip(identities, apart) if item.isotope_step and not out]
    question = f"Do peaks whose isotope peak stands free ({len(tested)}) have the isotope signal their formula needs?"
    if apart.any():
        question = question[:-1] + " (the ions from the ion source and the peaks beside them apart)?"
    if not tested:
        return Check("Isotopes", question, "no isotope peak could be measured", f"{100 * limit:g} % or 3 uncertainties", None)
    low = [item for item in tested if item.listed.isotope == "does not fit"]
    high = [item for item in tested if item.listed.isotope == MORE]

    def some(items):
        text = ", ".join(f"{item.name} ({100 * (item.isotope_ratio / item.listed.expected_ratio - 1):+.0f} %)" for item in items[:named])
        return text + (f" and {len(items) - named} more" if len(items) > named else "")

    result = f"{len(tested) - len(low) - len(high)} have the ratio of their formula"
    share = None
    if signal is not None:
        size = np.clip(np.nan_to_num(np.asarray(signal, dtype=float)), 0.0, None)
        compounds = float(size[~apart].sum())
        short = np.array([item.isotope_step and item.listed.isotope == "does not fit" for item in identities], dtype=bool) & ~apart
        share = float(size[short].sum()) / compounds if compounds > 0 else float(bool(low))
    marked = "" if share is None else f", marked as not to be trusted ({100 * share:.2g} % of the signal of the compounds)"
    result += f"; {len(low)} too little{marked}: {some(low)}" if low else ""
    result += f"; {len(high)} more (other signal at the place of the isotope peak, which decides nothing)" if high else ""
    result += f"; apart, too little: {some(aside)}" if aside else ""
    if share is None:
        return Check("Isotopes", question, result, f"none below by more than {100 * limit:g} % or 3 uncertainties", not low)
    return Check("Isotopes", question, result, f"those below by more than {100 * limit:g} % or 3 uncertainties hold at most {100 * most:g} % "
                 "of the signal of the compounds", share <= most)
