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

Both are measured on the file average. Neither is possible for every peak: the
position needs a strong peak without a close listed neighbour (the "independent"
peaks of `evaluation`), the isotope ratio a strong peak whose isotope place is free.
What could not be tested is said, not guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fairtof.diagnostics import LeftOver
from fairtof.evaluation import Check
from fairtof.peaklist import _composition, ion_mass, isotope_peaks

FWHM_PER_SIGMA = 2.3548  # of a Gaussian
MORE = "more signal than its isotopes"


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
            line = f"position {self.position_ppm:+.0f} +- {self.position_sigma_ppm:.0f} ppm {own.position} {own.formula}"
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


def position_verdict(error_ppm, sigma_ppm, offset_ppm, n_sigma=3.0):
    """Return ("fits" or "does not fit", largest share) for an ion ``offset_ppm`` from the listed m/z of a peak.

    ``error_ppm`` is the measured centre less the listed m/z and ``sigma_ppm`` its
    uncertainty. The ion fits if the centre lies within ``n_sigma`` uncertainties of
    it. If not, the share is how much of the signal it can hold at most, should the
    rest lie at the listed m/z: the centre can have moved towards it by the measured
    error plus ``n_sigma`` uncertainties, of the distance between the two.
    """
    if abs(error_ppm - offset_ppm) <= n_sigma * sigma_ppm:
        return "fits", 1.0
    if offset_ppm == 0:  # the listed ion itself: nothing to compare it with
        return "does not fit", float("nan")
    towards = error_ppm * np.sign(offset_ppm) + n_sigma * sigma_ppm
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


def identify(fit, peak_list, evaluation, alternatives=None, satellites=None, n_sigma=3.0, min_significance=5.0, ratio_limit=0.05,
             wing_fraction=3e-4, blanked=()):
    """Test each peak of a fitted file for which ion it is; return one `Identity` per peak.

    ``evaluation`` is the `evaluation.Evaluation` of the file (it holds the measured
    positions), ``alternatives`` per peak the other ions it could be as (formula, ppm)
    (`library.Library.alternatives`; none if no library was looked up) and
    ``satellites`` per peak the isotope peaks that the fit added to it at the natural
    ratio (`peaklist.PeakList.isotope_peaks`, as given to the fit).
    """
    masses = np.asarray(fit.masses, dtype=float)
    with np.errstate(invalid="ignore"):
        mean = np.nan_to_num(np.nanmean(fit.cps, axis=0))
    resolution = fit.peak_shape.model.resolution
    left_over = LeftOver(fit)
    axis = axis_uncertainty_ppm(evaluation, fit)
    free = (np.asarray(fit.tied_to) < 0) & (mean > 0)
    ions_per_cps = len(fit.time) / (fit.counts_to_cps * fit.units_per_ion)  # ions counted in the file per ion per second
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
        judged = {formula: ("", np.nan) for formula, _ in formulas}
        measured = evaluation.peaks[k] if evaluation is not None else None
        if measured is not None and measured.independent and np.isfinite(measured.mass_error_ppm) and mean[k] > 0:
            error = float(measured.mass_error_ppm)
            statistical = 1e6 / float(resolution(masses[k])) / FWHM_PER_SIGMA / np.sqrt(max(mean[k] * ions_per_cps, 1.0))
            sigma = float(np.hypot(statistical, axis))
            judged = {formula: position_verdict(error, sigma, offset, n_sigma) for formula, offset in formulas}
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
        found.append(Identity(peak.name, error, sigma, step, float(ratio), float(ratio_sigma), note, tuple(verdicts)))
    return found


def isotope_check(identities, limit=0.05, named=5):
    """Return the `evaluation.Check` of the isotope ratios: does a peak have at least the isotope signal its formula needs?

    A ratio below that of the formula is outside the limit: isotopes cannot be missing.
    One above it is counted for information: other ions can lie at the place of the
    isotope peak, and that is left-over signal, reported as such. The ``named``
    largest peaks of each kind are named.
    """
    tested = [item for item in identities if item.isotope_step]
    question = f"Do peaks whose isotope peak stands free ({len(tested)}) have the isotope signal their formula needs?"
    if not tested:
        return Check("Isotopes", question, "no isotope peak could be measured", f"{100 * limit:g} % or 3 uncertainties", None)
    low = [item for item in tested if item.listed.isotope == "does not fit"]
    high = [item for item in tested if item.listed.isotope == MORE]

    def some(items):
        text = ", ".join(f"{item.name} ({100 * (item.isotope_ratio / item.listed.expected_ratio - 1):+.0f} %)" for item in items[:named])
        return text + (f" and {len(items) - named} more" if len(items) > named else "")

    result = f"{len(tested) - len(low) - len(high)} have the ratio of their formula"
    result += f"; {len(low)} too little: {some(low)}" if low else ""
    result += f"; {len(high)} more (other signal at the place of the isotope peak, which decides nothing)" if high else ""
    return Check("Isotopes", question, result, f"none below by more than {100 * limit:g} % or 3 uncertainties", not low)
