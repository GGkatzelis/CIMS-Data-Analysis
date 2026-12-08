"""Checks of a fitted file against its peak list.

Two questions are answered from the result of `fit.fit_file`:

`unexplained_signal` : where is signal left over after the fit, i.e. where is a peak
    missing from the list, and which ion could it be?
`peak_checks` : which listed peaks are doubtful, because they are never detected,
    come out negative, cannot be told apart from a neighbour, or merely follow a
    stronger neighbour?

Both give hints for a person revising the peak list. Nothing here changes the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fairtof.evaluation import Check
from fairtof.peaklist import candidate_formulas


@dataclass(frozen=True)
class Unexplained:
    """Signal the fit left over.

    mass : m/z of the leftover peak: where a peak of the local shape takes up most of the
        residual. A misfit of a neighbouring peak shifts it, so it is less sure than the
        mass of a peak standing alone.
    cps, sigma : its size as a file average and the counting uncertainty of that.
    nearest, distance_fwhm : name of the nearest fitted peak and how far away it is.
    switched_off : names of table entries that are switched off and lie at this mass.
    isotope_of : fitted peaks that have an isotope peak here (already accounted for
        with the natural ratio; left-over signal means the ratio did not hold).
    formulas : candidate ion formulas as (formula, m/z, deviation in ppm): those of the ion library
        first, then formulas made up from the mass, each closest first.
    known : how many of ``formulas``, counted from the first, are ions of the library.
    echo_of : name of the strong fitted peak whose echo this is ("" if none; see `find_echo`).
    """

    mass: float
    cps: float
    sigma: float
    nearest: str
    distance_fwhm: float
    switched_off: tuple
    isotope_of: tuple
    formulas: tuple
    known: int = 0
    echo_of: str = ""


@dataclass(frozen=True)
class Echo:
    """A small peak that follows the strong peaks of a file at a fixed delay in flight time.

    delay : the delay in bins of the spectrum (median over ``places``).
    places : per place of left-over signal at that delay (name of the strong peak, m/z of
        the left-over signal, its size as a share of the strong peak), by m/z.
    listed : per fitted peak that lies at such a place (its name, name of the strong peak,
        correlation of the two time series), by m/z.
    """

    delay: float
    places: tuple
    listed: tuple


def find_echo(fit, unexplained, names, max_share=0.1, min_cps=5.0, min_places=4, min_correlation=0.9, reach=8.0, tolerance=0.25, chance=3.0):
    """Look for echoes of the strong peaks in the left-over signal; return a tuple of `Echo`, largest group first.

    The detection of an instrument can answer a strong peak with a small second one a
    fixed time later. In the spectrum that is the same number of bins after every
    strong peak, at any mass, which no ion does. Here each place of ``unexplained``
    (from `unexplained_signal`) is paired with the largest fitted peak within ``reach``
    peak widths of it, if that peak lies before the place and the place holds at most
    ``max_share`` of it. Only places of at least ``min_cps`` count: small left-over
    signal is found beside most peaks and gathers at any delay by chance. Each delay at
    which at least ``min_places`` pairs agree within ``tolerance`` peak widths, and at
    least ``chance`` times as many as an even spread of the pairs would put there, is
    an echo.

    A fitted peak is named too if it holds such a share of a strong peak, lies within
    1.5 peak widths of the echo of that peak (as close as left-over signal is found
    beside a peak) or at the delay itself, and follows that peak in time (correlation
    of at least ``min_correlation``): it may be no ion of its own. Nothing is changed
    in the fit.
    """
    masses = np.asarray(fit.masses, dtype=float)
    with np.errstate(invalid="ignore"):
        mean = np.nan_to_num(np.nanmean(fit.cps, axis=0))
    cal, resolution = fit.calibration, fit.peak_shape.model.resolution
    position = np.asarray(cal.bin(masses), dtype=float)
    width = masses / np.asarray(resolution(masses), dtype=float)
    fwhm = np.asarray(cal.bin(masses + width / 2.0), dtype=float) - np.asarray(cal.bin(masses - width / 2.0), dtype=float)

    def strong_before(place, size):
        """The largest fitted peak within reach of a place (in bins), if it lies before it and the size is such a share of it; else None."""
        near = np.flatnonzero(np.abs(place - position) <= reach * fwhm)
        if not len(near):
            return None
        j = int(near[np.argmax(mean[near])])
        return j if position[j] < place and 0.0 < size <= max_share * mean[j] else None

    pairs = []  # (delay in bins, strong peak, place)
    for n, item in enumerate(unexplained):
        place = float(cal.bin(item.mass))
        j = strong_before(place, item.cps) if item.cps >= min_cps else None
        if j is not None:
            pairs.append((place - position[j], j, n))
    free = (np.asarray(fit.tied_to) < 0) & (mean > 0)
    found, even = [], len(pairs) * 2.0 * tolerance / reach  # pairs within the tolerance of a delay if they were spread evenly
    while True:
        groups = [[pair for pair in pairs if abs(pair[0] - centre) <= tolerance * fwhm[strong]] for centre, strong, _ in pairs]
        best = max(groups, key=len, default=[])
        if len(best) < max(min_places, chance * even):
            break
        pairs = [pair for pair in pairs if pair not in best]
        delay = float(np.median([d for d, _, _ in best]))
        places = tuple(sorted(((names[j], float(unexplained[n].mass), float(unexplained[n].cps / mean[j])) for _, j, n in best),
                              key=lambda place: place[1]))
        echoes = [(float(cal.bin(unexplained[n].mass)), j) for _, j, n in best]
        listed = []
        for k in np.flatnonzero(free):
            beside = [j for place, j in echoes if abs(place - position[k]) <= 1.5 * fwhm[k] and mean[k] <= max_share * mean[j]]
            j = beside[0] if beside else strong_before(position[k], mean[k])
            if j is None or (not beside and abs(position[k] - position[j] - delay) > tolerance * fwhm[k]):
                continue
            both = np.isfinite(fit.cps[:, k]) & np.isfinite(fit.cps[:, j])
            a, b = fit.cps[both, k], fit.cps[both, j]
            together = float(np.corrcoef(a, b)[0, 1]) if both.sum() > 2 and a.std() > 0 and b.std() > 0 else float("nan")
            if together >= min_correlation:
                listed.append((names[k], names[j], together))
        found.append(Echo(delay, places, tuple(listed)))
    return tuple(found)


def echo_check(echoes):
    """Return the `evaluation.Check` that tells of echoes (for information; ``echoes`` from `find_echo`)."""
    question = "Does a small peak follow the strong peaks at a fixed delay in flight time (an echo of the detection, no ion)?"
    if not echoes:
        return Check("Echo", question, "none found in the left-over signal", "for information", None)
    parts = []
    for echo in echoes:
        shares = [share for _, _, share in echo.places]
        parts.append(f"{echo.delay:.0f} bins after {len(echo.places)} strong peaks, {100 * min(shares):.1g} to {100 * max(shares):.1g} % of them "
                     f"(left over at m/z {', '.join(f'{mass:.3f}' for _, mass, _ in echo.places[:8])}{' and more' if len(echo.places) > 8 else ''})")
    result = "yes: " + "; ".join(parts)
    listed = [item for echo in echoes for item in echo.listed]
    if listed:
        result += "; listed peaks at such a place that follow the strong peak in time and may be no ions of their own: " + ", ".join(
            f"{name} (after {strong})" for name, strong, _ in listed[:8]) + (f" and {len(listed) - 8} more" if len(listed) > 8 else "")
    return Check("Echo", question, result, "for information", None)


class LeftOver:
    """The signal a fit left over in the file average, measured at any m/z with a peak of the local shape and width."""

    def __init__(self, fit):
        self.fit = fit
        self.residual = fit.mean_spectrum - fit.mean_baseline - fit.mean_model
        self.variance = np.clip(fit.mean_model + fit.mean_baseline, 0.0, None) * fit.units_per_ion / len(fit.time)
        self.fitted = np.concatenate(([0.0], np.cumsum(fit.mean_model)))

    def all_at(self, mass):
        """Size of a peak at ``mass`` in all signal above the baseline, fitted or not: the most a peak there can be. None outside the range."""
        fit = self.fit
        model_shape, cal = fit.peak_shape.model, fit.calibration
        width = mass / float(model_shape.resolution(mass))
        position = float(cal.bin(mass))
        fwhm = float(cal.bin(mass + width / 2.0) - cal.bin(mass - width / 2.0))
        first, last = int(position - 3.0 * fwhm), int(position + 3.0 * fwhm) + 2
        if first < 0 or last > len(self.residual):
            return None
        shape = model_shape.shape(round(mass))
        unit = shape((np.arange(first, last) - position) / fwhm) / (fwhm * shape.area_per_height)
        return float((self.residual + fit.mean_model)[first:last] @ unit / (unit @ unit))

    def at(self, mass):
        """Size of a peak at ``mass`` in the residual: (mass, area, sigma, fitted signal nearby, width, own sigma) or None.

        ``area`` may be negative (the fit put more there than the data hold). ``sigma``
        is the scatter if nothing were there, ``own sigma`` the uncertainty of the area
        itself. None if the place lies outside the recorded range.
        """
        fit, residual, variance = self.fit, self.residual, self.variance
        model_shape, cal, n_bins = fit.peak_shape.model, fit.calibration, len(residual)
        width = mass / float(model_shape.resolution(mass))
        position = float(cal.bin(mass))
        fwhm = float(cal.bin(mass + width / 2.0) - cal.bin(mass - width / 2.0))
        first, last = int(position - 3.0 * fwhm), int(position + 3.0 * fwhm) + 2
        if first < 0 or last > n_bins:
            return None
        shape = model_shape.shape(round(mass))  # the shape changes slowly with mass
        unit = shape((np.arange(first, last) - position) / fwhm) / (fwhm * shape.area_per_height)
        norm = unit @ unit
        area = (residual[first:last] @ unit) / norm
        sigma = np.sqrt(variance[first:last] @ unit**2) / norm
        a, b = max(int(position - 1.5 * fwhm), 0), min(int(position + 1.5 * fwhm) + 1, n_bins)
        # the uncertainty of the leftover itself: its own ions count too (sigma is the scatter if nothing were there)
        own = np.sqrt((variance[first:last] + max(area, 0.0) * unit * fit.units_per_ion / len(fit.time)) @ unit**2) / norm
        return mass, area, sigma, self.fitted[b] - self.fitted[a], width, own


def unexplained_signal(fit, peak_list=None, min_significance=6.0, min_fraction=0.1, min_cps=0.0,
                       tolerance_fwhm=0.2, max_formulas=3, extra_elements=None, blanked=(), min_wing_fraction=3e-4,
                       library=None, ranges=None, max_attached=0):
    """Return the peaks left over in the file-average residual, largest first.

    The residual (data minus baseline minus fitted peaks) is searched with a peak of
    the local shape and width. A place is reported if a peak there would be at least
    ``min_significance`` times its counting uncertainty, at least ``min_cps``, and
    at least ``min_fraction`` of the fitted signal within 1.5 FWHM. The last
    condition keeps the small mismatch between real and modelled peak shape, which
    scales with the peak, out of the report. For the same reason a place must hold
    at least ``min_wing_fraction`` of the largest fitted peak within 5 FWHM: that far
    the measured peak shape reaches, and its wings are known no better than that.
    The significance asked for is high
    because tens of thousands of places are tried and counts are few between peaks.

    ``peak_list`` is the `peaklist.PeakList` that was fitted; with it the report names
    the nearest peak and switched-off table entries or isotope peaks at the place.
    Candidate formulas are those within ``tolerance_fwhm`` peak widths; they are made
    of C, H, N, O and the ``extra_elements``, as clusters with up to ``max_attached`` attached
    molecules (see `peaklist.candidate_formulas`).
    With ``library`` (a `library.Library`) the known ions within that distance are
    named first; made-up formulas follow only as far as ``max_formulas`` allows.
    Beside a fitted peak the library is searched further towards that peak, because
    the residue of a second ion lies further from the fitted peak than the ion does.
    With ``ranges`` (pairs of low, high in m/z) only these parts of the mass axis are
    searched.
    Nothing is reported within the m/z ranges ``blanked`` (pairs of low, high), where
    the instrument suppresses the signal and what is left is no peak.
    """
    model_shape, cal = fit.peak_shape.model, fit.calibration
    n_bins = len(fit.mean_spectrum)
    probe = LeftOver(fit).at

    # Walk along the mass axis in steps of a quarter peak width.
    low_mass = max(float(cal.mass(1.0)) if np.isfinite(cal.mass(1.0)) else 1.0, 10.0)
    high_mass = float(cal.mass(n_bins - 2))
    found = []
    margin = 2.0  # peak widths searched beyond each range, so that its ends are judged like the rest
    spans = [(low_mass, high_mass)] if ranges is None else sorted(
        (max(low * (1.0 - margin / float(model_shape.resolution(low))), low_mass),
         min(high * (1.0 + margin / float(model_shape.resolution(high))), high_mass)) for low, high in ranges)
    reached = -np.inf
    for low, high in spans:
        mass = max(low, reached)  # ranges that touch are walked once
        while mass < high:
            place = probe(mass)
            if place is not None:
                found.append(place)
            mass += 0.25 * place[4] if place is not None else 0.25 * mass / float(model_shape.resolution(mass))
        reached = max(reached, mass)
    if not found:
        return []
    mass, area, sigma, nearby, width, own_sigma = np.array(found).T
    significance = area / np.maximum(sigma, 1e-12)
    keep = (significance >= min_significance) & (area >= min_fraction * nearby) & (area * fit.counts_to_cps >= min_cps)
    if ranges is not None:
        keep &= np.any([(mass >= low) & (mass < high) for low, high in ranges], axis=0) if len(ranges) else False
    for low, high in blanked:
        keep &= (mass < low) | (mass > high)
    wing = np.zeros(len(mass))  # the largest fitted peak within reach of each place, in the units of area
    with np.errstate(invalid="ignore"):
        peak_areas = np.nanmean(fit.cps, axis=0) / fit.counts_to_cps
    for peak_mass, peak_area in zip(fit.masses, peak_areas):
        if np.isfinite(peak_area) and peak_area > 0:
            near = np.abs(mass - peak_mass) <= 5.0 * width
            wing[near] = np.maximum(wing[near], peak_area)
    keep &= area >= min_wing_fraction * wing
    # A leftover peak also raises the search result on its flanks; only the place
    # where the result is highest within one peak width (four steps) either way counts.
    padded = np.pad(area, 4, constant_values=-np.inf)
    keep &= area >= np.max([padded[shift : shift + len(area)] for shift in range(9)], axis=0)

    # Take the most significant place first and nothing else within 1.5 peak widths of it.
    chosen = []
    for i in np.argsort(-significance):
        if keep[i] and all(abs(mass[i] - mass[j]) > 1.5 * width[i] for j in chosen):
            chosen.append(i)

    # The walk finds a place to a quarter of a peak width. Between its neighbours on the walk the
    # mass is now settled: where a peak of the local shape takes up most of the residual.
    for i in chosen:
        offsets = np.linspace(-0.25, 0.25, 21)
        trials = [probe(mass[i] + offset * width[i]) for offset in offsets]
        sizes = np.array([trial[1] if trial is not None else -np.inf for trial in trials])
        best = int(np.argmax(sizes))
        shift = 0.0
        if 0 < best < len(sizes) - 1 and np.all(np.isfinite(sizes[best - 1 : best + 2])):
            left, top, right = sizes[best - 1 : best + 2]
            bend = left - 2.0 * top + right
            shift = 0.5 * (left - right) / bend if bend < 0 else 0.0  # the top of the parabola through the three
        finer = probe(mass[i] + (offsets[best] + shift * (offsets[1] - offsets[0])) * width[i])
        if finer is not None and finer[1] >= sizes[best]:
            trials[best] = finer
        mass[i], area[i], _, _, _, own_sigma[i] = trials[best]

    listed = np.asarray(fit.masses)
    names = peak_list.names if peak_list is not None else [f"{m:.4f}" for m in listed]
    isotopes = peak_list.isotope_peaks() if peak_list is not None else []
    report = []
    for i in chosen:
        k = int(np.argmin(np.abs(listed - mass[i])))
        tolerance = tolerance_fwhm * width[i]
        off = tuple(p.name for p in (peak_list.unused if peak_list is not None else ())
                    if abs(p.mass - mass[i]) <= 2.0 * tolerance)
        parents = tuple(names[j] for j, satellites in enumerate(isotopes)
                        if any(abs(m - mass[i]) <= 2.0 * tolerance and ratio >= 0.001 for m, ratio in satellites))
        known = []
        if library is not None:
            # A second ion beside a fitted peak leaves its residue further out than it lies: the fitted
            # peak has taken up the part next to it. Towards a fitted peak closer than 1.5 peak widths
            # the library is therefore searched up to half the way to that peak.
            gap = float(listed[k] - mass[i])
            reach = max(tolerance, 0.5 * abs(gap)) if abs(gap) < 1.5 * width[i] else tolerance
            low, high = (mass[i] - tolerance, mass[i] + reach) if gap > 0 else (mass[i] - reach, mass[i] + tolerance)
            inside = library.near(0.5 * (low + high), 0.5 * (high - low))
            known = sorted(((formula, exact, (exact / mass[i] - 1.0) * 1e6) for formula, exact, _ in inside),
                           key=lambda item: abs(item[2]))[:max_formulas]
        made_up = [item for item in candidate_formulas(mass[i], tolerance / mass[i] * 1e6, extra=extra_elements, attached=max_attached)
                   if not any(abs(item[1] / other[1] - 1.0) * 1e6 <= 1.0 for other in known)]
        formulas = tuple(known + made_up)[:max_formulas]
        report.append(Unexplained(float(mass[i]), float(area[i] * fit.counts_to_cps), float(own_sigma[i] * fit.counts_to_cps),
                                  names[k], float(abs(listed[k] - mass[i]) / width[i]), off, parents, formulas, len(known)))
    return sorted(report, key=lambda item: -item.cps)


@dataclass(frozen=True)
class PeakCheck:
    """Findings for one fitted peak.

    mean_cps, mean_sigma : file average and its counting uncertainty.
    separation, inflation : distance to the nearest fitted peak in FWHM, and the
        factor by which neighbours enlarge this peak's uncertainty.
    neighbour : name of the nearest fitted peak ("" if none within 3 FWHM).
    correlation : correlation in time between this peak and that neighbour.
    remarks : what looks doubtful; empty if nothing does.
    """

    name: str
    mass: float
    mean_cps: float
    mean_sigma: float
    separation: float
    inflation: float
    neighbour: str
    correlation: float
    remarks: tuple


def peak_checks(fit, names=None, detection=3.0, max_inflation=2.0, follow_correlation=0.9, follow_fwhm=1.5):
    """Return a `PeakCheck` for every fitted peak.

    Remarks are made when a peak
    - is "not detected": its file average is within ``detection`` uncertainties of zero;
    - is "negative": its file average is below zero by more than that, which points
      to a wrong mass, a peak shape problem or an over-fitted neighbourhood;
    - is "not separable from <neighbour>": neighbours enlarge its uncertainty by
      more than ``max_inflation``; only the sum with the neighbour is well known;
    - "follows <neighbour>": it is the weaker of two peaks closer than
      ``follow_fwhm`` whose time series correlate above ``follow_correlation``
      (or mirror each other below minus that). The two may be one signal split in
      two. Compounds that really vary together look the same, so this is a prompt
      to look, not a verdict.
    """
    masses = np.asarray(fit.masses)
    names = list(names) if names is not None else [f"{m:.4f}" for m in masses]
    n = np.sum(np.isfinite(fit.cps), axis=0)
    mean = np.where(n > 0, np.nansum(fit.cps, axis=0) / np.maximum(n, 1), np.nan)  # nan for a peak that was not fitted
    mean_sigma = np.sqrt(np.nansum(fit.sigma**2, axis=0)) / np.maximum(n, 1)
    width = masses / fit.peak_shape.model.resolution(masses)
    checks = []
    for k, mass in enumerate(masses):
        others = np.abs(masses - mass)
        others[k] = np.inf
        j = int(np.argmin(others)) if len(masses) > 1 else k
        near = j != k and others[j] <= 3.0 * width[k]
        correlation = np.nan
        if near:
            ok = np.isfinite(fit.cps[:, k]) & np.isfinite(fit.cps[:, j])
            if ok.sum() > 2 and np.std(fit.cps[ok, k]) > 0 and np.std(fit.cps[ok, j]) > 0:
                correlation = float(np.corrcoef(fit.cps[ok, k], fit.cps[ok, j])[0, 1])
        remarks = []
        if not np.isfinite(mean[k]):
            remarks.append("not fitted (outside the recorded mass range)")
        elif mean[k] < -detection * mean_sigma[k]:
            remarks.append("negative")
        elif mean[k] < detection * mean_sigma[k]:
            remarks.append("not detected")
        if near and fit.inflation[k] > max_inflation:
            remarks.append(f"not separable from {names[j]}")
        if (near and others[j] <= follow_fwhm * width[k] and abs(correlation) >= follow_correlation
                and abs(mean[k]) < abs(mean[j])):
            remarks.append(f"{'follows' if correlation > 0 else 'mirrors'} {names[j]}")
        checks.append(PeakCheck(names[k], float(mass), float(mean[k]), float(mean_sigma[k]), float(fit.separation[k]),
                                float(fit.inflation[k]), names[j] if near else "", correlation, tuple(remarks)))
    return checks
