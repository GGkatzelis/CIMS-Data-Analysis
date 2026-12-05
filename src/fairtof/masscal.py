"""Mass calibration: the relation between time-of-flight bin and m/z.

Two models are available:

- "sqrt":  bin = p1 * sqrt(m/z) + p2      (the recorder's model, exponent fixed at 0.5)
- "power": bin = p1 * (m/z)**p3 + p2      (exponent fitted)

The steps are: locate each calibrant peak to a fraction of a bin (`peak_position`),
fit the model through the located peaks (`fit_calibration`), and report how well
each calibrant is reproduced, including when it is left out of the fit
(`leave_one_out_ppm`). `calibrate_file` repeats this on blocks of spectra to follow
drift during a file.

Outside the mass range of the calibration ions a model is carried on untested, and
the lightest ions may lie tens of ppm beside it. Ions there that are strong
can be followed one by one: the axis is shifted to pass through each of
them, with the shift interpolated in between and falling to zero at the outermost
calibration ion (`follow`). Inside the range of the calibration ions nothing changes.

Choose calibrants that are isolated and not saturated: a saturated peak (e.g. O2+ on
the Juelich PTR-ToF) is located 20 ppm too low and must not be used.

Planned: calibration interpolated to each single spectrum, and position uncertainties
from counting statistics.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))
_N_PARAMETERS = {"sqrt": 2, "power": 3}


def bin_to_mass(bins, p1, p2, p3=0.5):
    """Return m/z for (fractional) bin numbers under bin = p1 * (m/z)**p3 + p2."""
    with np.errstate(invalid="ignore"):  # bins below m/z 0 have no mass and give nan
        return ((np.asarray(bins, dtype=float) - p2) / p1) ** (1.0 / p3)


def mass_to_bin(mass, p1, p2, p3=0.5):
    """Return the fractional bin number of m/z values under bin = p1 * (m/z)**p3 + p2."""
    return p1 * np.asarray(mass, dtype=float) ** p3 + p2


@dataclass(frozen=True)
class Calibration:
    """Parameters of bin = p1 * (m/z)**p3 + p2, and optionally a local shift on top of it.

    ``nodes`` are bins of that model (rising) and ``shifts`` what is added there, in bins;
    in between the shift is interpolated, beyond the first and last node it stays as it is
    there (see `follow`).
    """

    p1: float
    p2: float
    p3: float = 0.5
    nodes: tuple = ()
    shifts: tuple = ()

    def mass(self, bins):
        if len(self.nodes):
            bins = np.asarray(bins, dtype=float)
            bins = bins - np.interp(bins, np.add(self.nodes, self.shifts), self.shifts)
        return bin_to_mass(bins, self.p1, self.p2, self.p3)

    def bin(self, mass):
        smooth = mass_to_bin(mass, self.p1, self.p2, self.p3)
        return smooth + np.interp(smooth, self.nodes, self.shifts) if len(self.nodes) else smooth


def peak_position(spectrum, guess_bin, search_bins):
    """Locate the peak nearest to ``guess_bin``; return (position, FWHM) in bins.

    The apex is searched within ``guess_bin`` +- ``search_bins``. A Gaussian is then
    fitted to the bins above half height only, so that peak tails and neighbouring
    peaks do not pull the position. The fit is a weighted parabola through the
    logarithm of the signal (Guo 2011, doi:10.1109/MSP.2011.941846), which needs no
    iteration. Returns (nan, nan) if no peak can be fitted, or if the peak found has its
    top outside the range searched (the flank of a neighbour is not a peak of its own).
    """
    spectrum = np.asarray(spectrum, dtype=float)
    if not (np.isfinite(guess_bin) and np.isfinite(search_bins) and 0 <= guess_bin <= len(spectrum) - 1):
        return np.nan, np.nan  # the place lies outside the recorded range
    centre, search = int(round(guess_bin)), int(np.ceil(search_bins))
    low, high = max(centre - 4 * search, 0), min(centre + 4 * search + 1, len(spectrum))
    wide = spectrum[low:high]
    floor = np.percentile(wide, 5)
    smooth = np.convolve(wide, np.ones(3) / 3.0, mode="same")
    first, last = max(centre - search - low, 1), min(centre + search + 1 - low, len(wide) - 1)
    if last - first < 3:
        return np.nan, np.nan
    apex = first + int(np.argmax(smooth[first:last]))
    half = floor + 0.5 * (smooth[apex] - floor)
    left = right = apex
    while left > 0 and wide[left - 1] > half:
        left -= 1
    while right < len(wide) - 1 and wide[right + 1] > half:
        right += 1
    if right - left < 2:
        return np.nan, np.nan
    x = np.arange(left, right + 1) - apex
    y = wide[left : right + 1] - floor
    if np.any(y <= 0):
        return np.nan, np.nan
    # Weighted least squares of ln(y) = a + b x + c x^2 with weights y (i.e. y^2 on squares).
    c, b, _ = np.polyfit(x, np.log(y), 2, w=y)
    if c >= 0:
        return np.nan, np.nan
    position = low + apex - b / (2.0 * c)
    if abs(position - guess_bin) > search_bins + 1.0:
        return np.nan, np.nan  # the flank of a peak whose top lies outside the range searched
    return position, _FWHM_PER_SIGMA * np.sqrt(-0.5 / c)


def fit_calibration(bins, masses, model="sqrt"):
    """Fit the calibration model through located calibrant peaks."""
    bins, masses = np.asarray(bins, dtype=float), np.asarray(masses, dtype=float)
    if model not in _N_PARAMETERS:
        raise ValueError(f"unknown model {model!r}")
    if len(bins) < _N_PARAMETERS[model]:
        raise ValueError(f"model {model!r} needs at least {_N_PARAMETERS[model]} calibrants, got {len(bins)}")
    p1, p2 = np.polyfit(np.sqrt(masses), bins, 1)
    if model == "sqrt":
        return Calibration(p1, p2)
    # Iterated to the limit of the number format: stopping earlier leaves differences of 1e-5 ppm between machines.
    fit = least_squares(lambda p: mass_to_bin(masses, *p) - bins, [p1, p2, 0.5], x_scale=[abs(p1), abs(p2) + 1.0, 0.5],
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return Calibration(*fit.x)


def residuals_ppm(calibration, bins, masses):
    """Return (calibrated m/z - true m/z) / true m/z in ppm for each calibrant."""
    masses = np.asarray(masses, dtype=float)
    return (calibration.mass(bins) - masses) / masses * 1e6


def leave_one_out_ppm(bins, masses, model="sqrt"):
    """Return, for each calibrant, its error in ppm when the fit is made without it.

    This is the honest accuracy estimate: a calibrant that took part in the fit is
    always reproduced better than an unknown ion at the same mass would be.
    """
    bins, masses = np.asarray(bins, dtype=float), np.asarray(masses, dtype=float)
    errors = np.full(len(bins), np.nan)
    if len(bins) - 1 < _N_PARAMETERS[model]:
        return errors
    for i in range(len(bins)):
        keep = np.arange(len(bins)) != i
        errors[i] = residuals_ppm(fit_calibration(bins[keep], masses[keep], model), bins[i], masses[i])
    return errors


@dataclass(frozen=True)
class CalibrationResult:
    """Calibration of one (averaged) spectrum.

    ``bins`` and ``fwhm_bins`` hold the located position and width of each calibrant
    (nan where no peak was found); ``residual_ppm`` is nan for calibrants not used.
    """

    calibration: Calibration
    bins: np.ndarray
    fwhm_bins: np.ndarray
    residual_ppm: np.ndarray


def follow(calibration, spectrum, followed, low, high, search_ppm=300.0):
    """Shift the mass axis to pass through ions outside the mass range ``low`` to ``high`` of the calibration ions.

    ``followed`` holds (m/z, expected distance from the axis in ppm) of each such ion, as found
    over the whole file (`select_calibrants`). Each is located in ``spectrum`` within
    ``search_ppm`` of the expected place: the distance was seen to drift by some 10 ppm
    within an hour, so every block has its own. Where no peak is found the expected place
    is taken. The shift is zero at ``low`` and ``high`` and so in between. Returns the `Calibration` with these nodes.
    """
    followed = np.atleast_2d(np.asarray(followed, dtype=float))
    order = np.argsort(followed[:, 0])
    masses, expected = followed[order, 0], followed[order, 1]
    if np.any((masses >= low) & (masses <= high)):
        raise ValueError("an ion can be followed only outside the mass range of the calibration ions")
    smooth = calibration.bin(masses)
    reach = calibration.bin(masses * (1.0 + search_ppm * 1e-6)) - smooth
    shifts = calibration.bin(masses * (1.0 + expected * 1e-6)) - smooth
    for k in range(len(masses)):
        position = peak_position(spectrum, smooth[k] + shifts[k], reach[k])[0]
        if np.isfinite(position):
            shifts[k] = position - smooth[k]
    below = masses < low
    nodes = np.concatenate([smooth[below], calibration.bin(np.array([low, high])), smooth[~below]])
    shifts = np.concatenate([shifts[below], [0.0, 0.0], shifts[~below]])
    return Calibration(calibration.p1, calibration.p2, calibration.p3, tuple(nodes.tolist()), tuple(shifts.tolist()))


def calibrate_spectrum(spectrum, masses, first_guess, model="power", search_ppm=300.0, reject_ppm=None, followed=None):
    """Locate the calibrants in one spectrum and fit the calibration.

    ``first_guess`` is a `Calibration` that is right to within ``search_ppm``, e.g.
    the recorder's own. Calibrants whose peak cannot be located are left out. With
    ``reject_ppm``, the calibrant with the largest residual is also left out and
    the fit repeated, as long as that residual exceeds ``reject_ppm`` and one more
    calibrant remains than the model has parameters. This guards against an ion
    that is missing in this spectrum, where noise or a neighbour is located instead.
    ``followed`` names ions outside the mass range of ``masses`` through which the axis
    is made to pass (see `follow`).
    """
    masses = np.asarray(masses, dtype=float)
    guess = first_guess.bin(masses)
    search = first_guess.bin(masses * (1.0 + search_ppm * 1e-6)) - guess
    located = np.array([peak_position(spectrum, g, s) for g, s in zip(guess, search)])
    bins, fwhm = located[:, 0], located[:, 1]
    found = np.isfinite(bins)
    while True:
        calibration = fit_calibration(bins[found], masses[found], model)
        residual = np.full(len(masses), np.nan)
        residual[found] = residuals_ppm(calibration, bins[found], masses[found])
        worst = int(np.nanargmax(np.abs(residual)))
        if reject_ppm is None or abs(residual[worst]) <= reject_ppm or found.sum() <= _N_PARAMETERS[model] + 1:
            if followed is not None and len(followed):
                calibration = follow(calibration, spectrum, followed, masses.min(), masses.max(), search_ppm)
            return CalibrationResult(calibration, bins, fwhm, residual)
        found[worst] = False


def calibrate_file(raw, masses, block=10, model="power", search_ppm=300.0):
    """Calibrate a raw file block by block.

    Spectra are averaged in consecutive blocks of ``block`` spectra and each average
    is calibrated, starting from the recorder's calibration. Returns the centre time
    of each block and the list of `CalibrationResult`.
    """
    first_guess = Calibration(*raw.instrument_calibration())
    times, results = [], []
    for start in range(0, raw.n_spectra, block):
        stop = min(start + block, raw.n_spectra)
        mean = raw.spectra(start, stop).mean(axis=0, dtype=float)
        results.append(calibrate_spectrum(mean, masses, first_guess, model, search_ppm))
        times.append(raw.time[start] + (raw.time[stop - 1] - raw.time[start]) / 2)
    return np.array(times), results


@dataclass(frozen=True)
class CalibrantSelection:
    """Outcome of `select_calibrants`: which candidate ions qualify as mass calibrants in a file.

    masses : m/z of the candidates, as given.
    used : True for the candidates that qualify.
    sound : True for the candidates that are present, strong and of normal width (whether or
        not they lie on the mass axis); these can serve to measure the peak shape.
    remark : for each candidate "" if used, otherwise why not.
    found : share of the tested blocks in which a peak was located.
    ions : median number of ions in the peak per block.
    resolution : median m / FWHM of the peak.
    offset_ppm, offset_scatter_ppm : median distance of the peak from the mass axis
        defined by the ions that are used, and its block-to-block scatter.
    followed : True for the candidates that are not used but through which the mass axis
        is made to pass (see `follow`); None if none was asked for.
    """

    masses: np.ndarray
    used: np.ndarray
    sound: np.ndarray
    remark: tuple
    found: np.ndarray
    ions: np.ndarray
    resolution: np.ndarray
    offset_ppm: np.ndarray
    offset_scatter_ppm: np.ndarray
    followed: np.ndarray = None


def _robust_calibration(bins, masses, model):
    """Fit the calibration so that a minority of misplaced peaks does not pull it."""
    start = fit_calibration(bins, masses, model)
    if len(bins) <= _N_PARAMETERS[model] + 1:
        return start
    parameters = [start.p1, start.p2] + ([start.p3] if model == "power" else [])
    exponent = () if model == "power" else (0.5,)
    per_ppm = 0.5e-6 * np.abs(bins - start.p2)  # bins per ppm of mass at each peak
    for scale in (50.0, 15.0, 5.0):  # tighten step by step, so the fit cannot lock on to the wrong peaks
        fit = least_squares(lambda p: (mass_to_bin(masses, *p, *exponent) - bins) / per_ppm, parameters, loss="cauchy",
                            f_scale=scale, x_scale=[abs(start.p1), abs(start.p2) + 1.0] + ([0.5] if model == "power" else []))
        parameters = list(fit.x)
    return Calibration(*parameters, *exponent)


def _settle(members, judge):
    """Repeat ``judge`` until the set of members it returns is the set it was given.

    ``judge`` takes a boolean array (who is a member) and returns (numbers, who
    passes when judged against these members). Returns the numbers of the last
    round and the settled set. A member may come back after it was left out; if
    the sets start to go round in a circle, a member that is left out stays out
    from then on, so the set can only shrink and the search ends.
    """
    seen = [members]
    while True:
        numbers, again = judge(members)
        if np.array_equal(again, members):
            return numbers, members
        if any(np.array_equal(again, earlier) for earlier in seen):
            again = members & again
            if np.array_equal(again, members):
                return numbers, members
        seen.append(again)
        members = again


def coarse_calibration(raw, masses, search_ppm, block=10, n_blocks=12, agree_ppm=50.0):
    """Find a first mass axis where the recorder's own calibration is too far off.

    ``masses`` are ions that are the strongest peak of their surroundings (reagent
    ions and their clusters). In the average of ``n_blocks`` blocks spread over the
    file each is taken to be the highest peak within ``search_ppm`` of where the
    recorder's calibration puts it. A square-root mass axis is fitted through them;
    while an ion lies further than ``agree_ppm`` from it, the one furthest off is
    left out (it was not the highest peak of its surroundings). Returns
    (Calibration, used, offset_ppm): the axis, which ions it rests on, and how far
    the recorder's calibration was off at each ion (nan where no peak was found).
    Raises ValueError if fewer than three ions agree.
    """
    masses = np.asarray(masses, dtype=float)
    recorder = Calibration(*raw.instrument_calibration())
    starts = np.unique(np.linspace(0, max(raw.n_spectra - block, 0), n_blocks).astype(int))
    mean = np.mean([raw.spectra(start, min(start + block, raw.n_spectra)).mean(axis=0, dtype=float) for start in starts], axis=0)
    bins = np.full(len(masses), np.nan)
    for k, mass in enumerate(masses):
        low = max(int(recorder.bin(mass * (1.0 - search_ppm * 1e-6))), 0)
        high = min(int(recorder.bin(mass * (1.0 + search_ppm * 1e-6))) + 1, len(mean))
        if high - low < 5:
            continue
        apex = low + int(np.argmax(mean[low:high]))
        bins[k] = peak_position(mean, apex, 3.0)[0]
    offset = (recorder.mass(bins) / masses - 1.0) * 1e6
    used = np.isfinite(bins)
    while True:
        if used.sum() < 3:
            raise ValueError(f"coarse calibration: only {int(used.sum())} of {len(masses)} ions agree on one mass axis within "
                             f"{agree_ppm:g} ppm; name more ions that are the strongest peak of their surroundings")
        axis = fit_calibration(bins[used], masses[used], "sqrt")
        off = np.abs(residuals_ppm(axis, bins[used], masses[used]))
        if off.max() <= agree_ppm:
            return axis, used, offset
        used[np.flatnonzero(used)[int(np.argmax(off))]] = False


def _clean_resolution(masses, resolution, passed):
    """Resolution a clean peak has at each of ``masses``, judged from the candidates that ``passed``.

    Resolution may rise with mass (seen: 4800 at m/z 18, 7200 at 36, 8900 above 100), so the
    candidates are compared with a line in ln(m/z) and not with one number. A second peak
    underneath only ever widens a peak, so the clean peaks are the narrow ones: the line is laid
    through the middle of the candidates (median of the slopes between all pairs) and then raised
    to the 75th percentile of what they have above or below it. With fewer than four candidates,
    or all at nearly one mass, the line is level.
    """
    x, y = np.log(masses[passed]), resolution[passed]
    slope = 0.0
    if len(x) >= 4 and np.ptp(x) > 0.5:
        i, j = np.triu_indices(len(x), 1)
        apart = np.abs(x[i] - x[j]) > 0.1
        if apart.any():
            slope = float(np.median((y[i] - y[j])[apart] / (x[i] - x[j])[apart]))
    level = np.percentile(y - slope * x, 75)
    return level + slope * np.log(masses)


def select_calibrants(raw, masses, block=10, model="power", search_ppm=300.0, n_blocks=12, min_found=0.9,
                      min_ions=5000.0, width_range=(0.85, 1.2), max_offset_ppm=5.0, max_scatter_ppm=5.0, follow=None):
    """Test candidate calibration ions on a raw file and say which qualify.

    ``n_blocks`` blocks of ``block`` spectra, spread over the file, are averaged and
    every candidate is looked for in each. A candidate qualifies if

    * a peak is found in at least ``min_found`` of the blocks,
    * it holds at least ``min_ions`` ions per block (fewer give a noisy position),
    * its resolution is within ``width_range`` times the resolution of the clean
      candidates at its mass (a line in ln(m/z) through those that passed so far,
      raised to their 75th percentile; wider: a second peak underneath; narrower:
      no real peak),
    * it lies within ``max_offset_ppm`` of the mass axis that the qualifying ions
      define together, and this distance scatters by less than ``max_scatter_ppm``
      from block to block.

    The last test starts from a fit that tolerates misplaced peaks and is repeated
    until the set no longer changes. It cannot judge the lightest and the heaviest
    ion well: a mass axis always passes close to its end points. Raises ValueError
    if too few candidates qualify for the calibration model.

    ``follow`` marks candidates (True) through which the mass axis may be made to pass if
    they do not qualify and lie outside the mass range of those that do: there the model is
    carried on untested, and the lightest ions were seen 10 to 80 ppm beside it, each by
    its own amount, which drifts during a file. Such an ion is followed if it is present
    and strong (the first two tests); neither its width nor the scatter of its position is
    tested, the lightest ions being wider than the others and their drift being what is to
    be followed. Mark only ions that are the main peak at their place.
    """
    masses = np.asarray(masses, dtype=float)
    n, needed = len(masses), _N_PARAMETERS[model] + 1
    first_guess = Calibration(*raw.instrument_calibration())
    starts = np.unique(np.linspace(0, max(raw.n_spectra - block, 0), n_blocks).astype(int))
    bins, widths, ions = (np.full((len(starts), n), np.nan) for _ in range(3))
    guess = first_guess.bin(masses)
    search = first_guess.bin(masses * (1.0 + search_ppm * 1e-6)) - guess
    for row, start in enumerate(starts):
        spectra = raw.spectra(start, min(start + block, raw.n_spectra))
        mean = spectra.mean(axis=0, dtype=float)
        for k in range(n):
            position, fwhm = peak_position(mean, guess[k], search[k])
            if np.isfinite(position) and position - fwhm >= 0 and position + fwhm < len(mean):
                low, high = int(position - fwhm), int(position + fwhm) + 1
                floor = np.percentile(mean[max(low - 4 * (high - low), 0) : high + 4 * (high - low)], 5)
                bins[row, k], widths[row, k] = position, fwhm
                ions[row, k] = (mean[low:high] - floor).sum() * len(spectra) / raw.units_per_ion
    found = np.isfinite(bins).mean(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a candidate found in no block: all nan, as intended
        typical_ions = np.nanmedian(ions, axis=0)
        # m / FWHM from bins: for a time-of-flight axis mass goes with the square of the flight time.
        resolution = np.nanmedian((bins - first_guess.p2) / (2.0 * widths), axis=0)
    remark = [""] * n
    for k in range(n):
        if found[k] < min_found:
            remark[k] = f"no peak found in {100 * (1 - found[k]):.0f} % of the blocks"
        elif typical_ions[k] < min_ions:
            remark[k] = f"too weak: {typical_ions[k]:.0f} ions per block"
    passed = np.array([not text for text in remark])
    if passed.any():
        reference = _clean_resolution(masses, resolution, passed)
        for k in np.flatnonzero(passed):
            ratio = resolution[k] / reference[k]
            if not width_range[0] <= ratio <= width_range[1]:
                remark[k] = (f"peak too {'wide' if ratio < 1 else 'narrow'}: resolution {resolution[k]:.0f}, "
                             f"others {reference[k]:.0f}")
        passed = np.array([not text for text in remark])
    if passed.sum() < needed:
        raise ValueError(f"only {int(passed.sum())} calibration ions are present, strong and of normal width; "
                         f"model {model!r} needs {needed}")

    def offsets(members, robust):
        """Distance in ppm of every candidate from the mass axis through ``members``, per block."""
        out = np.full(bins.shape, np.nan)
        for row in range(len(starts)):
            here = members & np.isfinite(bins[row])
            if here.sum() >= needed:
                fit = (_robust_calibration if robust else fit_calibration)(bins[row, here], masses[here], model)
                out[row] = residuals_ppm(fit, bins[row], masses)
        return out

    def judge(distance):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            middle = np.nanmedian(distance, axis=0)
            scatter = 1.4826 * np.nanmedian(np.abs(distance - middle), axis=0)
        return middle, scatter, passed & (np.abs(middle) <= max_offset_ppm) & (scatter <= max_scatter_ppm)

    def judge_from(members):
        if members.sum() < needed:
            raise ValueError(f"only {int(members.sum())} calibration ions agree on one mass axis; model {model!r} needs {needed}")
        return judge(offsets(members, robust=False))

    _, _, start = judge(offsets(passed, robust=True))
    (middle, scatter), used = _settle(start, lambda members: (lambda m, s, again: ((m, s), again))(*judge_from(members)))
    for k in np.flatnonzero(passed & ~used):
        if abs(middle[k]) > max_offset_ppm:
            remark[k] = f"{middle[k]:+.0f} ppm from the mass axis of the other ions"
        else:
            remark[k] = f"position unsteady: scatter {scatter[k]:.0f} ppm"
    followed = None
    if follow is not None:
        with np.errstate(invalid="ignore"):
            followed = (np.asarray(follow, dtype=bool) & ~used & (found >= min_found) & (typical_ions >= min_ions)
                        & np.isfinite(middle)
                        & ((masses < masses[used].min()) | (masses > masses[used].max())))
        for k in np.flatnonzero(followed):
            remark[k] = (f"{middle[k]:+.0f} ppm from the mass axis of the ions used and outside their mass range: "
                         "the mass axis follows this ion")
    return CalibrantSelection(masses, used, passed, tuple(remark), found, typical_ions, resolution, middle, scatter, followed)
