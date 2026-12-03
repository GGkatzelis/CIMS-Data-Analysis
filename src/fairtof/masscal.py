"""Mass calibration: the relation between time-of-flight bin and m/z.

Two models are available:

- "sqrt":  bin = p1 * sqrt(m/z) + p2      (the recorder's model, exponent fixed at 0.5)
- "power": bin = p1 * (m/z)**p3 + p2      (exponent fitted)

The steps are: locate each calibrant peak to a fraction of a bin (`peak_position`),
fit the model through the located peaks (`fit_calibration`), and report how well
each calibrant is reproduced, including when it is left out of the fit
(`leave_one_out_ppm`). `calibrate_file` repeats this on blocks of spectra to follow
drift during a file.

Choose calibrants that are isolated and not saturated: a saturated peak (e.g. O2+ on
the Juelich PTR-ToF) is located 20 ppm too low and must not be used.

Planned: calibration interpolated to each single spectrum, and position uncertainties
from counting statistics.
"""

from __future__ import annotations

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
    """Parameters of bin = p1 * (m/z)**p3 + p2."""

    p1: float
    p2: float
    p3: float = 0.5

    def mass(self, bins):
        return bin_to_mass(bins, self.p1, self.p2, self.p3)

    def bin(self, mass):
        return mass_to_bin(mass, self.p1, self.p2, self.p3)


def peak_position(spectrum, guess_bin, search_bins):
    """Locate the peak nearest to ``guess_bin``; return (position, FWHM) in bins.

    The apex is searched within ``guess_bin`` +- ``search_bins``. A Gaussian is then
    fitted to the bins above half height only, so that peak tails and neighbouring
    peaks do not pull the position. The fit is a weighted parabola through the
    logarithm of the signal (Guo 2011, doi:10.1109/MSP.2011.941846), which needs no
    iteration. Returns (nan, nan) if no peak can be fitted.
    """
    spectrum = np.asarray(spectrum, dtype=float)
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
    return low + apex - b / (2.0 * c), _FWHM_PER_SIGMA * np.sqrt(-0.5 / c)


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
    fit = least_squares(lambda p: mass_to_bin(masses, *p) - bins, [p1, p2, 0.5], x_scale=[abs(p1), abs(p2) + 1.0, 0.5])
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


def calibrate_spectrum(spectrum, masses, first_guess, model="power", search_ppm=300.0):
    """Locate the calibrants in one spectrum and fit the calibration.

    ``first_guess`` is a `Calibration` that is right to within ``search_ppm``, e.g.
    the recorder's own. Calibrants whose peak cannot be located are left out.
    """
    masses = np.asarray(masses, dtype=float)
    guess = first_guess.bin(masses)
    search = first_guess.bin(masses * (1.0 + search_ppm * 1e-6)) - guess
    located = np.array([peak_position(spectrum, g, s) for g, s in zip(guess, search)])
    bins, fwhm = located[:, 0], located[:, 1]
    found = np.isfinite(bins)
    calibration = fit_calibration(bins[found], masses[found], model)
    residual = np.full(len(masses), np.nan)
    residual[found] = residuals_ppm(calibration, bins[found], masses[found])
    return CalibrationResult(calibration, bins, fwhm, residual)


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
