"""Peak areas by fitting all peaks of a peak list at once.

After the baseline is subtracted, a spectrum is modelled as a sum of peaks whose
positions (from the mass calibration), widths and shapes (from the peak shape
model, both depending on m/z) are known. Only the areas are unknown, and the model is linear in them, so they follow
from linear least squares without iteration and without starting values.

Peaks whose fit windows overlap are solved together as one group; groups do not
influence each other. The matrices depend only on the calibration, so they are
built once for a block of spectra and then applied to every spectrum of the block.

Areas are not forced to be positive: a peak that is absent gives areas scattered
around zero, so that averages over time are not biased upwards.

The uncertainty returned with each area is the one from ion counting alone. It
grows where neighbouring peaks are too close to be told apart at the instrument's
resolution; it does not include errors of the calibration, the peak shape or the
peak list.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fairtof.baseline import measure_baseline
from fairtof.masscal import Calibration, calibrate_spectrum
from fairtof.peakshape import measure_peak_shape


class PeakFitter:
    """Fits the areas of the peaks at ``masses`` for spectra sharing one calibration.

    Parameters
    ----------
    masses : m/z of every peak to fit.
    calibration : `masscal.Calibration` valid for the spectra to be fitted.
    peak_shape : `peakshape.PeakShapeModel`, giving shape and resolution at each m/z.
    n_samples : number of bins of the spectra.
    half_window : each peak is fitted over this many FWHM on either side of its centre.

    Attributes
    ----------
    separation : distance of each peak to its nearest neighbour in units of FWHM
        (inf for a peak without neighbours). Below about 1 the two areas cannot be
        told apart well and their uncertainties are large.
    inside : False for peaks whose window is not completely on the bin axis; their
        areas are returned as nan.
    """

    def __init__(self, masses, calibration, peak_shape, n_samples, half_window=4.0):
        self.masses = np.asarray(masses, dtype=float)
        self.n_samples = n_samples
        position = np.asarray(calibration.bin(self.masses), dtype=float)
        half_fwhm_mass = self.masses / peak_shape.resolution(self.masses) / 2.0
        fwhm = np.asarray(calibration.bin(self.masses + half_fwhm_mass) - calibration.bin(self.masses - half_fwhm_mass))
        low = np.floor(position - half_window * fwhm).astype(int)
        high = np.ceil(position + half_window * fwhm).astype(int) + 1
        self.inside = (low >= 0) & (high <= n_samples)

        order = np.argsort(position)
        self.separation = np.full(len(self.masses), np.inf)
        gap = np.diff(position[order]) / ((fwhm[order][1:] + fwhm[order][:-1]) / 2.0)
        self.separation[order[1:]] = gap
        self.separation[order[:-1]] = np.minimum(self.separation[order[:-1]], gap)
        if np.any(gap < 0.02):
            twins = self.masses[order[1:]][gap < 0.02]
            raise ValueError(f"peaks at the same m/z cannot be fitted separately: {twins.tolist()}")

        # Group peaks with overlapping windows, then build each group's matrix: one
        # column per peak holding that peak with unit area, so the fitted
        # coefficients are areas (sums of spectrum values).
        self._groups = []
        members, group_high = [], None
        for k in order[self.inside[order]]:
            if members and low[k] >= group_high:
                self._groups.append(self._build(members, low, high, position, fwhm, peak_shape))
                members = []
            members.append(k)
            group_high = high[k] if len(members) == 1 else max(group_high, high[k])
        if members:
            self._groups.append(self._build(members, low, high, position, fwhm, peak_shape))

    def _build(self, members, low, high, position, fwhm, peak_shape):
        members = np.asarray(members)
        first, last = low[members].min(), high[members].max()
        bins = np.arange(first, last)
        design = np.zeros((len(bins), len(members)))
        for column, k in enumerate(members):
            window = slice(low[k] - first, high[k] - first)
            shape = peak_shape.shape(self.masses[k])
            design[window, column] = shape((bins[window] - position[k]) / fwhm[k]) / (fwhm[k] * shape.area_per_height)
        return members, first, last, design, np.linalg.pinv(design, rcond=1e-8)

    def fit(self, spectra, baseline=None, units_per_ion=1.0):
        """Return (areas, sigma), each of shape (n_spectra, n_peaks).

        ``spectra`` is one spectrum or an array (n_spectra, n_samples); ``baseline``
        an array of n_samples values, subtracted before the fit. Areas are sums of
        spectrum values; multiply by the raw file's ``counts_to_cps`` to get ions
        per second. ``units_per_ion`` is the spectrum value of one ion, needed for
        the counting uncertainty ``sigma``.
        """
        spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
        base = np.zeros(self.n_samples) if baseline is None else np.asarray(baseline, dtype=float)
        areas = np.full((len(spectra), len(self.masses)), np.nan)
        sigma = np.full_like(areas, np.nan)
        for members, first, last, design, solve in self._groups:
            group = spectra[:, first:last] - base[first:last]
            group_areas = group @ solve.T
            # Counting variance of each bin from the fitted model plus baseline
            # (not from the noisy data, which would bias weak peaks).
            expected = np.clip(group_areas @ design.T + base[first:last], 0.0, None)
            areas[:, members] = group_areas
            sigma[:, members] = np.sqrt((expected * units_per_ion) @ (solve**2).T)
        return areas, sigma

    def model(self, areas):
        """Return the fitted spectrum (without baseline) for one row of ``areas``."""
        out = np.zeros(self.n_samples)
        for members, first, last, design, _ in self._groups:
            out[first:last] += design @ np.nan_to_num(np.asarray(areas, dtype=float)[members])
        return out


@dataclass(frozen=True)
class FileFit:
    """Result of `fit_file`.

    time : start of each spectrum.
    masses : m/z of the fitted peaks.
    cps : ions per second, array (n_spectra, n_peaks).
    sigma : counting uncertainty of ``cps``.
    separation : distance of each peak to its nearest neighbour in FWHM (median over the file).
    peak_shape : the `peakshape.PeakShapeResult` used.
    calibration_residual_ppm : residuals of the calibrant ions, array (n_blocks, n_calibrants).
    """

    time: np.ndarray
    masses: np.ndarray
    cps: np.ndarray
    sigma: np.ndarray
    separation: np.ndarray
    peak_shape: object
    calibration_residual_ppm: np.ndarray


def fit_file(raw, masses, calibrant_masses, shape_masses=None, block=10, model="power", search_ppm=300.0,
             half_window=4.0, peak_shape=None):
    """Turn a raw file into ions per second for every peak at ``masses``.

    The file is processed in blocks of ``block`` spectra. For each block the mean
    spectrum gives the mass calibration (from ``calibrant_masses``) and the
    baseline; every spectrum of the block is then fitted on its own. The peak shape
    and resolution are measured first, over the whole file, from those calibrants
    that are listed in ``shape_masses`` (default: all of them), unless a
    `peakshape.PeakShapeResult` is passed as ``peak_shape``.
    """
    masses = np.asarray(masses, dtype=float)
    calibrant_masses = np.asarray(calibrant_masses, dtype=float)
    if peak_shape is None:
        peak_shape = measure_peak_shape(raw, calibrant_masses, shape_masses, block, model, search_ppm)
    first_guess = Calibration(*raw.instrument_calibration())
    cps = np.full((raw.n_spectra, len(masses)), np.nan)
    sigma = np.full_like(cps, np.nan)
    separation, residual = [], []
    for start in range(0, raw.n_spectra, block):
        stop = min(start + block, raw.n_spectra)
        spectra = raw.spectra(start, stop).astype(float)
        mean = spectra.mean(axis=0)
        calibrated = calibrate_spectrum(mean, calibrant_masses, first_guess, model, search_ppm)
        baseline = measure_baseline(mean, calibrated.calibration).spectrum(raw.n_samples)
        fitter = PeakFitter(masses, calibrated.calibration, peak_shape.model, raw.n_samples, half_window)
        areas, area_sigma = fitter.fit(spectra, baseline, raw.units_per_ion)
        cps[start:stop] = areas * raw.counts_to_cps
        sigma[start:stop] = area_sigma * raw.counts_to_cps
        separation.append(fitter.separation)
        residual.append(calibrated.residual_ppm)
    return FileFit(raw.time, masses, cps, sigma, np.median(separation, axis=0), peak_shape, np.array(residual))
