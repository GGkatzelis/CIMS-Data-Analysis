"""Synthetic spectra with known peak positions and areas.

Real data cannot tell how accurate a processing step is, because the true answer is
unknown. These spectra have a known answer, so calibration, peak-shape and fitting
code can be scored against it.
"""

import numpy as np
from scipy.special import erf

from fairtof.masscal import bin_to_mass

_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def synthetic_spectrum(n_samples, p1, p2, peaks, resolution, baseline=0.0, rng=None):
    """Return one spectrum of ion counts per bin.

    Parameters
    ----------
    n_samples : number of time-of-flight bins.
    p1, p2 : calibration, bin = p1 * sqrt(m/z) + p2.
    peaks : iterable of (m/z, area in counts). Peaks are Gaussian in m/z.
    resolution : m/z divided by peak full width at half maximum, a number or a function of m/z.
    baseline : expected counts per bin added everywhere.
    rng : ``numpy.random.Generator`` for Poisson counting noise; None returns the
        noise-free expectation.
    """
    # Integrate each Gaussian exactly over every bin (difference of its cumulative
    # distribution at the bin edges), so that the peak area is conserved.
    edges = bin_to_mass(np.arange(n_samples + 1) - 0.5, p1, p2)
    expected = np.full(n_samples, float(baseline))
    for mass, area in peaks:
        r = resolution(mass) if callable(resolution) else resolution
        sigma = mass / r / _FWHM_PER_SIGMA
        cdf = 0.5 * (1.0 + erf((edges - mass) / (sigma * np.sqrt(2.0))))
        expected += area * np.diff(cdf)
    return expected if rng is None else rng.poisson(expected).astype(float)
