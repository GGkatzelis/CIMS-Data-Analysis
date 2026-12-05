"""Baseline of a spectrum: the signal that is present between the peaks.

Ions of almost any composition have an exact mass close to a whole number, so the
part of each unit-mass interval that lies well away from the whole numbers holds no
peaks. The mean signal there is the baseline at that point (a "node"); between
nodes the baseline is interpolated linearly.

Between the peaks a single spectrum holds only a few scattered ion counts, most
bins being empty. A median or a low percentile of the bins would therefore be zero;
the estimate has to be a mean. To keep it from being raised by a peak that does
fall into the window, the window is split into parts and the median of the part
means is used.

The median of a few ion counts lies below their mean: with one ion per part on average, the
median of eight parts is 15 % low. How far depends on nothing but the mean number of ions per
part and follows from counting statistics (`median_of_counts`), so where the number of ions is
known the node value is raised by that factor. Below about one ion per part the median is mostly
zero and says too little to be corrected in full.

A node of a single spectrum rests on few counts and is noisy. The baseline changes
slowly, so it is best taken from the mean of a block of consecutive spectra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# Part of each unit-mass interval taken as free of peaks. Ions rich in hydrogen lie up
# to about 0.3 above a whole number at m/z 300, ions with halogens up to about 0.1
# below one; the window stays clear of both where the peaks are narrow enough.
DEFAULT_WINDOW = (0.4, 0.8)


@dataclass(frozen=True)
class Baseline:
    """Baseline nodes of one spectrum.

    bins : position of each node on the bin axis.
    masses : the same positions in m/z.
    values : baseline at each node, in spectrum units per bin.
    """

    bins: np.ndarray
    masses: np.ndarray
    values: np.ndarray

    def __call__(self, bins):
        """Return the baseline at ``bins``; constant beyond the first and last node."""
        return np.interp(bins, self.bins, self.values)

    def spectrum(self, n_samples):
        """Return the baseline for every bin of a spectrum of ``n_samples`` bins."""
        return self(np.arange(n_samples))


def ions_per_unit(raw, n_spectra):
    """Return the ions behind one unit of the mean of ``n_spectra`` spectra of ``raw`` (None if the file does not say)."""
    one_ion = getattr(raw, "units_per_ion", None)
    return n_spectra / one_ion if one_ion else None


def median_of_counts(mean, parts):
    """Return the expected median of ``parts`` independent ion counts that each have the mean ``mean``.

    Exact for counts that follow the Poisson distribution, from the distribution of the middle
    ones of ``parts`` values in order of size (for an even number the mean of the two middle ones,
    as `numpy.median` takes it).
    """
    top = int(mean + 12.0 * math.sqrt(mean) + 25.0)
    k = np.arange(top + 1)
    below = np.minimum(np.cumsum(np.exp(-mean + k * math.log(mean) - np.array([math.lgamma(i + 1.0) for i in k]))), 1.0)

    def in_order(rank):  # expected value of the rank-th smallest
        reached = sum(math.comb(parts, j) * below**j * (1.0 - below) ** (parts - j) for j in range(rank, parts + 1))
        return float(np.sum(1.0 - reached))

    return in_order(parts // 2 + 1) if parts % 2 else 0.5 * (in_order(parts // 2) + in_order(parts // 2 + 1))


@lru_cache(maxsize=None)
def _median_table(parts):
    """Mean counts per part from 0.05 to 300 and the median of ``parts`` such counts that each gives."""
    means = np.exp(np.linspace(math.log(0.05), math.log(300.0), 90))
    return means, np.array([median_of_counts(float(mean), parts) for mean in means])


def measure_baseline(spectrum, calibration, window=DEFAULT_WINDOW, parts=8, ions_per_unit=None):
    """Measure the baseline of ``spectrum`` (ideally the mean of a block of spectra).

    ``window`` is the range, as a fraction above each whole-number m/z, that is taken
    as free of peaks; it is split into ``parts`` equal parts and the median of their
    means is the node value, so a peak that covers fewer than half of the parts does
    not raise the baseline. More parts reject peaks better, but each part then holds
    fewer counts, and the median of very few counts is biased low.

    ``ions_per_unit`` is the number of ions behind one unit of ``spectrum`` (for the mean of a
    block: spectra in the block divided by the signal of one ion). With it the node values are
    corrected for that bias (`median_of_counts`); without it they are the plain medians. Above 300
    ions per part the bias is below 0.1 % and nothing is changed.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    n = len(spectrum)
    low, high = window
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"window {window} must lie within 0 to 1")
    # Whole-number masses whose window lies completely on the recorded bin axis.
    # (Bin 0 may lie below m/z 0, where a calibration has no mass to give.)
    nominal = np.arange(1, max(int(np.floor(calibration.mass(n - 1) - high)), 0) + 1)
    nominal = nominal[calibration.bin(nominal + low) >= 0.0]
    if len(nominal) == 0:
        raise ValueError("the spectrum covers no complete baseline window")
    fractions = np.linspace(low, high, parts + 1)
    edges = np.rint(calibration.bin(nominal[:, None] + fractions[None, :])).astype(int)
    edges = np.clip(edges, 0, n)
    total = np.concatenate(([0.0], np.cumsum(spectrum)))
    width = np.diff(edges, axis=1)
    if np.any(width < 1):
        raise ValueError("a baseline window part is narrower than one bin; use fewer parts")
    means = (total[edges[:, 1:]] - total[edges[:, :-1]]) / width
    centre = nominal + (low + high) / 2.0
    values = np.median(means, axis=1)
    if ions_per_unit is not None:
        true_mean, median = _median_table(parts)
        counts = values * np.median(width, axis=1) * ions_per_unit  # the median as ions per part
        inside = (counts > median[0]) & (counts < median[-1])
        values = np.where(inside, values * np.interp(counts, median, true_mean) / np.where(inside, counts, 1.0), values)
    return Baseline(np.asarray(calibration.bin(centre), dtype=float), centre, values)
