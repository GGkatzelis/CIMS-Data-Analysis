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

A node of a single spectrum rests on few counts and is noisy. The baseline changes
slowly, so it is best taken from the mean of a block of consecutive spectra.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def measure_baseline(spectrum, calibration, window=DEFAULT_WINDOW, parts=8):
    """Measure the baseline of ``spectrum`` (ideally the mean of a block of spectra).

    ``window`` is the range, as a fraction above each whole-number m/z, that is taken
    as free of peaks; it is split into ``parts`` equal parts and the median of their
    means is the node value, so a peak that covers fewer than half of the parts does
    not raise the baseline. More parts reject peaks better, but each part then holds
    fewer counts, and the median of very few counts is biased low.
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
    return Baseline(np.asarray(calibration.bin(centre), dtype=float), centre, np.median(means, axis=1))
