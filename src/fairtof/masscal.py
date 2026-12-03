"""Mass calibration: the relation between time-of-flight bin and m/z.

Implemented: the square-root model used by the recorder, bin = p1 * sqrt(m/z) + p2.

Planned: fitting calibrant peak positions on averaged spectra, a time-resolved
calibration per file, and a report of the residual error of each calibrant in ppm.
"""

import numpy as np


def bin_to_mass(bins, p1, p2):
    """Return m/z for (fractional) bin numbers under bin = p1 * sqrt(m/z) + p2."""
    return ((np.asarray(bins, dtype=float) - p2) / p1) ** 2


def mass_to_bin(mass, p1, p2):
    """Return the fractional bin number of m/z values under bin = p1 * sqrt(m/z) + p2."""
    return p1 * np.sqrt(np.asarray(mass, dtype=float)) + p2
