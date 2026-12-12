"""Peak shape and resolution as a function of m/z.

A peak is described by its shape on an axis centred on the peak and divided by its
full width at half maximum (FWHM), and by its resolution (m/z divided by FWHM).
Both are measured from isolated, strong peaks (the "shape ions") and both change
with m/z: on the instruments looked at so far the tail towards high mass grows with
mass. `PeakShapeModel` therefore interpolates shape and resolution between the
shape ions. The single shape common to all ions and the fit R = a + b ln(m/z) are
still returned for comparison.

Peak positions drift during a file by a sizeable fraction of the peak width, so the
shape is collected from short blocks of spectra, each centred on the position found
in that block, and never from a whole-file average.

The baseline is subtracted from each block before its profiles are taken, so that
the far tails of the shape are not raised by it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from fairtof.baseline import ions_per_unit, measure_baseline
from fairtof.masscal import Calibration, calibrate_spectrum, peak_position

GAUSSIAN_AREA_PER_HEIGHT = np.sqrt(np.pi / np.log(2.0)) / 2.0  # 1.0645, in units of FWHM

DEFAULT_GRID = np.linspace(-5.0, 5.0, 201)


@dataclass(frozen=True)
class PeakShape:
    """A peak shape on a grid of (bin - position) / FWHM, scaled to unit apex height.

    ``spread`` is the scatter between the contributing profiles (scaled median
    absolute deviation) and ``n_profiles`` how many were used.
    """

    grid: np.ndarray
    values: np.ndarray
    spread: np.ndarray
    n_profiles: int

    @cached_property
    def area_per_height(self):
        """Area under the shape in units of FWHM x height (1.0645 for a Gaussian)."""
        return float(np.sum((self.values[1:] + self.values[:-1]) * np.diff(self.grid)) / 2.0)

    def fwhm(self):
        """Width of the shape at half height in grid units (close to 1 by construction)."""
        above = np.flatnonzero(self.values >= 0.5)
        left, right = above[0], above[-1]
        x_left = np.interp(0.5, self.values[left - 1 : left + 1], self.grid[left - 1 : left + 1])
        x_right = np.interp(0.5, self.values[right : right + 2][::-1], self.grid[right : right + 2][::-1])
        return float(x_right - x_left)

    def __call__(self, x):
        """Return the shape at ``x`` = (bin - position) / FWHM; zero outside the grid."""
        return np.interp(x, self.grid, self.values, left=0.0, right=0.0)


@dataclass(frozen=True)
class ResolutionModel:
    """Resolution R = m/z / FWHM as R = a + b * ln(m/z)."""

    a: float
    b: float

    def __call__(self, mass):
        return self.a + self.b * np.log(np.asarray(mass, dtype=float))


def peak_profile(spectrum, position, fwhm, grid=DEFAULT_GRID):
    """Return one peak resampled onto ``grid`` and scaled to unit apex height.

    ``position`` and ``fwhm`` are in bins, as returned by `masscal.peak_position`.
    """
    bins = position + grid * fwhm
    profile = np.interp(bins, np.arange(len(spectrum)), spectrum, left=np.nan, right=np.nan)
    # Scale by the mean of the points nearest the apex (less noisy than one point),
    # corrected for the curvature of a Gaussian top over that range.
    centre = np.abs(grid) <= 0.1
    top = np.mean(np.exp(-4.0 * np.log(2.0) * grid[centre] ** 2))
    return profile * top / np.mean(profile[centre])


def combine_profiles(profiles, grid=DEFAULT_GRID):
    """Combine peak profiles into one `PeakShape` using the median at each grid point.

    The median keeps the shape free of neighbouring peaks that appear in only some
    of the profiles.
    """
    profiles = np.asarray(profiles, dtype=float)
    profiles = profiles[np.all(np.isfinite(profiles), axis=1)]
    values = np.median(profiles, axis=0)
    spread = 1.4826 * np.median(np.abs(profiles - values), axis=0)
    return PeakShape(np.asarray(grid, dtype=float), values / values[np.argmin(np.abs(grid))], spread, len(profiles))


def fit_resolution(masses, resolutions):
    """Fit R = a + b * ln(m/z) through measured resolutions (nan entries are ignored)."""
    masses, resolutions = np.asarray(masses, dtype=float), np.asarray(resolutions, dtype=float)
    ok = np.isfinite(resolutions)
    if ok.sum() < 2:
        raise ValueError("need at least two peaks with a measured resolution")
    b, a = np.polyfit(np.log(masses[ok]), resolutions[ok], 1)
    return ResolutionModel(a, b)


class PeakShapeModel:
    """Peak shape and resolution at any m/z, interpolated between the shape ions.

    The interpolation is linear in ln(m/z); below the lightest and above the
    heaviest shape ion the values of that ion are used. With a single shape ion the
    shape and resolution are the same at all masses.

    Parameters
    ----------
    masses : m/z of the shape ions.
    shapes : one `PeakShape` per ion, all on the same grid.
    resolutions : m/z / FWHM of each ion.
    own : ions that keep the shape and resolution measured on themselves, as
        {m/z: (PeakShape, resolution)}. Meant for the ions from the ion source: they can be
        wider and have longer tails than the ions formed in the reaction chamber, so their
        shape must not be given to other peaks, nor that of other peaks to them. Only a peak
        at exactly such an m/z gets it, and in the fit its isotope peaks (`fit.PeakFitter`).
    lend_from : for ions of ``own``, {m/z: smallest ratio to the ion from which an isotope peak
        takes the ion's shape}. An ion that is wide because it is very strong has isotope peaks
        that are not: below the ratio they get the shape of ordinary peaks. An ion not named
        here lends its shape to all its isotope peaks.
    """

    def __init__(self, masses, shapes, resolutions, own=None, lend_from=None):
        masses = np.asarray(masses, dtype=float)
        if len(masses) == 0:
            raise ValueError("need at least one shape ion")
        order = np.argsort(masses)
        self.masses = masses[order]
        self.shapes = [shapes[i] for i in order]
        self.resolutions = np.asarray(resolutions, dtype=float)[order]
        self.grid = self.shapes[0].grid
        if any(len(s.grid) != len(self.grid) or not np.allclose(s.grid, self.grid) for s in self.shapes):
            raise ValueError("all shapes must be on the same grid")
        self._log_masses = np.log(self.masses)
        self._values = np.array([s.values for s in self.shapes])
        self._cache = {}
        self.own = dict(own or {})
        self._own_masses = np.array(sorted(self.own), dtype=float)
        self.lend_from = dict(lend_from or {})

    def lend_limit(self, mass):
        """The smallest ratio from which an isotope peak takes the shape kept by the peak at ``mass`` (None: it keeps none)."""
        known = self._own(float(mass))
        if known is None:
            return None
        least = [limit for m, limit in self.lend_from.items() if abs(m - known) <= 1e-7 * known]
        return least[0] if least else 0.0

    def lends(self, mass, ratio):
        """True if an isotope peak of the peak at ``mass``, ``ratio`` times its size, takes the shape kept by that peak."""
        limit = self.lend_limit(mass)
        return limit is not None and ratio >= limit

    def _own(self, mass):
        """The m/z among ``own`` that ``mass`` is, or None."""
        for known in self._own_masses:
            if abs(mass - known) <= 1e-7 * known:
                return known
        return None

    def resolution(self, mass):
        """Return m/z / FWHM at ``mass`` (a number or an array)."""
        mass = np.asarray(mass, dtype=float)
        out = np.interp(np.log(mass), self._log_masses, self.resolutions)
        if mass.ndim == 0:                                                # one value, asked for very often: the same answer without arrays
            known = self._own(float(mass))
            return out if known is None and not len(self._own_masses) else np.asarray(out if known is None else self.own[known][1], dtype=float)
        for known in self._own_masses:
            out = np.where(np.abs(mass - known) <= 1e-7 * known, self.own[known][1], out)
        return out

    def shape(self, mass):
        """Return the `PeakShape` at ``mass`` (a single number)."""
        mass = float(mass)
        found = self._cache.get(mass)                                     # only ions without a shape of their own are kept there
        if found is not None:
            return found
        known = self._own(mass)
        if known is not None:
            return self.own[known][0]
        if mass not in self._cache:
            position = np.interp(np.log(mass), self._log_masses, np.arange(len(self.masses)))
            below = min(int(position), len(self.masses) - 1)
            above = min(below + 1, len(self.masses) - 1)
            weight = position - below
            values = (1.0 - weight) * self._values[below] + weight * self._values[above]
            spread = np.maximum(self.shapes[below].spread, self.shapes[above].spread)
            self._cache[mass] = PeakShape(self.grid, values, spread,
                                          min(self.shapes[below].n_profiles, self.shapes[above].n_profiles))
        return self._cache[mass]

    def area_per_fwhm_height(self, mass):
        """Area of a peak of unit height at ``mass``, in m/z units (shape area times FWHM)."""
        return self.shape(mass).area_per_height * mass / float(self.resolution(mass))

    def leave_one_out(self):
        """Return, for each shape ion, how well the other ions predict it.

        The value is the relative error of the area of a peak of given height when
        shape and width are interpolated from the remaining ions instead of taken
        from the ion itself. It shows how far the interpolation can be trusted
        between the shape ions. A large value means that this ion or the shape ion
        next to it in mass is disturbed, e.g. by a neighbouring peak; leaving out
        the disturbed one makes the values of the others small. nan if there is
        only one shape ion.
        """
        errors = np.full(len(self.masses), np.nan)
        for i, mass in enumerate(self.masses):
            keep = np.arange(len(self.masses)) != i
            if keep.any():
                others = PeakShapeModel(self.masses[keep], [s for s, k in zip(self.shapes, keep) if k],
                                        self.resolutions[keep])
                errors[i] = others.area_per_fwhm_height(mass) / self.area_per_fwhm_height(mass) - 1.0
        return errors


@dataclass(frozen=True)
class PeakShapeResult:
    """Outcome of `measure_peak_shape`.

    model : `PeakShapeModel` built from the ions that were located; this is what the
        peak fit uses.
    shape : the single shape common to all ions and blocks, for comparison.
    shape_per_ion : one `PeakShape` per ion (None if the ion was never located), to
        check that the shape is the same across the mass range.
    resolution_per_ion : median resolution of each ion over the blocks.
    resolution_scatter : block-to-block scatter of that resolution.
    resolution : the fitted `ResolutionModel`, for comparison.
    """

    model: PeakShapeModel
    shape: PeakShape
    shape_per_ion: list
    resolution_per_ion: np.ndarray
    resolution_scatter: np.ndarray
    resolution: ResolutionModel


def measure_peak_shape(raw, masses, shape_masses=None, block=10, model="power", search_ppm=300.0, grid=DEFAULT_GRID,
                       own_masses=(), pooled=False, calibrant_masses=None, lend_from=None, followed=None, width_masses=()):
    """Measure peak shape and resolution from isolated peaks of a raw file.

    ``masses`` are the m/z of strong, isolated, unsaturated peaks, normally the mass
    calibrants; each block of ``block`` spectra is averaged, calibrated with them,
    and the shape and resolution of every one is measured. ``shape_masses`` names
    those of them that make up the `PeakShapeModel` (default: all). Leave out an ion
    whose peak has a close neighbour; `PeakShapeModel.leave_one_out` shows such cases.
    ``own_masses`` names ions of ``masses`` that keep their own shape and resolution
    (see `PeakShapeModel`); they take no part in the shape of the other peaks unless
    no other shape ion was located. With ``pooled`` the other peaks get one shape, the
    median over all profiles of the shape ions, and a resolution that is a line in
    ln(m/z) through the narrow ones among them: for a crowded spectrum, where no peak
    is free of neighbours. A neighbour sits at another place beside every peak and so
    drops out of the median, as it would not from the shape of one ion.
    ``calibrant_masses`` names those of ``masses`` that give the mass axis of each
    block (default: all); the others are looked for on that axis. The shape of an ion
    of ``own_masses`` is taken around the place of its m/z on that axis, not around
    the middle of its peak: the fit puts it there, and such a peak may sit beside it.
    ``lend_from`` says from which size on an isotope peak of such an ion takes its shape
    (see `PeakShapeModel`). ``followed`` are ions through which the mass axis is made to pass
    (`masscal.follow`); they need ``calibrant_masses``. ``width_masses`` names ions of ``masses``
    beyond the lightest and heaviest shape ion whose measured resolution carries the resolution on
    out there, with the shape of the nearest shape ion: the width is as untested there as the
    mass axis (seen: resolution 4900 at m/z 18 and 19 where the others give 7700). Do not
    name an ion that is wide for being very strong.
    """
    masses = np.asarray(masses, dtype=float)
    first_guess = Calibration(*raw.instrument_calibration())
    profiles = [[] for _ in masses]
    resolutions = [[] for _ in masses]
    is_own = np.array([np.any(np.isclose(np.asarray(own_masses, dtype=float), m, rtol=1e-7)) for m in masses], dtype=bool)
    for start in range(0, raw.n_spectra, block):
        stop = min(start + block, raw.n_spectra)
        mean = raw.spectra(start, stop).mean(axis=0, dtype=float)
        if calibrant_masses is None:
            result = calibrate_spectrum(mean, masses, first_guess, model, search_ppm)
            cal, located = result.calibration, zip(result.bins, result.fwhm_bins)
        else:
            cal = calibrate_spectrum(mean, np.asarray(calibrant_masses, dtype=float), first_guess, model, search_ppm,
                                     followed=followed).calibration
            reach = cal.bin(masses * (1.0 + search_ppm * 1e-6)) - cal.bin(masses)
            located = [peak_position(mean, at, within) for at, within in zip(cal.bin(masses), reach)]
        mean = mean - measure_baseline(mean, cal, ions_per_unit=ions_per_unit(raw, stop - start)).spectrum(len(mean))
        for i, (position, fwhm) in enumerate(located):
            if not np.isfinite(position):
                continue
            centre = cal.bin(masses[i]) if is_own[i] else position
            profiles[i].append(peak_profile(mean, centre, fwhm, grid))
            width = cal.mass(position + fwhm / 2.0) - cal.mass(position - fwhm / 2.0)
            resolutions[i].append(masses[i] / width)
    per_ion = [combine_profiles(p, grid) if p else None for p in profiles]
    median = np.array([np.median(r) if r else np.nan for r in resolutions])
    scatter = np.array([1.4826 * np.median(np.abs(np.asarray(r) - np.median(r))) if r else np.nan for r in resolutions])
    everything = [profile for ion in profiles for profile in ion]
    wanted = masses if shape_masses is None else np.asarray(shape_masses, dtype=float)
    if not all(np.any(np.isclose(masses, m, rtol=1e-7)) for m in wanted):
        raise ValueError("every shape ion must also be listed in masses")
    found = [i for i, shape in enumerate(per_ion)
             if shape is not None and np.any(np.isclose(wanted, masses[i], rtol=1e-7))]
    own = {float(masses[i]): (per_ion[i], float(median[i])) for i in np.flatnonzero(is_own) if per_ion[i] is not None}
    general = [i for i in found if not is_own[i]] or found
    found = general
    if pooled and len(found) >= 2:
        from fairtof.masscal import _clean_resolution

        pool = combine_profiles([profile for i in found for profile in profiles[i]], grid)
        ends = np.array([masses[found].min(), masses[found].max()])
        chosen = np.zeros(len(masses), dtype=bool)
        chosen[found] = True
        line = _clean_resolution(np.concatenate([masses, ends]), np.concatenate([median, [np.nan, np.nan]]),
                                 np.concatenate([chosen, [False, False]]))[-2:]
        nodes, shapes, widths = list(ends), [pool, pool], list(line)
    else:
        nodes, shapes, widths = list(masses[found]), [per_ion[i] for i in found], list(median[found])
    low, high = min(nodes), max(nodes)
    for i in np.argsort(masses):
        outside = masses[i] < low or masses[i] > high
        if outside and np.isfinite(median[i]) and np.any(np.isclose(np.asarray(width_masses, dtype=float), masses[i], rtol=1e-7)):
            nearest = int(np.argmin(np.abs(np.array(nodes) - masses[i])))
            nodes.append(float(masses[i])), shapes.append(shapes[nearest]), widths.append(float(median[i]))
    shape_model = PeakShapeModel(nodes, shapes, widths, own, lend_from)
    return PeakShapeResult(shape_model, combine_profiles(everything, grid), per_ion, median, scatter,
                           fit_resolution(masses, median))
