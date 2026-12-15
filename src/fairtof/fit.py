"""Peak areas by fitting all peaks of a peak list at once.

After the baseline is subtracted, a spectrum is modelled as a sum of peaks whose
positions (from the mass calibration), widths and shapes (from the peak shape
model, both depending on m/z) are known. Only the areas are unknown, and the model is linear in them, so they follow
from linear least squares without iteration and without starting values.

Peaks whose fit windows overlap are solved together as one group; groups do not
influence each other. The matrices depend only on the calibration, so they are
built once for a block of spectra and then applied to every spectrum of the block.

Isotope peaks are not fitted as peaks of their own. Each is tied to its main peak
with the natural abundance ratio, so that its signal is removed from whatever else
lies at that mass.

Areas are not forced to be positive: a peak that is absent gives areas scattered
around zero, so that averages over time are not biased upwards.

The uncertainty returned with each area is the one from ion counting alone. It
grows where neighbouring peaks are too close to be told apart at the instrument's
resolution; it does not include errors of the calibration, the peak shape or the
peak list.
"""

from __future__ import annotations

import copy
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace

import numpy as np

from fairtof.baseline import ions_per_unit, measure_baseline
from fairtof.masscal import Calibration, calibrate_spectrum
from fairtof.peakshape import PeakShape, PeakShapeModel, measure_peak_shape


class PeakFitter:
    """Fits the areas of the peaks at ``masses`` for spectra sharing one calibration.

    Parameters
    ----------
    masses : m/z of every peak to fit.
    calibration : `masscal.Calibration` valid for the spectra to be fitted.
    peak_shape : `peakshape.PeakShapeModel`, giving shape and resolution at each m/z.
    n_samples : number of bins of the spectra.
    half_window : each peak is fitted over this many FWHM on either side of its centre.
    isotope_peaks : for each peak a list of (m/z, ratio) of its isotope peaks, as
        returned by `peaklist.PeakList.isotope_peaks`. Each isotope peak is tied to
        its main peak with the given area ratio: it adds no unknown, and its signal
        is taken out of whatever else is fitted at that place. The area returned for
        a peak is that of the main peak alone. Isotope peaks must be heavier than
        their main peak.

    Attributes
    ----------
    separation : distance of each peak to its nearest neighbour in units of FWHM
        (inf for a peak without neighbours). Below about 1 the two areas cannot be
        told apart well and their uncertainties are large.
    inside : False for peaks whose window is not completely on the bin axis; their
        areas are returned as nan.
    inflation : how much larger the uncertainty of each area is than it would be
        if the peak had no neighbours (1 for an isolated peak).
    """

    def __init__(self, masses, calibration, peak_shape, n_samples, half_window=4.0, isotope_peaks=None):
        self.masses = np.asarray(masses, dtype=float)
        self.n_samples = n_samples
        self._calibration, self._peak_shape, self._half_window = calibration, peak_shape, half_window
        position, fwhm, low, high = self._place(self.masses)
        self.inside = (low >= 0) & (high <= n_samples)

        order = np.argsort(position)
        self.separation = np.full(len(self.masses), np.inf)
        gap = np.diff(position[order]) / ((fwhm[order][1:] + fwhm[order][:-1]) / 2.0)
        self.separation[order[1:]] = gap
        self.separation[order[:-1]] = np.minimum(self.separation[order[:-1]], gap)
        if np.any(gap < 0.02):
            twins = self.masses[order[1:]][gap < 0.02]
            raise ValueError(f"peaks at the same m/z cannot be fitted separately: {twins.tolist()}")

        # Group peaks with overlapping windows. Each group gets a matrix with one
        # column per peak holding that peak with unit area, so the fitted
        # coefficients are areas (sums of spectrum values).
        groups, members, group_high = [], [], None
        for k in order[self.inside[order]]:
            if members and low[k] >= group_high:
                groups.append(members)
                members = []
            members.append(k)
            group_high = high[k] if len(members) == 1 else max(group_high, high[k])
        if members:
            groups.append(members)
        group_of = {}
        self._groups = []
        for index, members in enumerate(groups):
            members = np.asarray(members)
            first, last = low[members].min(), high[members].max()
            design = np.zeros((last - first, len(members)))
            for column, k in enumerate(members):
                group_of[k] = (index, column)
            self._groups.append({"members": members, "first": first, "last": last, "design": design, "tied": []})
        fitted = np.flatnonzero(self.inside)                              # all peaks of unit area at once
        values, start = self._unit_peaks(self.masses[fitted], position[fitted], fwhm[fitted], low[fitted], high[fitted])
        for at, k in zip(start.tolist(), fitted.tolist()):
            index, column = group_of[k]
            first = self._groups[index]["first"]
            self._groups[index]["design"][low[k] - first : high[k] - first, column] = values[at : at + high[k] - low[k]]

        # Isotope peaks. The part of one that lies inside its main peak's own group
        # goes into that peak's column. Any other part is kept as a "tied" piece: it
        # is subtracted from the group it falls into (always a group of higher mass,
        # fitted later) and added to the model spectrum.
        self._loose = []  # tied pieces as (main peak, first bin, values per unit area of the main peak)
        firsts = np.array([g["first"] for g in self._groups])
        lasts = np.array([g["last"] for g in self._groups])
        # An ion that keeps its own shape and width gives them to its isotope peaks: they are the same ion.
        # Not so where the ion has them for being very strong and the isotope peak is not (`PeakShapeModel.lends`).
        can_lend = hasattr(self._peak_shape, "lend_limit")
        main, sat_mass, ratio, lent, plain = [], [], [], [], []           # one entry per isotope peak, in the order of the peaks
        for k, satellites in enumerate(isotope_peaks or []):
            if k not in group_of or not satellites:
                continue
            if min(m for m, _ in satellites) <= self.masses[k]:
                raise ValueError(f"isotope peaks must be heavier than their main peak at {self.masses[k]}")
            limit = self._peak_shape.lend_limit(self.masses[k]) if can_lend else None
            for mass, part in satellites:
                main.append(k), sat_mass.append(mass), ratio.append(part)
                lent.append(limit is not None and part >= limit), plain.append(limit is not None and not part >= limit)
        if main:
            main, sat_mass, ratio, lent = np.array(main), np.array(sat_mass, dtype=float), np.array(ratio, dtype=float), np.array(lent, dtype=bool)
            like = np.where(lent, self.masses[main], sat_mass)
            sat_pos, sat_fwhm, sat_low, sat_high = self._place(sat_mass, like)
            sat_low, sat_high = np.maximum(sat_low, 0), np.minimum(sat_high, n_samples)
            kept = np.flatnonzero(sat_high > sat_low)
            values, start = self._unit_peaks(like[kept], sat_pos[kept], sat_fwhm[kept], sat_low[kept], sat_high[kept])
            values *= np.repeat(ratio[kept], (sat_high - sat_low)[kept])
            first_of, last_of = firsts.tolist(), lasts.tolist()
            for at, i in zip(start.tolist(), kept.tolist()):
                k, lo, hi = int(main[i]), int(sat_low[i]), int(sat_high[i])
                piece = values[at : at + hi - lo]
                if plain[i]:
                    piece *= self._height_ratio(self.masses[k], sat_mass[i])
                own, column = group_of[k]
                group = self._groups[own]
                a, b = max(lo, group["first"]), min(hi, group["last"])
                pieces = ((lo, hi),)
                if b > a:
                    group["design"][a - group["first"] : b - group["first"], column] += piece[a - lo : b - lo]
                    pieces = ((lo, a), (b, hi))
                for a, b in pieces:
                    if b <= a:
                        continue
                    self._loose.append((k, a, piece[a - lo : b - lo]))
                    # The groups lie one after the other: those with first < b and last > a.
                    for index in range(max(bisect_right(last_of, a), own + 1), bisect_left(first_of, b)):
                        other = self._groups[index]
                        c, d = max(a, other["first"]), min(b, other["last"])
                        other["tied"].append((k, c - other["first"], piece[c - lo : d - lo]))
        self.inflation = np.full(len(self.masses), np.nan)
        self.absent = np.zeros(len(self.masses), dtype=bool)
        for group in self._groups:
            self._finish(group)

    def _finish(self, group):
        """Give a group what `fit` needs beside its matrix: the solution, and what the isotope peaks of lighter ions do in it."""
        group["solve"] = np.linalg.pinv(group["design"], rcond=1e-8) if len(group["members"]) else np.zeros((0, group["last"] - group["first"]))
        self.inflation[group["members"]] = np.sqrt((group["solve"] ** 2).sum(axis=1) * (group["design"] ** 2).sum(axis=0))
        # How much of each tied piece the group's peaks would otherwise pick up.
        group["leak"] = [(k, group["solve"][:, at : at + len(v)] @ v) for k, at, v in group["tied"]]
        # The same as matrices, one row per tied piece, so that `fit` needs no loop over the pieces.
        group["tied_main"] = np.array([k for k, _, _ in group["tied"]], dtype=int)
        group["tied_leak"] = np.array([leak for _, leak in group["leak"]]).reshape(len(group["tied"]), len(group["members"]))
        pieces = np.zeros((len(group["tied"]), group["last"] - group["first"]))
        for row, (_, at, values) in enumerate(group["tied"]):
            pieces[row, at : at + len(values)] = values
        group["tied_pieces"] = pieces

    def without(self, peaks):
        """Return this fitter without the peaks at the indices ``peaks``: they are held at zero and the others are fitted without them.

        The areas and uncertainties `fit` returns for them are zero, and so are their isotope peaks. The fitter itself
        is left as it is; the groups that lose no peak are shared.
        """
        new = copy.copy(self)
        new.absent, new.inflation = self.absent.copy(), self.inflation.copy()
        new.absent[np.asarray(list(peaks), dtype=int)] = True
        new._groups = []
        for group in self._groups:
            keep = ~new.absent[group["members"]]
            if not keep.all():
                group = dict(group, members=group["members"][keep], design=group["design"][:, keep])
                new._finish(group)
            new._groups.append(group)
        return new

    def groups(self):
        """The indices of the peaks that are fitted together, one array per group, in order of mass."""
        return [group["members"] for group in self._groups]

    def _place(self, masses, like=None):
        """Return position, FWHM (both in bins) and the first and last+1 bin of the fit window of peaks.

        ``like``: the m/z of a peak whose resolution these peaks have (isotope peaks have that of their main peak).
        """
        position = np.asarray(self._calibration.bin(masses), dtype=float)
        half = masses / self._peak_shape.resolution(masses if like is None else like) / 2.0
        fwhm = np.asarray(self._calibration.bin(masses + half) - self._calibration.bin(masses - half))
        low = np.floor(position - self._half_window * fwhm).astype(int)
        high = np.ceil(position + self._half_window * fwhm).astype(int) + 1
        return position, fwhm, low, high

    def _height_ratio(self, main, mass):
        """Return the height of a unit-area peak with the shape kept by the ion at ``main`` over that of an ordinary one at ``mass``.

        Both on a scale of relative mass. An isotope peak that does not take the shape of its very strong ion
        is as high as the isotope ratio times the height of that ion, not as large as the ratio times its area:
        the tails that make the strong peak wide are not found beside its isotope peak.
        """
        kept, plain = self._peak_shape.shape(main), self._peak_shape.shape(mass)
        height = lambda shape, at: float(np.max(shape.values)) * float(self._peak_shape.resolution(at)) / shape.area_per_height
        return height(kept, main) / height(plain, mass)

    def _unit_peak(self, mass, position, fwhm, low, high, like=None):
        """Return a peak of unit area sampled on bins ``low`` to ``high`` (exclusive), with the shape of the peak at ``like``."""
        shape = self._peak_shape.shape(mass if like is None else like)
        return shape((np.arange(low, high) - position) / fwhm) / (fwhm * shape.area_per_height)

    def _unit_peaks(self, like, position, fwhm, low, high):
        """Return peaks of unit area, one after the other in one array, and where each starts in it.

        Peak i has the shape of the peak at ``like[i]`` and is sampled on bins ``low[i]`` to ``high[i]`` (exclusive):
        the same values as `_unit_peak` gives one peak at a time.
        """
        shapes = [self._peak_shape.shape(mass) for mass in np.asarray(like, dtype=float).tolist()]
        length = np.asarray(high) - np.asarray(low)
        start = np.concatenate(([0], np.cumsum(length)))[:-1]
        out = np.empty(int(length.sum()))
        if not shapes:
            return out, start
        grid = getattr(shapes[0], "grid", None)
        same = {id(None): False}                                          # a shape without a grid is asked one peak at a time
        for shape in shapes:                                              # nearly always one grid for all shapes
            other = getattr(shape, "grid", None)
            if id(other) not in same:
                same[id(other)] = hasattr(shape, "values") and (other is grid or (len(other) == len(grid) and np.array_equal(other, grid)))
        together = np.array([same[id(getattr(shape, "grid", None))] for shape in shapes], dtype=bool)
        scale = np.asarray(fwhm, dtype=float) * np.array([shape.area_per_height for shape in shapes])
        if together.all():
            rows = np.repeat(np.arange(len(shapes)), length)
            x = (np.arange(len(out)) - np.repeat(start - low, length) - np.repeat(position, length)) / np.repeat(fwhm, length)
            # Straight lines between the points of each shape, as `numpy.interp` draws them; zero outside the grid.
            last = len(grid) - 1
            j = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, last)
            after = np.minimum(j + 1, last)
            table = np.array([shape.values for shape in shapes])
            here, there, left = table[rows, j], table[rows, after], grid[j]
            with np.errstate(invalid="ignore", divide="ignore"):
                between = (there - here) / (grid[after] - left) * (x - left) + here
            between = np.where((j == last) | (x == left), here, between)
            out[:] = np.where((x >= grid[0]) & (x <= grid[last]), between, 0.0) / np.repeat(scale, length)
            return out, start
        for i, shape in enumerate(shapes):
            out[start[i] : start[i] + length[i]] = shape((np.arange(low[i], high[i]) - position[i]) / fwhm[i]) / scale[i]
        return out, start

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
        areas[:, self.absent], sigma[:, self.absent] = 0.0, 0.0             # held at zero (`without`)
        for group in self._groups:  # in order of mass, so main peaks come before their isotope peaks
            members, first, last = group["members"], group["first"], group["last"]
            design, solve = group["design"], group["solve"]
            group_areas = (spectra[:, first:last] - base[first:last]) @ solve.T
            # Counting variance of each bin from the fitted model plus baseline
            # (not from the noisy data, which would bias weak peaks).
            expected = np.tile(base[first:last], (len(spectra), 1))
            variance = np.zeros_like(group_areas)
            if len(group["tied_main"]):  # isotope peaks of lighter ions that reach into this group
                main_areas = areas[:, group["tied_main"]]
                group_areas -= main_areas @ group["tied_leak"]
                expected += main_areas @ group["tied_pieces"]
                variance += sigma[:, group["tied_main"]] ** 2 @ group["tied_leak"] ** 2
            expected += group_areas @ design.T
            variance += (np.clip(expected, 0.0, None) * units_per_ion) @ (solve**2).T
            areas[:, members] = group_areas
            sigma[:, members] = np.sqrt(variance)
        return areas, sigma

    def own_piece(self, k):
        """Return (first bin, values) of peak ``k`` alone with unit area, without its isotope peaks; None if it is not fitted.

        With `isotope_piece` this takes the fitted spectrum of `model` apart, to show each peak on its own.
        """
        if not self.inside[k]:
            return None
        position, fwhm, low, high = self._place(self.masses[k : k + 1])
        return int(low[0]), self._unit_peak(float(self.masses[k]), float(position[0]), float(fwhm[0]), int(low[0]), int(high[0]))

    def isotope_piece(self, k, mass, ratio):
        """Return (first bin, values) of the isotope peak of peak ``k`` at ``mass``, per unit area of that peak; None if it lies off the bin axis.

        The same peak as the fit uses: with the shape and width of its ion where the ion lends them, and as high as
        the ratio says where it does not (see `__init__`).
        """
        if not self.inside[k]:
            return None
        limit = self._peak_shape.lend_limit(self.masses[k]) if hasattr(self._peak_shape, "lend_limit") else None
        like = float(self.masses[k]) if limit is not None and ratio >= limit else float(mass)
        position, fwhm, low, high = self._place(np.array([mass], dtype=float), np.array([like]))
        low, high = max(int(low[0]), 0), min(int(high[0]), self.n_samples)
        if high <= low:
            return None
        piece = ratio * self._unit_peak(float(mass), float(position[0]), float(fwhm[0]), low, high, like=like)
        if limit is not None and not ratio >= limit:
            piece = piece * self._height_ratio(self.masses[k], mass)
        return low, piece

    def model(self, areas):
        """Return the fitted spectrum (without baseline) for one row of ``areas``, isotope peaks included."""
        areas = np.nan_to_num(np.asarray(areas, dtype=float))
        out = np.zeros(self.n_samples)
        for group in self._groups:
            out[group["first"] : group["last"]] += group["design"] @ areas[group["members"]]
        for k, at, values in self._loose:
            out[at : at + len(values)] += areas[k] * values
        return out


@dataclass(frozen=True)
class FileFit:
    """Result of `fit_file`.

    time : start of each spectrum.
    masses : m/z of the fitted peaks.
    cps : ions per second, array (n_spectra, n_peaks).
    sigma : counting uncertainty of ``cps``.
    separation : distance of each peak to its nearest neighbour in FWHM (median over the file).
    inflation : factor by which neighbours enlarge the uncertainty of each peak (median over the file).
    peak_shape : the `peakshape.PeakShapeResult` used.
    calibration_residual_ppm : residuals of the calibrant ions, array (n_blocks, n_calibrants).
    mean_spectrum, mean_baseline, mean_model : file averages per bin of the data, the
        baseline and the fitted peaks (isotope peaks included). The bin axis drifts
        during a file; each block is shifted onto the bin axis of the first block
        before averaging, so the averages are as sharp as single spectra.
    calibration : the `masscal.Calibration` of the first block, to read those averages against m/z.
    calibrant_masses : m/z of the calibration ions (columns of ``calibration_residual_ppm``).
    block_start : index of the first spectrum of each block.
    baseline_masses, baseline_nodes : baseline per bin at fixed m/z, array (n_blocks, n_nodes).
    tied_to, tied_ratio : for a listed isotope peak that was tied, the index of its main peak
        and the ratio to it (-1 and nan for peaks fitted freely). Its cps are the main
        peak's times the ratio; separation and inflation are those of the main peak.
    counts_to_cps, units_per_ion : copied from the raw file.
    calibration_parameters : p1, p2, p3 of the mass axis of each block, array (n_blocks, 3);
        bin = p1 * (m/z)**p3 + p2.
    calibrant_bins : where each calibration ion was located in each block, array
        (n_blocks, n_calibrants); nan where it was not found.
    calibration_model : "sqrt" or "power".
    followed : (m/z, expected distance from the axis in ppm) of the ions outside the range of the
        calibration ions through which the mass axis passes (`masscal.follow`), or None.
    calibration_nodes, calibration_shifts : that local shift of the mass axis of each block
        (`masscal.Calibration`), arrays (n_blocks, n_nodes), or None.
    set_to_zero : per peak, the share of the spectra in which it was held at zero because the fit gave it a
        negative signal (`drop_negative`); None if negative signals were left as fitted.
    """

    time: np.ndarray
    masses: np.ndarray
    cps: np.ndarray
    sigma: np.ndarray
    separation: np.ndarray
    inflation: np.ndarray
    peak_shape: object
    calibration_residual_ppm: np.ndarray
    mean_spectrum: np.ndarray
    mean_baseline: np.ndarray
    mean_model: np.ndarray
    calibration: Calibration
    counts_to_cps: float
    units_per_ion: float
    calibrant_masses: np.ndarray
    block_start: np.ndarray
    baseline_masses: np.ndarray
    baseline_nodes: np.ndarray
    tied_to: np.ndarray
    tied_ratio: np.ndarray
    calibration_parameters: np.ndarray = None
    calibrant_bins: np.ndarray = None
    calibration_model: str = ""
    followed: np.ndarray = None
    calibration_nodes: np.ndarray = None
    calibration_shifts: np.ndarray = None
    set_to_zero: np.ndarray = None


def refine_shared_shape(raw, masses, calibrant_masses, peak_shape, isotope_peaks=None, block=10, model="power", search_ppm=300.0,
                        half_window=4.0, reject_ppm=None, n_blocks=12, rounds=5, min_separation=2.0, min_ions=1000.0,
                        min_profiles=20, settled=0.002, followed=None):
    """Correct the one shape that all ordinary peaks share by what the fit leaves over around separate peaks.

    The shared shape is first a median over the profiles of many peaks
    (`peakshape.measure_peak_shape` with ``pooled``). In a crowded spectrum most of
    these have something beside them, which leaves the wings of that shape too high;
    every peak then comes out too large and a weak neighbour too small. Here
    ``n_blocks`` blocks spread over the file are fitted with all peaks at ``masses``.
    Around every peak that is at least ``min_separation`` peak widths from the next
    listed one, holds ``min_ions`` ions in the block and does not keep a shape of its
    own, the left-over is taken in units of the peak's height; its median over all
    such peaks is added to the shape. Neighbours in the peak list are part of the fit
    and so do not enter; what is not in the list is on one side of some peaks only and
    drops out of the median. Repeated up to ``rounds`` times, until the correction is
    below ``settled`` of the peak height everywhere. Returns ``peak_shape`` unchanged
    if fewer than ``min_profiles`` profiles are found.

    The shape is known further out than a peak is fitted (``half_window`` peak widths).
    Out there the fit puts nothing of the peak, so the left-over is all of its signal
    and no correction to what the shape holds: the shape takes that signal as it is,
    the median over the same peaks. (Added like a correction it would grow with every
    round, and with it the area of every peak.)
    """
    shape_model = peak_shape.model
    grid, masses = shape_model.grid, np.asarray(masses, dtype=float)
    first_guess = Calibration(*raw.instrument_calibration())
    starts = np.unique(np.linspace(0, max(raw.n_spectra - block, 0), n_blocks).astype(int))
    prepared = []
    for start in starts:
        spectra = raw.spectra(start, min(start + block, raw.n_spectra)).astype(float)
        mean = spectra.mean(axis=0)
        calibration = calibrate_spectrum(mean, calibrant_masses, first_guess, model, search_ppm, reject_ppm, followed).calibration
        prepared.append((mean, calibration, measure_baseline(mean, calibration, ions_per_unit=ions_per_unit(raw, len(spectra))).spectrum(raw.n_samples),
                         len(spectra)))
    bins = np.arange(raw.n_samples, dtype=float)
    ordinary = np.array([shape_model._own(float(mass)) is None for mass in masses], dtype=bool)
    centre = int(np.argmin(np.abs(grid)))
    beyond = np.abs(grid) > half_window          # where no peak is fitted
    for _ in range(rounds):
        shared, profiles, wholes = shape_model.shapes[0], [], []
        for mean, calibration, baseline, count in prepared:
            fitter = PeakFitter(masses, calibration, shape_model, raw.n_samples, half_window, isotope_peaks)
            areas = fitter.fit(mean, baseline, raw.units_per_ion)[0][0]
            left_over = mean - baseline - fitter.model(areas)
            position, fwhm, _, _ = fitter._place(masses)
            with np.errstate(invalid="ignore"):
                chosen = ordinary & fitter.inside & (fitter.separation >= min_separation) & (areas * count / raw.units_per_ion >= min_ions)
            for k in np.flatnonzero(chosen):
                height = areas[k] / (fwhm[k] * shared.area_per_height)
                at = position[k] + grid * fwhm[k]
                profiles.append(np.interp(at, bins, left_over) / height)
                first, own = fitter.own_piece(k)  # the peak as fitted, with a bin of nothing on either side
                wholes.append(profiles[-1] + np.interp(at, first - 1 + np.arange(len(own) + 2), np.concatenate(([0.0], areas[k] * own, [0.0])),
                                                       left=0.0, right=0.0) / height)
        if len(profiles) < min_profiles:
            break
        correction = np.median(profiles, axis=0)
        values = np.where(beyond, np.median(wholes, axis=0), shared.values + correction).clip(0.0)
        correction = np.where(beyond, 0.0, correction)
        new = PeakShape(grid, values / values[centre], shared.spread, len(profiles))
        shape_model = PeakShapeModel(shape_model.masses, [new] * len(shape_model.masses), shape_model.resolutions, shape_model.own,
                                     shape_model.lend_from)
        if np.max(np.abs(correction)) < settled:
            break
    return replace(peak_shape, model=shape_model)


def drop_negative(fitter, mean, baseline, units_per_ion, sigmas):
    """Return the fitter without the peaks that the mean spectrum of a block shows to be negative (`PeakFitter.without`).

    A peak cannot hold fewer than no ions. One that is fitted below zero by more than ``sigmas`` times its
    uncertainty is not there, and what it takes away its neighbours get too much. Of each group of peaks fitted
    together the most clearly negative one is taken out and the block is fitted again, until none is left: taking
    one out changes the others, so they are not all taken out at once. A peak that is negative within its
    uncertainty stays as it is: it scatters around zero, and holding it at zero would make its average too large.
    ``units_per_ion`` is that of the mean spectrum (of one spectrum, divided by the number of spectra).
    """
    while True:
        areas, sigma = fitter.fit(mean, baseline, units_per_ion)
        with np.errstate(invalid="ignore", divide="ignore"):
            score = areas[0] / sigma[0]
        score = np.where(np.isfinite(score), score, 0.0)
        worst = [int(members[np.argmin(score[members])]) for members in fitter.groups() if len(members)]
        worst = [k for k in worst if score[k] < -sigmas]
        if not worst:
            return fitter
        fitter = fitter.without(worst)


def fit_file(raw, masses, calibrant_masses, shape_masses=None, isotope_peaks=None, block=10, model="power",
             search_ppm=300.0, half_window=4.0, peak_shape=None, tied=None, reject_ppm=None, own_shape_masses=(), pooled_shape=False,
             own_shape_lend=None, followed=None, width_masses=(), negative_sigmas=None):
    """Turn a raw file into ions per second for every peak at ``masses``.

    The file is processed in blocks of ``block`` spectra. For each block the mean
    spectrum gives the mass calibration (from ``calibrant_masses``) and the
    baseline; every spectrum of the block is then fitted on its own. The peak shape
    and resolution are measured first, over the whole file, from those calibrants
    or other ions that are listed in ``shape_masses`` (default: all calibrants), unless a
    `peakshape.PeakShapeResult` is passed as ``peak_shape``. ``isotope_peaks`` lists
    the isotope peaks of each peak (see `PeakFitter`); pass
    ``peak_list.isotope_peaks()`` to have them accounted for. ``tied`` (from
    ``peak_list.tied_isotopes()``) names listed peaks that are isotope peaks of
    another listed peak: they are not fitted on their own but follow their main
    peak; ``isotope_peaks`` must then come from ``peak_list.isotope_peaks(tied=tied)``.
    ``reject_ppm`` leaves a calibrant out of a block in which it lies that far off
    the others (see `masscal.calibrate_spectrum`). ``own_shape_masses`` are ions that
    keep the shape and resolution measured on themselves (see `peakshape.PeakShapeModel`);
    ``pooled_shape`` gives the other peaks one shape (see `peakshape.measure_peak_shape`).
    ``own_shape_lend`` says, for ions of ``own_shape_masses``, from which ratio to the ion on an
    isotope peak takes the ion's shape (`peakshape.PeakShapeModel`); an ion not named lends it to all.
    ``followed`` holds (m/z, expected distance from the axis in ppm) of ions outside the mass range of
    the calibration ions through which the mass axis is made to pass (`masscal.follow`). The resolution
    measured on the ions of ``width_masses`` carries the resolution on out there (`peakshape.measure_peak_shape`).
    With ``negative_sigmas`` a peak that is fitted negative by more than that many times its uncertainty is held
    at zero and the others are fitted without it (`drop_negative`): in the whole file if the average of the file
    shows it, in single blocks if their mean spectrum does. For that the file is read twice. The uncertainty of
    such a peak stays that of the fit with it. None leaves negative signals as fitted.
    """
    all_masses = np.asarray(masses, dtype=float)
    tied = list(tied) if tied is not None else [None] * len(all_masses)
    free = np.array([entry is None for entry in tied], dtype=bool)
    if any(entry is not None and not free[entry[0]] for entry in tied):
        raise ValueError("a tied peak must be tied to a peak that is fitted freely")
    masses = all_masses[free]
    if isotope_peaks is not None:
        isotope_peaks = [satellites for satellites, is_free in zip(isotope_peaks, free) if is_free]
    calibrant_masses = np.asarray(calibrant_masses, dtype=float)
    if peak_shape is None:
        located = calibrant_masses if shape_masses is None else np.union1d(calibrant_masses, shape_masses)
        located = np.union1d(located, np.asarray(own_shape_masses, dtype=float))
        follow_masses = np.zeros(0) if followed is None or not len(followed) else np.atleast_2d(np.asarray(followed, dtype=float))[:, 0]
        if len(follow_masses):  # located like the others, but neither calibration ions nor shape ions
            located = np.union1d(np.union1d(located, follow_masses), np.asarray(width_masses, dtype=float))
            shape_masses = calibrant_masses if shape_masses is None else shape_masses
        if shape_masses is not None and len(own_shape_masses):
            shape_masses = np.union1d(shape_masses, np.asarray(own_shape_masses, dtype=float))
        peak_shape = measure_peak_shape(raw, located, shape_masses, block, model, search_ppm, own_masses=own_shape_masses,
                                        pooled=pooled_shape, calibrant_masses=calibrant_masses if len(own_shape_masses) or len(follow_masses) else None,
                                        lend_from=own_shape_lend, followed=followed, width_masses=width_masses)
        if pooled_shape:
            peak_shape = refine_shared_shape(raw, masses, calibrant_masses, peak_shape, isotope_peaks, block, model, search_ppm,
                                             half_window, reject_ppm, followed=followed)
    first_guess = Calibration(*raw.instrument_calibration())
    cps = np.full((raw.n_spectra, len(masses)), np.nan)
    sigma = np.full_like(cps, np.nan)
    separation, inflation, residual, starts, nodes, parameters, located_bins = [], [], [], [], [], [], []
    followed = np.atleast_2d(np.asarray(followed, dtype=float)) if followed is not None and len(followed) else None
    axis_nodes, axis_shifts = [], []
    total, total_baseline, total_model = (np.zeros(raw.n_samples) for _ in range(3))
    bins = np.arange(raw.n_samples, dtype=float)
    reference = reference_masses = node_masses = None
    zeroed = np.zeros(len(masses))

    def measured(start, stop, mean):
        """Mass axis and baseline of a block from its mean spectrum."""
        calibrated = calibrate_spectrum(mean, calibrant_masses, first_guess, model, search_ppm, reject_ppm, followed)
        return calibrated, measure_baseline(mean, calibrated.calibration, ions_per_unit=ions_per_unit(raw, stop - start))

    known, never = {}, None
    if negative_sigmas is not None:
        # First the average of the whole file, where a peak that is not there shows best: the peaks it shows to be
        # negative are held at zero in every block. The mass axis and baseline of each block are kept for the fit.
        whole, whole_baseline, first, first_masses = np.zeros(raw.n_samples), np.zeros(raw.n_samples), None, None
        for start in range(0, raw.n_spectra, block):
            stop = min(start + block, raw.n_spectra)
            mean = raw.spectra(start, stop).astype(float).mean(axis=0)
            known[start] = calibrated, nodes_here = measured(start, stop, mean)
            if first is None:
                first = calibrated.calibration
                first_masses = first.mass(bins)
            position = np.asarray(calibrated.calibration.bin(first_masses), dtype=float)
            position = np.where(np.isfinite(position), position, bins)
            whole += (stop - start) * np.interp(position, bins, mean)
            whole_baseline += (stop - start) * np.interp(position, bins, nodes_here.spectrum(raw.n_samples))
        over_all = PeakFitter(masses, first, peak_shape.model, raw.n_samples, half_window, isotope_peaks)
        never = drop_negative(over_all, whole / raw.n_spectra, whole_baseline / raw.n_spectra, raw.units_per_ion / raw.n_spectra,
                              negative_sigmas).absent
    for start in range(0, raw.n_spectra, block):
        stop = min(start + block, raw.n_spectra)
        spectra = raw.spectra(start, stop).astype(float)
        mean = spectra.mean(axis=0)
        calibrated, nodes_here = known.pop(start) if start in known else measured(start, stop, mean)
        axis_nodes.append(calibrated.calibration.nodes)
        axis_shifts.append(calibrated.calibration.shifts)
        baseline = nodes_here.spectrum(raw.n_samples)
        fitter = PeakFitter(masses, calibrated.calibration, peak_shape.model, raw.n_samples, half_window, isotope_peaks)
        areas, area_sigma = fitter.fit(spectra, baseline, raw.units_per_ion)
        if negative_sigmas is not None:
            # Then each block: a peak can also be clearly negative for a part of the file only.
            reduced = fitter.without(np.flatnonzero(never & fitter.inside)) if never.any() else fitter
            reduced = drop_negative(reduced, mean, baseline, raw.units_per_ion / len(spectra), negative_sigmas)
            if reduced.absent.any():
                with_it = area_sigma[:, reduced.absent]                   # what could have been told of it
                fitter = reduced
                areas, area_sigma = fitter.fit(spectra, baseline, raw.units_per_ion)
                area_sigma[:, fitter.absent] = with_it
            zeroed += len(spectra) * fitter.absent
        cps[start:stop] = areas * raw.counts_to_cps
        sigma[start:stop] = area_sigma * raw.counts_to_cps
        separation.append(fitter.separation)
        inflation.append(fitter.inflation)
        residual.append(calibrated.residual_ppm)
        parameters.append([calibrated.calibration.p1, calibrated.calibration.p2, calibrated.calibration.p3])
        located_bins.append(calibrated.bins)
        starts.append(start)
        if reference is None:
            reference, node_masses = calibrated.calibration, nodes_here.masses
            reference_masses = reference.mass(bins)
        nodes.append(np.interp(node_masses, nodes_here.masses, nodes_here.values))
        # Where on this block's bin axis the m/z of each reference bin lies.
        position = np.asarray(calibrated.calibration.bin(reference_masses), dtype=float)
        position = np.where(np.isfinite(position), position, bins)
        weight = len(spectra)
        for target, values in ((total, mean), (total_baseline, baseline), (total_model, fitter.model(areas.mean(axis=0)))):
            target += weight * np.interp(position, bins, values)
    n = raw.n_spectra
    separation, inflation = np.median(separation, axis=0), np.median(inflation, axis=0)
    zeroed = zeroed / n
    tied_to, tied_ratio = np.full(len(all_masses), -1), np.full(len(all_masses), np.nan)
    if not free.all():  # put the tied peaks back in their places
        def spread(values):
            full = np.full(values.shape[:-1] + (len(all_masses),), np.nan)
            full[..., free] = values
            return full

        cps, sigma, separation, inflation, zeroed = spread(cps), spread(sigma), spread(separation), spread(inflation), spread(zeroed)
        for index, entry in enumerate(tied):
            if entry is not None:
                main, ratio = entry
                tied_to[index], tied_ratio[index] = main, ratio
                cps[:, index], sigma[:, index] = ratio * cps[:, main], ratio * sigma[:, main]
                separation[index], inflation[index], zeroed[index] = separation[main], inflation[main], zeroed[main]
    return FileFit(raw.time, all_masses, cps, sigma, separation, inflation,
                   peak_shape, np.array(residual), total / n, total_baseline / n, total_model / n,
                   reference, raw.counts_to_cps, raw.units_per_ion, calibrant_masses, np.array(starts),
                   np.asarray(node_masses), np.array(nodes), tied_to, tied_ratio,
                   np.array(parameters), np.array(located_bins), model, followed,
                   np.array(axis_nodes) if followed is not None else None, np.array(axis_shifts) if followed is not None else None,
                   zeroed if negative_sigmas is not None else None)
