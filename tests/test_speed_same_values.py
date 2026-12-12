"""What was made faster gives the same values as the plain way: all peaks of a fit at once, the resolution of one mass, the position fit."""
import numpy as np
import pytest

from fairtof.fit import PeakFitter
from fairtof.identity import fitted_position
from fairtof.masscal import Calibration
from fairtof.peakshape import DEFAULT_GRID, PeakShape, PeakShapeModel

N = 320_000
CAL = Calibration(16854.0, 2935.0)
GAUSSIAN = PeakShape(DEFAULT_GRID, np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2), np.zeros_like(DEFAULT_GRID), 1)
TAILED = PeakShape(DEFAULT_GRID, np.maximum(GAUSSIAN.values, 0.02 * np.exp(-np.abs(DEFAULT_GRID))), np.zeros_like(DEFAULT_GRID), 1)
SOURCE = 54.05495
MASSES = np.array([SOURCE, 59.0491, 59.0855, 73.0648, 104.10699, 137.1325, 205.195, 0.3])   # the last one lies off the bin axis
ISOTOPES = [[(SOURCE + 1.9958, 0.004), (SOURCE + 1.0034, 0.02)], [(60.0525, 0.033)], [(60.0889, 0.044), (61.09, 0.001)], [(74.0682, 0.044)],
            [(105.1104, 0.066), (106.11, 0.004)], [(138.136, 0.11)], [(206.198, 0.16), (207.2, 0.012)], []]


def model(own_grid=DEFAULT_GRID, lend_from=None):
    wide = PeakShape(own_grid, np.exp(-2.0 * np.log(2.0) * own_grid**2), np.zeros_like(own_grid), 1)
    return PeakShapeModel([60.0, 200.0], [GAUSSIAN, TAILED], [2000.0, 2600.0], own={SOURCE: (wide, 1100.0)}, lend_from=lend_from)


def one_at_a_time(fitter, like, position, fwhm, low, high):
    return np.concatenate([fitter._unit_peak(m, p, w, a, b) for m, p, w, a, b in zip(like, position, fwhm, low, high)])


@pytest.mark.parametrize("shapes", [model(), model(np.linspace(-6.0, 6.0, 241))], ids=["one grid", "a shape on another grid"])
def test_all_peaks_at_once_are_the_peaks_one_at_a_time(shapes):
    fitter = PeakFitter(MASSES, CAL, shapes, N)
    like = np.concatenate((MASSES[:-1], np.linspace(55.0, 250.0, 40)))    # shapes between the two shape ions, and the ion with its own
    position, fwhm, low, high = fitter._place(like)
    values, start = fitter._unit_peaks(like, position, fwhm, low, high)
    assert np.array_equal(values, one_at_a_time(fitter, like, position, fwhm, low, high))
    assert list(start) == list(np.cumsum(high - low) - (high - low)) and np.all(values >= 0) and values.max() > 0
    for at, a, b in zip(start, low, high):                                # unit area, as far as the window holds the peak
        assert values[at : at + b - a].sum() == pytest.approx(1.0, abs=0.02)
    empty, where = fitter._unit_peaks(like[:0], position[:0], fwhm[:0], low[:0], high[:0])
    assert len(empty) == 0 and len(where) == 0


def test_shapes_that_are_no_tables_are_asked_one_peak_at_a_time():
    class Bell:
        area_per_height = 1.0645

        def __call__(self, x):
            return np.exp(-4.0 * np.log(2.0) * np.asarray(x)**2)

    class Bells:
        def resolution(self, mass):
            return 2200.0 + 0.0 * np.asarray(mass, dtype=float)

        def shape(self, mass):
            return Bell()

    fitter = PeakFitter(MASSES, CAL, Bells(), N, isotope_peaks=ISOTOPES)
    like = MASSES[:-1]
    position, fwhm, low, high = fitter._place(like)
    values, _ = fitter._unit_peaks(like, position, fwhm, low, high)
    assert np.array_equal(values, one_at_a_time(fitter, like, position, fwhm, low, high))
    data = fitter.model(np.array([5e5, 300.0, 200.0, 100.0, 4000.0, 50.0, 20.0, 0.0]))
    assert fitter.fit(data)[0][0, :-1] == pytest.approx([5e5, 300.0, 200.0, 100.0, 4000.0, 50.0, 20.0], rel=1e-6)


def test_the_resolution_of_one_mass_is_that_of_the_same_mass_among_many():
    for shapes in (model(), PeakShapeModel([60.0, 200.0], [GAUSSIAN, TAILED], [2000.0, 2600.0])):
        many = shapes.resolution(MASSES)
        for mass, expected in zip(MASSES, many):
            assert float(shapes.resolution(mass)) == expected and float(shapes.resolution(float(mass))) == expected
    assert float(model().resolution(SOURCE)) == 1100.0 and float(model().resolution(SOURCE * (1 + 1e-6))) != 1100.0


def plain_position(fit, masses, mean, k, free, reach=3.0, span=1.0, steps=41, placed=None):
    """The position fit one profile at a time, as it was first written: the reference for `fitted_position`."""
    placed = masses if placed is None else placed
    shapes, cal = fit.peak_shape.model, fit.calibration
    mass = float(masses[k])
    width = mass / float(shapes.resolution(mass))
    first, last = int(cal.bin(mass - (reach + 1.0) * width)), int(cal.bin(mass + (reach + 1.0) * width)) + 1
    bins = np.arange(first, last)

    def profile(at):
        own = at / float(shapes.resolution(at))
        position, fwhm = float(cal.bin(at)), float(cal.bin(at + own / 2.0) - cal.bin(at - own / 2.0))
        shape = shapes.shape(round(at))
        return shape((bins - position) / fwhm) / (fwhm * shape.area_per_height)

    group = [j for j in np.flatnonzero(free) if abs(masses[j] - mass) < reach * width and j != k]
    residual = (fit.mean_spectrum - fit.mean_baseline - fit.mean_model)[first:last]
    target = residual + sum(mean[j] / fit.counts_to_cps * profile(float(masses[j])) for j in group + [k])
    variance = np.clip(fit.mean_model + fit.mean_baseline, 0.0, None)[first:last] * fit.units_per_ion / len(fit.time)
    weight = 1.0 / np.sqrt(np.maximum(variance, np.max(variance) * 1e-6 + 1e-30))
    others = [profile(float(placed[j])) for j in group]
    offsets = np.linspace(-span, span, steps)
    sums = []
    for offset in offsets:
        design = np.column_stack([profile(mass + offset * width)] + others) * weight[:, None]
        sizes, *_ = np.linalg.lstsq(design, target * weight, rcond=None)
        left = design @ sizes - target * weight
        sums.append(float(left @ left))
    best = int(np.argmin(sums))
    step = offsets[1] - offsets[0]
    curvature = (sums[best - 1] - 2.0 * sums[best] + sums[best + 1]) / (2.0 * step**2)
    centre = offsets[best] - (sums[best + 1] - sums[best - 1]) / (4.0 * curvature * step)
    least = sums[best] - curvature * (centre - offsets[best])**2
    sigma = np.sqrt(max(least / max(len(bins) - len(group) - 2, 1), 1.0) / curvature)
    to_ppm = width / mass * 1e6
    return float(centre * to_ppm), float(sigma * to_ppm)


@pytest.mark.parametrize("centre", [100.2, 100.497], ids=["one shape", "the shape changes within the span"])
def test_the_position_fit_is_the_one_made_one_profile_at_a_time(centre):
    shapes = PeakShapeModel([60.0, 200.0], [GAUSSIAN, TAILED], [2000.0, 2600.0], own={SOURCE: (TAILED, 1100.0)})
    width = centre / float(shapes.resolution(centre))
    masses = np.array([centre, centre - 1.6 * width, centre + 2.2 * width, centre + 9.0 * width, SOURCE])
    sizes = np.array([3000.0, 1500.0, 800.0, 500.0, 1e5])
    truth = masses * (1.0 + np.array([40e-6, 0.0, -30e-6, 0.0, 0.0]))     # two of them lie beside their listed m/z
    listed, real = PeakFitter(masses, CAL, shapes, N), PeakFitter(truth, CAL, shapes, N)

    class Fit:
        peak_shape = type("Measured", (), {"model": shapes})
        calibration = CAL
        counts_to_cps, units_per_ion = 2.0, 0.5
        time = np.zeros(20)
        mean_baseline = np.full(N, 0.02)
        mean_spectrum = real.model(sizes) + 0.02
        mean_model = listed.model(sizes)

    mean, free = sizes * 2.0, np.array([True, True, True, True, True])
    for placed in (None, truth):
        assert fitted_position(Fit, masses, mean, 0, free, placed=placed) == plain_position(Fit, masses, mean, 0, free, placed=placed)
    assert fitted_position(Fit, masses, mean, 0, free, placed=truth)[0] == pytest.approx(40.0, abs=4.0)
    alone = np.array([True, False, False, False, False])                  # no neighbour is fitted beside it
    assert fitted_position(Fit, masses, mean, 0, alone) == plain_position(Fit, masses, mean, 0, alone)
    assert fitted_position(Fit, masses, mean, 4, free) == plain_position(Fit, masses, mean, 4, free)   # the ion with its own shape
