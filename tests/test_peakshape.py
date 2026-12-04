import numpy as np
import pytest

from fairtof.masscal import Calibration, peak_position
from fairtof.peakshape import (DEFAULT_GRID, GAUSSIAN_AREA_PER_HEIGHT, PeakShape, PeakShapeModel, combine_profiles,
                               fit_resolution, measure_peak_shape, peak_profile)
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
MASSES = np.array([21.022086, 39.032651, 59.049141, 180.937310, 182.934360])
GAUSSIAN = np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2)


def true_resolution(mass):
    return 2000.0 + 100.0 * np.log(mass)


class FakeRaw:
    """Stands in for a raw file: noisy synthetic spectra whose peaks drift by 60 ppm."""

    def __init__(self, n_spectra=40):
        self.n_spectra = n_spectra

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        out = []
        for i in range(start, stop):
            p1 = CAL.p1 * (1.0 + 30e-6 * i / self.n_spectra)  # 30 ppm in bin = 60 ppm in m/z
            out.append(synthetic_spectrum(N, p1, CAL.p2, [(m, 3e4) for m in MASSES], true_resolution,
                                          rng=np.random.default_rng(i)))
        return np.array(out)


def test_profile_of_a_gaussian_peak():
    spectrum = synthetic_spectrum(N, CAL.p1, CAL.p2, [(59.049141, 1e6)], 2400)
    profile = peak_profile(spectrum, *peak_position(spectrum, CAL.bin(59.049141), 15))
    assert np.abs(profile - GAUSSIAN).max() < 0.01


def test_combined_shape_ignores_a_neighbour_in_one_profile():
    contaminated = GAUSSIAN + 0.5 * np.exp(-4.0 * np.log(2.0) * (DEFAULT_GRID - 2.5) ** 2)
    shape = combine_profiles([GAUSSIAN, GAUSSIAN, contaminated])
    assert shape.n_profiles == 3
    assert np.abs(shape.values - GAUSSIAN).max() < 1e-12
    assert shape.area_per_height == pytest.approx(GAUSSIAN_AREA_PER_HEIGHT, rel=1e-3)
    assert shape.fwhm() == pytest.approx(1.0, abs=0.01)
    assert shape(0.0) == pytest.approx(1.0) and shape(9.0) == 0.0


def test_resolution_fit():
    model = fit_resolution(MASSES, np.append(true_resolution(MASSES[:-1]), np.nan))
    assert model(100.0) == pytest.approx(true_resolution(100.0), rel=1e-9)


def test_measure_from_drifting_noisy_file():
    result = measure_peak_shape(FakeRaw(), MASSES, block=10)
    assert result.shape.n_profiles == 4 * len(MASSES)
    assert np.abs(result.shape.values - GAUSSIAN).max() < 0.02
    assert result.shape.area_per_height == pytest.approx(GAUSSIAN_AREA_PER_HEIGHT, rel=0.02)
    assert np.allclose(result.resolution_per_ion, true_resolution(MASSES), rtol=0.02)
    assert result.resolution(100.0) == pytest.approx(true_resolution(100.0), rel=0.02)


def tailed(tail):
    """A Gaussian with an extra bump on the high-mass side."""
    values = GAUSSIAN + tail * np.exp(-4.0 * np.log(2.0) * (DEFAULT_GRID - 1.0) ** 2)
    return PeakShape(DEFAULT_GRID, values / values[100], np.zeros_like(values), 1)


def test_shape_model_interpolates_in_log_mass_and_holds_the_ends():
    model = PeakShapeModel([180.0, 20.0], [tailed(0.2), tailed(0.0)], [2400.0, 2000.0])  # any order
    middle = np.sqrt(20.0 * 180.0)
    assert model.resolution([10.0, 20.0, middle, 180.0, 400.0]) == pytest.approx([2000, 2000, 2200, 2400, 2400])
    assert np.allclose(model.shape(20.0).values, tailed(0.0).values)
    assert np.allclose(model.shape(500.0).values, tailed(0.2).values)
    assert np.allclose(model.shape(middle).values, (tailed(0.0).values + tailed(0.2).values) / 2.0)
    assert model.shape(middle)(0.0) == pytest.approx(1.0)


def test_single_shape_ion_gives_the_same_shape_everywhere():
    model = PeakShapeModel([100.0], [tailed(0.1)], [2200.0])
    assert np.allclose(model.shape(30.0).values, model.shape(300.0).values)
    assert model.resolution(30.0) == pytest.approx(2200.0)
    assert np.isnan(model.leave_one_out()[0])


def test_leave_one_out_points_at_a_disturbed_ion_and_its_neighbour():
    masses = [21.0, 39.0, 59.0, 61.0, 181.0]
    shapes = [tailed(0.05), tailed(0.06), tailed(0.30), tailed(0.07), tailed(0.10)]  # the ion at 59 is disturbed
    errors = PeakShapeModel(masses, shapes, [2200.0] * 5).leave_one_out()
    assert set(np.argsort(np.abs(errors))[-2:]) == {2, 3} and abs(errors[2]) > 0.1
    clean = PeakShapeModel([21.0, 39.0, 61.0, 181.0], [shapes[i] for i in (0, 1, 3, 4)], [2200.0] * 4).leave_one_out()
    assert np.all(np.abs(clean) < 0.03)


def test_measure_peak_shape_builds_the_model_from_the_chosen_ions():
    raw = FakeRaw(n_spectra=20)
    result = measure_peak_shape(raw, MASSES, shape_masses=MASSES[[0, 3]], model="sqrt")
    assert result.model.masses == pytest.approx(MASSES[[0, 3]])
    assert len(result.shape_per_ion) == len(MASSES)
    assert result.model.resolution(MASSES[0]) == pytest.approx(true_resolution(MASSES[0]), rel=0.02)
    with pytest.raises(ValueError):
        measure_peak_shape(raw, MASSES, shape_masses=[100.0], model="sqrt")


class CrowdedRaw(FakeRaw):
    """A source ion of half the resolution, and every other peak with a neighbour, each at another distance."""
    SOURCE = 36.04439

    def spectra(self, start, stop):
        out = []
        for i in range(start, stop):
            peaks = [(m, 3e4) for m in MASSES] + [(m * (1 + d / true_resolution(m)), 1.2e4) for d, m in zip((-4.2, -2.6, 2.0, 3.4, 4.8), MASSES)]
            out.append(synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, true_resolution, rng=np.random.default_rng(i))
                       + synthetic_spectrum(N, CAL.p1, CAL.p2, [(self.SOURCE, 3e6)], 0.5 * true_resolution(self.SOURCE)))
        return np.array(out)


def test_an_ion_keeps_its_own_shape_and_the_others_share_one_that_neighbours_do_not_spoil():
    raw, source = CrowdedRaw(), CrowdedRaw.SOURCE
    masses = np.sort(np.append(MASSES, source))
    result = measure_peak_shape(raw, masses, block=10, own_masses=[source], pooled=True)
    model = result.model
    assert list(model.own) == [source] and source not in model.masses.tolist()
    assert float(model.resolution(source)) == pytest.approx(0.5 * true_resolution(source), rel=0.03)
    assert float(model.resolution(100.0)) == pytest.approx(true_resolution(100.0), rel=0.03)   # not pulled down by the source ion
    pooled = model.shape(100.0)
    assert np.allclose(model.shape(30.0).values, pooled.values, rtol=0, atol=1e-12)   # one shape at all masses
    assert np.abs(pooled.values - GAUSSIAN).max() < 0.03                           # the neighbours dropped out of the median
    single = measure_peak_shape(raw, masses, block=10, own_masses=[source]).model  # per ion: each keeps its neighbour
    assert max(np.abs(single.shape(m).values - GAUSSIAN).max() for m in MASSES) > 0.2
    alone = measure_peak_shape(raw, masses, shape_masses=[source], block=10, own_masses=[source]).model
    assert alone.masses.tolist() == [source]                                       # no other shape ion: it serves for all
