import numpy as np
import pytest

from fairtof.fit import PeakFitter, fit_file
from fairtof.masscal import Calibration
from fairtof.peakshape import DEFAULT_GRID, PeakShape, PeakShapeModel
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
GAUSSIAN = PeakShape(DEFAULT_GRID, np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2), np.zeros_like(DEFAULT_GRID), 1)
SHAPE = PeakShapeModel([100.0], [GAUSSIAN], [2200.0])  # the same Gaussian at all masses
FWHM_100 = 100.0 / 2200.0


def spectrum(peaks, baseline=0.0, rng=None):
    return synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0, baseline=baseline, rng=rng)


def fitter(masses):
    return PeakFitter(masses, CAL, SHAPE, N)


def test_isolated_peaks_give_their_area():
    peaks = [(21.022, 3e5), (59.049, 4000.0), (180.937, 250.0)]
    areas, _ = fitter([m for m, _ in peaks]).fit(spectrum(peaks))
    assert areas[0] == pytest.approx([a for _, a in peaks], rel=2e-3)


def test_overlapping_peaks_are_separated():
    peaks = [(100.0, 5000.0), (100.0 + FWHM_100, 300.0), (100.0 + 2.2 * FWHM_100, 20.0)]
    f = fitter([m for m, _ in peaks])
    areas, _ = f.fit(spectrum(peaks))
    assert areas[0] == pytest.approx([a for _, a in peaks], rel=1e-2, abs=0.5)
    assert f.separation == pytest.approx([1.0, 1.0, 1.2], rel=0.01)


def test_baseline_is_subtracted():
    peaks = [(100.0, 50.0)]
    areas, _ = fitter([100.0]).fit(spectrum(peaks, baseline=0.5), baseline=np.full(N, 0.5))
    assert areas[0, 0] == pytest.approx(50.0, rel=2e-3)


def test_absent_peak_scatters_around_zero_and_sigma_matches_scatter():
    rng = np.random.default_rng(3)
    peaks = [(100.0, 400.0), (100.0 + 1.5 * FWHM_100, 0.0), (137.13, 30.0)]
    spectra = np.array([spectrum(peaks, 0.08, rng) for _ in range(400)])
    areas, sigma = fitter([m for m, _ in peaks]).fit(spectra, baseline=np.full(N, 0.08))
    mean_error = areas.std(axis=0) / np.sqrt(len(spectra))
    assert np.all(np.abs(areas.mean(axis=0) - [400.0, 0.0, 30.0]) < 4 * mean_error)
    assert (areas[:, 1] < 0).mean() > 0.3  # not forced to be positive
    assert np.median(sigma, axis=0) == pytest.approx(areas.std(axis=0), rel=0.12)


def test_unresolved_peaks_have_large_uncertainty_but_correct_sum():
    rng = np.random.default_rng(4)
    close = [(100.0, 300.0), (100.0 + 0.25 * FWHM_100, 300.0)]
    spectra = np.array([spectrum(close, 0.0, rng) for _ in range(200)])
    areas, sigma = fitter([m for m, _ in close]).fit(spectra)
    alone, sigma_alone = fitter([100.0]).fit(np.array([spectrum(close[:1], 0.0, rng)]))
    assert np.median(sigma[:, 0]) > 2.5 * sigma_alone[0, 0]
    assert areas.sum(axis=1).mean() == pytest.approx(600.0, rel=0.01)
    assert areas.sum(axis=1).std() < 0.6 * areas[:, 0].std()


def test_peaks_off_the_bin_axis_are_nan_and_model_reproduces_spectrum():
    peaks = [(59.049, 4000.0), (100.0, 500.0)]
    f = fitter([59.049, 100.0, 400.0])
    data = spectrum(peaks)
    areas, sigma = f.fit(data)
    assert list(f.inside) == [True, True, False]
    assert np.isnan(areas[0, 2]) and np.isnan(sigma[0, 2])
    assert np.abs(f.model(areas[0]) - data).max() < 0.01 * data.max()


class FakeRaw:
    """Stands in for a raw file: noisy synthetic spectra that drift by 60 ppm."""

    CALIBRANTS = [(21.022086, 2e5), (39.032651, 8e4), (59.049141, 5e4), (180.937310, 2e4), (182.934360, 2e4)]
    PEAKS = [(45.0335, 800.0), (100.0, 300.0), (100.0 + 1.5 * FWHM_100, 60.0), (137.1325, 40.0)]
    n_samples, counts_to_cps, units_per_ion = N, 1.0 / 30.0, 1.0

    def __init__(self, n_spectra=20):
        self.n_spectra = n_spectra
        self.time = np.datetime64("2023-01-01T00:00") + np.arange(n_spectra) * np.timedelta64(30, "s")

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        out = []
        for i in range(start, stop):
            p1 = CAL.p1 * (1.0 + 30e-6 * i / self.n_spectra)  # 60 ppm in mass over the file
            out.append(synthetic_spectrum(N, p1, CAL.p2, self.CALIBRANTS + self.PEAKS, 2200.0, baseline=0.08,
                                          rng=np.random.default_rng(i)))
        return np.array(out)


def test_fit_file_returns_cps_for_a_drifting_file():
    raw = FakeRaw()
    masses = [m for m, _ in FakeRaw.PEAKS]
    result = fit_file(raw, masses, [m for m, _ in FakeRaw.CALIBRANTS], model="sqrt")
    assert result.cps.shape == (20, 4) and result.time is raw.time
    true = np.array([a for _, a in FakeRaw.PEAKS]) / 30.0
    error = result.cps.mean(axis=0) - true
    assert np.all(np.abs(error) < 4 * result.cps.std(axis=0) / np.sqrt(20) + 0.01 * true)
    assert np.median(result.sigma, axis=0) == pytest.approx(result.cps.std(axis=0), rel=0.5)
    assert np.nanmax(np.abs(result.calibration_residual_ppm)) < 5


def test_two_peaks_at_the_same_mass_are_refused():
    with pytest.raises(ValueError, match="same m/z"):
        fitter([100.0, 100.00001, 137.13])


def test_isotope_peak_is_taken_out_of_a_peak_at_the_same_place():
    # A strong ion at m/z 92 with an isotope peak (7 %) right next to a weak ion at m/z 93.
    main, weak = 92.0, 93.02
    satellite = (93.02 + 0.5 * 93.0 / 2200.0, 0.07)
    truth = [(main, 20000.0), (satellite[0], 0.07 * 20000.0), (weak, 300.0)]
    data = spectrum(truth)
    plain, _ = fitter([main, weak]).fit(data)
    tied = PeakFitter([main, weak], CAL, SHAPE, N, isotope_peaks=[[satellite], []])
    areas, sigma = tied.fit(data)
    assert plain[0, 1] > 600.0  # without isotopes the weak ion collects the isotope signal
    assert areas[0] == pytest.approx([20000.0, 300.0], rel=0.01)
    assert np.abs(tied.model(areas[0]) - data).max() < 0.01 * data.max()
    assert sigma[0, 1] > fitter([weak]).fit(spectrum([(weak, 300.0)]))[1][0, 0]  # main peak's uncertainty carried over


def test_isotope_peak_inside_the_group_of_its_main_peak_and_without_neighbours():
    main = 100.0
    near = (100.0 + 2.0 * FWHM_100, 0.3)  # within the main peak's own fit window
    far = (102.0, 0.1)  # where nothing else is fitted
    data = spectrum([(main, 5000.0), (near[0], 1500.0), (far[0], 500.0)])
    tied = PeakFitter([main], CAL, SHAPE, N, isotope_peaks=[[near, far]])
    areas, _ = tied.fit(data)
    assert areas[0, 0] == pytest.approx(5000.0, rel=0.01)
    assert tied.model(areas[0]).sum() == pytest.approx(7000.0, rel=0.01)
    with pytest.raises(ValueError, match="heavier"):
        PeakFitter([main], CAL, SHAPE, N, isotope_peaks=[[(99.0, 0.1)]])


def test_fit_file_ties_a_listed_isotope_peak_to_its_main_peak():
    # The last peak is declared an isotope peak (ratio 0.2) of the first: it is not fitted on its own.
    raw = FakeRaw()
    masses = [m for m, _ in FakeRaw.PEAKS]
    tied = [None, None, None, (0, 0.2)]
    satellites = [[(masses[3], 0.2)], [], [], []]
    result = fit_file(raw, masses, [m for m, _ in FakeRaw.CALIBRANTS], model="sqrt", isotope_peaks=satellites, tied=tied)
    assert result.cps.shape == (20, 4) and list(result.tied_to) == [-1, -1, -1, 0]
    assert np.allclose(result.cps[:, 3], 0.2 * result.cps[:, 0]) and np.allclose(result.sigma[:, 3], 0.2 * result.sigma[:, 0])
    assert result.cps[:, 1].mean() == pytest.approx(300.0 / 30.0, rel=0.05)  # the free peaks are as before
    with pytest.raises(ValueError, match="fitted freely"):
        fit_file(raw, masses, [m for m, _ in FakeRaw.CALIBRANTS], model="sqrt", tied=[None, None, (3, 0.5), (0, 0.2)])


# ── Ions that keep their own shape (ions from the ion source) ───────────────────

def test_an_ion_with_its_own_shape_and_its_isotope_peak_are_fitted_with_it():
    # Found on real data: reagent ions twice as wide in the tails as the other peaks. Fitted with the
    # shape of the other peaks, or the others with theirs, the areas were 10 to 15 % off.
    source, other = 54.05495, 104.10699
    isotope = (source + 1.9958, 0.004)
    wide = PeakShape(DEFAULT_GRID, np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2), np.zeros_like(DEFAULT_GRID), 1)
    data = (synthetic_spectrum(N, CAL.p1, CAL.p2, [(source, 2e6), (isotope[0], 0.004 * 2e6)], 1100.0)   # half the resolution
            + spectrum([(other, 4000.0)]))
    model = PeakShapeModel([100.0], [GAUSSIAN], [2200.0], own={source: (wide, 1100.0)})
    assert model.shape(source) is wide and model.shape(source * (1 + 1e-6)) is not wide
    assert model.resolution(np.array([source, other])) == pytest.approx([1100.0, 2200.0])
    assert float(model.resolution(source)) == 1100.0 and float(SHAPE.resolution(source)) == 2200.0
    tied = PeakFitter([source, other], CAL, model, N, isotope_peaks=[[isotope], []])
    areas, _ = tied.fit(data)
    assert areas[0] == pytest.approx([2e6, 4000.0], rel=2e-3)
    assert np.abs(tied.model(areas[0]) - data).max() < 0.005 * data.max()          # the isotope peak has the width of its ion
    plain, _ = PeakFitter([source, other], CAL, SHAPE, N, isotope_peaks=[[isotope], []]).fit(data)
    assert abs(plain[0, 0] / 2e6 - 1) > 0.1                                        # one shape for all: far off


def test_a_weak_isotope_peak_of_an_ion_that_is_wide_for_being_strong_is_a_peak_like_any_other():
    # Found on real data: the 18O peak of a reagent ion with a hundred ions per extraction had the narrow shape of
    # ordinary peaks. Drawn with the wide shape of its ion it reached into its neighbours, which came out negative.
    # It was as high as the isotope ratio times the height of its ion: the tails of the strong peak had no part in it.
    source = 54.05495
    isotope, neighbour = (source + 1.9958, 0.004), source + 1.9958 + 2.0 * (source + 1.9958) / 2200.0
    wide = PeakShape(DEFAULT_GRID, np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2), np.zeros_like(DEFAULT_GRID), 1)
    data = (synthetic_spectrum(N, CAL.p1, CAL.p2, [(source, 2e6)], 1100.0)
            + spectrum([(isotope[0], 0.004 * 2e6 / 2.0), (neighbour, 800.0)]))  # ordinary width; half the width, so half the area
    lent = PeakShapeModel([100.0], [GAUSSIAN], [2200.0], own={source: (wide, 1100.0)})
    kept = PeakShapeModel([100.0], [GAUSSIAN], [2200.0], own={source: (wide, 1100.0)}, lend_from={source: 0.01})
    assert lent.lends(source, 0.004) and not kept.lends(source, 0.004) and kept.lends(source, 0.01)
    assert not kept.lends(100.0, 1.0)                                           # no shape of its own: nothing to lend
    right, _ = PeakFitter([source, neighbour], CAL, kept, N, isotope_peaks=[[isotope], []]).fit(data)
    wrong, _ = PeakFitter([source, neighbour], CAL, lent, N, isotope_peaks=[[isotope], []]).fit(data)
    assert right[0] == pytest.approx([2e6, 800.0], rel=5e-3)
    assert abs(wrong[0, 1] / 800.0 - 1) > 0.3
    both = PeakShapeModel([100.0], [GAUSSIAN], [2200.0], own={source: (wide, 1100.0)}, lend_from={source: 0.003})
    strong, _ = PeakFitter([source, neighbour], CAL, both, N, isotope_peaks=[[isotope], []]).fit(data)
    assert strong[0] == pytest.approx(wrong[0])                                 # an isotope peak above the ratio takes the shape


# ── The one shape that ordinary peaks share, corrected by what the fit leaves over ─

class ManyPeaks:
    """Gaussian peaks, well apart, as spectra of a raw file."""
    n_samples, units_per_ion, counts_to_cps = N, 1.0, 1.0 / 30.0
    MASSES = [41.0 + 6.0 * k for k in range(24)]

    def __init__(self, masses=None, n_spectra=20):
        self.n_spectra, self.masses = n_spectra, self.MASSES if masses is None else masses
        self.time = np.arange(n_spectra) * 30.0
        self._clean = spectrum([(m, 5e4) for m in self.masses], baseline=0.02)

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._clean).astype(float) for i in range(start, stop)])


def test_a_shared_shape_with_wings_too_high_is_corrected_from_the_left_over_of_separate_peaks():
    # Found on real data: the median over the profiles of peaks in a crowded spectrum kept 2 % of the peak height
    # in the wings. Every peak came out some percent too large and weak neighbours negative.
    from dataclasses import replace
    from fairtof.fit import refine_shared_shape
    from fairtof.peakshape import PeakShapeResult
    raw = ManyPeaks()
    high = PeakShape(DEFAULT_GRID, GAUSSIAN.values + 0.02 * (np.abs(DEFAULT_GRID) < 2.5), np.zeros_like(DEFAULT_GRID), 1)
    start = PeakShapeResult(PeakShapeModel([40.0, 180.0], [high, high], [2200.0, 2200.0]), high, [], np.array([]), np.array([]), None)
    calibrants = raw.MASSES[::4]
    before = fit_file(raw, raw.MASSES, calibrants, model="sqrt", peak_shape=start)
    assert np.median(before.cps.mean(axis=0) * 30.0 / 5e4) > 1.05                       # the wings counted in: too large
    refined = refine_shared_shape(raw, raw.MASSES, calibrants, start, model="sqrt")
    shape = refined.model.shape(100.0)
    assert np.abs(shape.values - GAUSSIAN.values).max() < 0.004 and shape.n_profiles >= 20
    after = fit_file(raw, raw.MASSES, calibrants, model="sqrt", peak_shape=refined)
    assert after.cps.mean(axis=0) * 30.0 == pytest.approx(5e4, rel=0.01)
    few = ManyPeaks(masses=ManyPeaks.MASSES[:1] + ManyPeaks.MASSES[8:9] + ManyPeaks.MASSES[-1:])
    same = refine_shared_shape(few, few.masses, few.masses, start, model="sqrt", n_blocks=3)
    assert same.model is start.model                                                    # too few separate peaks: left as it is
    kept = replace(start, model=PeakShapeModel([40.0, 180.0], [high, high], [2200.0, 2200.0], own={m: (high, 2200.0) for m in raw.MASSES}))
    assert refine_shared_shape(raw, raw.MASSES, calibrants, kept, model="sqrt").model is kept.model   # peaks with a shape of their own take no part


class PeaksWithFarWings(ManyPeaks):
    """Peaks whose shape keeps 0.3 % of its height from 3.5 to 5 peak widths on either side."""
    TRUE = PeakShape(DEFAULT_GRID, GAUSSIAN.values + 0.003 * (np.abs(DEFAULT_GRID) > 3.5), np.zeros_like(DEFAULT_GRID), 1)

    def __init__(self):
        super().__init__()
        clean, bins = np.full(N, 0.02), np.arange(N)
        for mass in self.masses:
            position = float(CAL.bin(mass))
            fwhm = float(CAL.bin(mass + mass / 4400.0) - CAL.bin(mass - mass / 4400.0))
            near = slice(int(position - 6 * fwhm), int(position + 6 * fwhm))
            clean[near] += 5e4 * self.TRUE((bins[near] - position) / fwhm) / (fwhm * self.TRUE.area_per_height)
        self._clean = clean


def test_beyond_where_peaks_are_fitted_the_shared_shape_takes_the_signal_as_it_is():
    # Found on real data: the shape is known to 5 peak widths, a peak is fitted to 4. Out there the left-over is the
    # whole signal; added as a correction in every round it grew to several times what the peaks hold there.
    from fairtof.fit import refine_shared_shape
    from fairtof.peakshape import PeakShapeResult
    raw = PeaksWithFarWings()
    start = PeakShapeResult(PeakShapeModel([40.0, 180.0], [GAUSSIAN, GAUSSIAN], [2200.0, 2200.0]), GAUSSIAN, [], np.array([]), np.array([]), None)
    calibrants = raw.MASSES[::4]
    once = refine_shared_shape(raw, raw.MASSES, calibrants, start, model="sqrt", rounds=1).model.shape(100.0)
    often = refine_shared_shape(raw, raw.MASSES, calibrants, start, model="sqrt", rounds=5).model.shape(100.0)
    outside, wing = (np.abs(DEFAULT_GRID) > 4.15) & (np.abs(DEFAULT_GRID) < 4.9), (np.abs(DEFAULT_GRID) > 3.6) & (np.abs(DEFAULT_GRID) < 3.9)
    for shape in (once, often):
        assert shape.values[outside] == pytest.approx(0.003, abs=0.0006)      # what the peaks hold there, after one round or five
        assert shape.values[wing] == pytest.approx(0.003, abs=0.0006)         # inside, the left-over is added as before
    assert often.area_per_height == pytest.approx(raw.TRUE.area_per_height, rel=0.003)
    assert np.abs(often.values - raw.TRUE.values)[np.abs(DEFAULT_GRID) > 3.6].max() < 0.0015   # no step where the fitted part ends
    narrow = refine_shared_shape(raw, raw.MASSES, calibrants, start, model="sqrt", half_window=3.0, rounds=5).model.shape(100.0)
    assert narrow.values[outside] == pytest.approx(0.003, abs=0.0006)         # the same where peaks are fitted less far out
