import numpy as np
import pytest

from fairtof.baseline import measure_baseline
from fairtof.masscal import Calibration
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
# One peak per unit mass with a mass defect that grows with mass, as for organic ions.
PEAKS = [(m * 1.0008, 5000.0) for m in range(17, 340)]


_PEAKS_ONLY = synthetic_spectrum(N, CAL.p1, CAL.p2, PEAKS, 2200.0)  # computed once, it is slow


def spectrum(baseline, rng=None, extra_peaks=()):
    expected = _PEAKS_ONLY + baseline
    if extra_peaks:
        expected = expected + synthetic_spectrum(N, CAL.p1, CAL.p2, extra_peaks, 2200.0)
    return expected if rng is None else rng.poisson(expected).astype(float)


def test_flat_baseline_is_recovered_under_peaks():
    result = measure_baseline(spectrum(0.08), CAL)
    assert result.masses[0] == pytest.approx(1.6) and result.masses[-1] > 350
    assert np.allclose(result.values[result.masses < 300], 0.08, rtol=1e-3)
    # The widest peaks, at the highest masses, reach slightly into the window.
    assert np.allclose(result.spectrum(N), 0.08, rtol=0.02)


def test_sparse_counts_give_an_unbiased_mean():
    # 0.08 counts per bin: nine bins in ten are empty, a median of the bins would be zero.
    rng = np.random.default_rng(1)
    block = np.mean([spectrum(0.08, rng) for _ in range(10)], axis=0)
    result = measure_baseline(block, CAL)
    use = result.masses > 17
    assert np.mean(result.values[use]) == pytest.approx(0.08, rel=0.02)
    assert np.std(result.values[use]) < 0.012


def test_sloping_baseline_is_followed():
    slope = 20.0 * np.exp(-np.arange(N) / 20_000.0)  # e.g. the tail of a very large peak
    result = measure_baseline(spectrum(0.0) + slope, CAL)
    inside = np.arange(int(CAL.bin(20.0)), int(CAL.bin(150.0)))
    assert np.allclose(result(inside), slope[inside], rtol=0.01)


def test_a_peak_inside_the_window_is_ignored():
    clean = measure_baseline(spectrum(0.08), CAL)
    stray = measure_baseline(spectrum(0.08, extra_peaks=[(40.625, 200.0)]), CAL)
    assert np.allclose(stray.values, clean.values, rtol=0.01)
    plain_mean = 0.08 + 200.0 / (CAL.bin(40.8) - CAL.bin(40.4))
    assert plain_mean > 0.25  # what a mean over the whole window would have given


def test_baseline_is_constant_beyond_the_outer_nodes():
    result = measure_baseline(spectrum(0.08), CAL)
    assert result(0) == result.values[0] and result(N - 1) == result.values[-1]


def test_bad_window_is_refused():
    with pytest.raises(ValueError):
        measure_baseline(spectrum(0.08), CAL, window=(0.8, 0.5))


def test_bin_axis_starting_below_mass_zero():
    cal = Calibration(16854.0, 2935.0, 0.4999)  # bin 0 has no mass in this calibration
    assert np.isnan(cal.mass(0))
    result = measure_baseline(np.full(N, 0.08), cal)
    assert result.masses[0] == pytest.approx(1.6) and np.allclose(result.values, 0.08)


# ── The median of few ion counts lies below their mean ─────────────────────────────

@pytest.mark.parametrize("mean, parts", [(0.5, 8), (1.0, 8), (3.0, 8), (20.0, 8), (2.0, 5), (2.0, 4)])
def test_the_expected_median_of_counts_is_what_drawn_counts_give(mean, parts):
    from fairtof.baseline import median_of_counts

    drawn = np.median(np.random.default_rng(3).poisson(mean, (200000, parts)), axis=1).mean()
    assert median_of_counts(mean, parts) == pytest.approx(drawn, rel=0.01)


def test_the_median_of_one_count_is_its_mean_and_many_counts_have_no_bias():
    from fairtof.baseline import median_of_counts

    assert median_of_counts(2.5, 1) == pytest.approx(2.5, rel=1e-9)
    assert median_of_counts(1.0, 8) == pytest.approx(0.855, abs=0.002)        # 15 % low at one ion per part
    assert median_of_counts(250.0, 8) == pytest.approx(250.0, rel=0.002)


def test_with_the_number_of_ions_known_a_baseline_of_few_counts_is_not_too_low():
    # 0.01 ions per bin and spectrum, ten spectra: two to six ions in each of the eight parts of a window
    rng = np.random.default_rng(5)
    block = np.mean([rng.poisson(np.full(N, 0.01)) for _ in range(10)], axis=0)
    use = slice(40, 300)
    plain = measure_baseline(block, CAL).values[use]
    known = measure_baseline(block, CAL, ions_per_unit=10.0).values[use]
    assert np.mean(plain) / 0.01 < 0.97
    assert np.mean(known) / 0.01 == pytest.approx(1.0, abs=0.015)


def test_a_baseline_of_many_counts_is_left_as_it_is():
    rng = np.random.default_rng(6)
    block = rng.poisson(np.full(N, 40.0)).astype(float)
    plain, known = measure_baseline(block, CAL), measure_baseline(block, CAL, ions_per_unit=1.0)
    assert np.allclose(known.values, plain.values, rtol=2e-3)
    high = measure_baseline(block, CAL, ions_per_unit=1000.0)                 # beyond the table: untouched
    assert np.array_equal(high.values[50:], plain.values[50:])
    assert np.array_equal(measure_baseline(np.zeros(N), CAL, ions_per_unit=10.0).values, np.zeros(len(plain.values)))


def test_a_file_that_does_not_say_what_one_ion_gives_gets_the_plain_median():
    from fairtof.baseline import ions_per_unit

    class Silent:
        pass

    class Says:
        units_per_ion = 4.0

    assert ions_per_unit(Silent(), 10) is None and ions_per_unit(Says(), 10) == 2.5
