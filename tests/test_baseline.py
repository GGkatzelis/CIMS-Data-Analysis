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
