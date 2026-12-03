import numpy as np
import pytest

from fairtof.masscal import (Calibration, calibrate_spectrum, fit_calibration, leave_one_out_ppm,
                             peak_position, residuals_ppm)
from fairtof.synthetic import synthetic_spectrum

N = 320_000
TRUE = Calibration(16854.0, 2935.0)
MASSES = np.array([21.022086, 29.997440, 31.989281, 59.049141, 180.937310, 182.934360])


def spectrum(seed=None, area=2e5, calibration=TRUE, extra=()):
    peaks = [(m, area) for m in MASSES] + list(extra)
    rng = None if seed is None else np.random.default_rng(seed)
    return synthetic_spectrum(N, calibration.p1, calibration.p2, peaks, resolution=3500, baseline=0.5, rng=rng)


def test_peak_position_is_sub_bin_accurate():
    position, fwhm = peak_position(spectrum(), TRUE.bin(59.049141) + 4.0, search_bins=15)
    assert position == pytest.approx(TRUE.bin(59.049141), abs=0.02)
    true_fwhm = TRUE.bin(59.049141 * (1 + 0.5 / 3500)) - TRUE.bin(59.049141 * (1 - 0.5 / 3500))
    assert fwhm == pytest.approx(true_fwhm, rel=0.02)


def test_peak_position_reports_missing_peak():
    assert np.isnan(peak_position(np.zeros(1000), 500, 10)[0])


@pytest.mark.parametrize("model", ["sqrt", "power"])
def test_fit_recovers_exact_positions(model):
    calibration = fit_calibration(TRUE.bin(MASSES), MASSES, model)
    assert np.abs(residuals_ppm(calibration, TRUE.bin(MASSES), MASSES)).max() < 1e-3
    assert calibration.p3 == pytest.approx(0.5, abs=1e-6)


def test_power_model_follows_a_non_sqrt_instrument():
    instrument = Calibration(16000.0, 2900.0, 0.4995)
    bins = instrument.bin(MASSES)
    assert np.abs(residuals_ppm(fit_calibration(bins, MASSES, "sqrt"), bins, MASSES)).max() > 5
    assert np.abs(residuals_ppm(fit_calibration(bins, MASSES, "power"), bins, MASSES)).max() < 1e-3
    assert np.abs(leave_one_out_ppm(bins, MASSES, "power")).max() < 1e-2


def test_calibrate_noisy_spectrum_from_a_wrong_first_guess():
    # First guess off by about 100 ppm, counting noise, and a neighbour 600 ppm from NO+.
    guess = Calibration(TRUE.p1 * 1.00005, TRUE.p2)
    result = calibrate_spectrum(spectrum(seed=3, extra=[(30.0155, 2e4)]), MASSES, guess)
    assert np.abs(result.residual_ppm).max() < 1.0
    probe = np.array([45.0335, 107.0491, 137.1325])
    assert np.abs((result.calibration.mass(TRUE.bin(probe)) - probe) / probe * 1e6).max() < 1.0


def test_calibrate_skips_absent_calibrant():
    masses = np.append(MASSES, 250.0)
    result = calibrate_spectrum(spectrum(), masses, TRUE)
    assert np.isnan(result.bins[-1]) and np.isnan(result.residual_ppm[-1])
    assert np.abs(result.residual_ppm[:-1]).max() < 0.5


def test_calibrate_leaves_out_a_misplaced_calibrant_on_request():
    # Instead of the calibrant at m/z 100 there is only a peak 60 ppm higher.
    masses = np.append(MASSES, 100.0)
    data = spectrum(seed=3, extra=[(100.0 * (1 + 60e-6), 2e5)])
    plain = calibrate_spectrum(data, masses, TRUE, model="sqrt")
    guarded = calibrate_spectrum(data, masses, TRUE, model="sqrt", reject_ppm=15.0)
    assert np.nanmax(np.abs(plain.residual_ppm)) > 20
    assert np.isnan(guarded.residual_ppm[-1]) and np.isfinite(guarded.residual_ppm[:-1]).all()
    assert np.nanmax(np.abs(guarded.residual_ppm)) < 3
    assert abs(guarded.calibration.mass(TRUE.bin(150.0)) / 150.0 - 1) * 1e6 < 2
