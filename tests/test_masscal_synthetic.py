import numpy as np

from fairtof.masscal import bin_to_mass, mass_to_bin
from fairtof.synthetic import synthetic_spectrum

P1, P2, N = 16854.0, 2935.0, 320_000


def test_calibration_round_trip():
    mass = np.array([21.022, 59.049, 180.937])
    assert np.allclose(bin_to_mass(mass_to_bin(mass, P1, P2), P1, P2), mass, rtol=1e-12)


def test_synthetic_peak_area_and_position():
    spectrum = synthetic_spectrum(N, P1, P2, [(59.049, 1000.0), (180.937, 250.0)], resolution=4500, baseline=0.0)
    assert np.isclose(spectrum.sum(), 1250.0, rtol=1e-9)
    mass = bin_to_mass(np.arange(N), P1, P2)
    near = np.abs(mass - 59.049) < 0.2
    centroid = (mass[near] * spectrum[near]).sum() / spectrum[near].sum()
    assert abs(centroid - 59.049) / 59.049 * 1e6 < 1.0  # ppm


def test_synthetic_noise_is_reproducible_and_poisson():
    make = lambda seed: synthetic_spectrum(N, P1, P2, [(59.049, 1e5)], 4500, baseline=0.01, rng=np.random.default_rng(seed))
    assert np.array_equal(make(1), make(1))
    assert abs(make(1).sum() - (1e5 + 0.01 * N)) < 5 * np.sqrt(1e5 + 0.01 * N)
