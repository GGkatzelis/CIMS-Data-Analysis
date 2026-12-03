import numpy as np
import pytest

from fairtof.masscal import Calibration, select_calibrants
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
GOOD = [21.022086, 39.032651, 59.049141, 93.069877, 180.937310, 182.934360]
DISPLACED, WEAK, ABSENT, DOUBLE = 45.033491, 69.069877, 120.0, 107.049141
PEAKS = ([(m, 2e4) for m in GOOD] + [(DISPLACED * (1 + 30e-6), 2e4), (WEAK, 300.0)]
         + [(DOUBLE, 2e4), (DOUBLE * (1 + 0.6 / 2200.0), 2e4)])  # two peaks 0.6 FWHM apart look like one wide peak
CANDIDATES = np.sort(GOOD + [DISPLACED, WEAK, ABSENT, DOUBLE])


class FakeRaw:
    n_samples, units_per_ion = N, 1.0

    def __init__(self, peaks=PEAKS, n_spectra=40):
        self.n_spectra = n_spectra
        self._expected = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0, baseline=0.02)

    def instrument_calibration(self):
        return CAL.p1 * (1 + 40e-6), CAL.p2  # the recorder's calibration is 80 ppm off

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._expected).astype(float) for i in range(start, stop)])


def test_only_sound_and_consistent_ions_are_used():
    chosen = select_calibrants(FakeRaw(), CANDIDATES, model="sqrt", n_blocks=4)
    result = dict(zip(CANDIDATES, zip(chosen.used, chosen.remark, chosen.sound)))
    assert all(result[m][0] and result[m][1] == "" for m in GOOD)
    assert not result[DISPLACED][0] and "ppm from the mass axis" in result[DISPLACED][1]
    assert result[DISPLACED][2]  # a clean peak all the same: usable for the peak shape
    assert not result[WEAK][0] and "too weak" in result[WEAK][1]
    assert not result[ABSENT][0] and "no peak found" in result[ABSENT][1]
    assert not result[DOUBLE][0] and "too wide" in result[DOUBLE][1] and not result[DOUBLE][2]
    at = list(CANDIDATES).index(DISPLACED)
    assert chosen.offset_ppm[at] == pytest.approx(30.0, abs=3.0)
    assert np.all(np.abs(chosen.offset_ppm[chosen.used]) < 2.0)


def test_too_few_good_ions_is_an_error():
    with pytest.raises(ValueError, match="needs 3"):
        select_calibrants(FakeRaw(), [GOOD[0], WEAK, ABSENT, DOUBLE], model="sqrt", n_blocks=3)
