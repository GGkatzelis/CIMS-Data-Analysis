"""What the flanks of the peaks beside it leave open of a peak (`identity.neighbour_uncertainty`): nothing for a peak
that stands alone, much for a small peak under the flank of a large one, and it is told in the result file."""
from dataclasses import replace

import netCDF4
import numpy as np
import pytest

from fairtof.fit import fit_file
from fairtof.identity import neighbour_remark, neighbour_uncertainty
from fairtof.masscal import Calibration
from fairtof.peakshape import DEFAULT_GRID, PeakShape, PeakShapeModel, PeakShapeResult
from fairtof.results import Result
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
STRONG = [41.0 + 6.0 * k for k in range(24)]
BESIDE = STRONG[5] * (1.0 + 2.0 / 2200.0)        # a weak peak two peak widths above a strong one
MASSES = STRONG + [BESIDE, 400.0]                # and one beyond the recorded range


class Raw:
    """Gaussian peaks of 500,000 ions, well apart, and one of 500 ions beside one of them."""
    n_samples, units_per_ion, counts_to_cps, n_spectra = N, 1.0, 1.0 / 30.0, 20
    time = np.arange(20) * 30.0
    _clean = synthetic_spectrum(N, CAL.p1, CAL.p2, [(m, 5e5) for m in STRONG] + [(BESIDE, 500.0)], 2200.0, baseline=0.02)

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._clean).astype(float) for i in range(start, stop)])


@pytest.fixture(scope="module")
def fit():
    # fitted with a shape whose wings are 0.5 % of the height too high: the flanks are not reproduced exactly
    gaussian = np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2)
    off = PeakShape(DEFAULT_GRID, gaussian + 0.005 * (np.abs(DEFAULT_GRID) < 2.5), np.zeros_like(DEFAULT_GRID), 1)
    shape = PeakShapeResult(PeakShapeModel([40.0, 180.0], [off, off], [2200.0, 2200.0]), off, [], np.array([]), np.array([]), None)
    return fit_file(Raw(), MASSES, STRONG[::4], model="sqrt", peak_shape=shape)


def test_a_peak_alone_is_left_open_by_nothing_and_a_small_one_under_a_flank_by_much(fit):
    share, values = neighbour_uncertainty(fit)
    mean = np.nanmean(fit.cps[:, :26], axis=0)
    assert 0.002 < share < 0.2                                     # the flanks are off by a share that the file itself shows
    alone = [k for k in range(24) if k != 5]
    assert np.all(values[alone] < 0.02 * share * mean[alone])      # nothing else is fitted under a peak that stands alone
    weak, strong = 24, 5
    assert 0.02 * share * mean[strong] < values[weak] < 0.5 * share * mean[strong]   # the part of the strong peak fitted under the weak one
    assert values[weak] > 100 * values[alone].max() and values[strong] < 0.01 * values[weak]
    assert values[weak] > 0.5 * (500.0 / 30.0)                     # here: as much as the weak peak itself, or more
    assert np.isnan(values[25])                                    # outside the recorded range: not known


def test_a_tied_isotope_peak_has_the_value_of_its_ion_times_its_ratio(fit):
    tied_to, cps = np.asarray(fit.tied_to).copy(), fit.cps.copy()
    tied_to[6], cps[:, 24] = 24, 10.0                               # as if peak 6 were an isotope peak of the weak one
    share, values = neighbour_uncertainty(replace(fit, tied_to=tied_to, cps=cps))
    assert values[24] > 0 and values[6] == pytest.approx(values[24] * np.nanmean(cps[:, 6]) / 10.0)
    cps[:, 24] = -1.0                                               # nothing to go by where the ion itself is not there
    assert np.isnan(neighbour_uncertainty(replace(fit, tied_to=tied_to, cps=cps))[1][6])


def test_the_remark_is_made_for_a_peak_that_is_small_beside_what_is_left_open():
    remark = neighbour_remark(2.0, 1.0, 0.012)
    assert remark.startswith("not separable from the larger peaks beside it") and "1.2 %" in remark and "1 ions per second" in remark
    assert neighbour_remark(3.5, 1.0, 0.012) == "" and neighbour_remark(2.0, 1.0, 0.012, detection=1.5) == ""
    assert neighbour_remark(2.0, 0.0, 0.0) == "" and neighbour_remark(0.0, 1.0, 0.012) == "" and neighbour_remark(-1.0, 1.0, 0.012) == ""
    assert neighbour_remark(2.0, float("nan"), 0.012) == ""


def test_the_result_file_tells_it_for_every_peak(result_file):
    with netCDF4.Dataset(result_file) as data:
        item = data.variables["peak_neighbour_uncertainty"]
        assert item.units == "s-1" and item.flank_share >= 0.0 and "cps_uncertainty" in item.comment
        values = np.ma.filled(item[:].astype(float), np.nan)
    result = Result.open(result_file)
    assert np.array_equal(result.peak["neighbour_uncertainty"], values, equal_nan=True) and np.all(values[np.isfinite(values)] >= 0.0)
    told = dict(result.describe("Cresol_109"))["Left open by the flanks of the peaks beside it"]
    assert told.endswith("ions per second") or told == "not measured"
