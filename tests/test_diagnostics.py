import warnings

import numpy as np
import pytest

from fairtof.diagnostics import peak_checks, unexplained_signal
from fairtof.fit import fit_file
from fairtof.masscal import Calibration
from fairtof.peaklist import Peak, PeakList, candidate_formulas, ion_mass
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
FWHM_100 = 100.0 / 2200.0
CALIBRANTS = [(21.022086, 2e5), (39.032651, 8e4), (59.049141, 5e4), (180.937310, 2e4), (182.934360, 2e4)]
ACETALDEHYDE = ion_mass("C2H5O+")
UNLISTED = ion_mass("C4H9O+")  # 73.065, present in the data but not in the peak list
PRESENT = [(ACETALDEHYDE, 3000.0), (100.0, 600.0), (UNLISTED, 400.0), (137.1325, 100.0)]
LISTED = PeakList(
    (Peak("acetaldehyde", "C2H5O+", ACETALDEHYDE), Peak("at 100", "", 100.0),
     Peak("twin of 100", "", 100.0 + 0.3 * FWHM_100), Peak("absent", "", 120.0), Peak("monoterpenes", "", 137.1325)),
    unused=(Peak("butanone, switched off", "C4H9O+", UNLISTED),))
LISTED = PeakList(tuple(sorted(LISTED.peaks + tuple(Peak(f"calibrant {m:.0f}", "", m) for m, _ in CALIBRANTS),
                               key=lambda p: p.mass)), unused=LISTED.unused)


class FakeRaw:
    n_samples, counts_to_cps, units_per_ion = N, 1.0 / 30.0, 1.0

    def __init__(self, n_spectra=20):
        self.n_spectra = n_spectra
        self.time = np.datetime64("2023-01-01T00:00") + np.arange(n_spectra) * np.timedelta64(30, "s")
        self._expected = synthetic_spectrum(N, CAL.p1, CAL.p2, CALIBRANTS + PRESENT, 2200.0, baseline=0.08)

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._expected).astype(float) for i in range(start, stop)])


@pytest.fixture(scope="module")
def fit():
    return fit_file(FakeRaw(), LISTED.masses, [m for m, _ in CALIBRANTS], model="sqrt")


def test_unlisted_peak_is_reported_with_its_likely_identity(fit):
    report = unexplained_signal(fit, LISTED)
    assert len(report) == 1
    found = report[0]
    assert found.mass == pytest.approx(UNLISTED, abs=0.2 * 73.0 / 2200.0)
    assert found.cps == pytest.approx(400.0 / 30.0, rel=0.1)
    assert found.switched_off == ("butanone, switched off",)
    assert "C4H9O+" in [formula for formula, _, _ in found.formulas]
    assert found.nearest == "calibrant 59" and found.distance_fwhm > 100


def test_the_mass_of_a_left_over_peak_is_found_far_better_than_the_step_of_the_search(fit):
    # the search walks in steps of a quarter peak width (113 ppm here); the mass is then settled between the steps
    found = unexplained_signal(fit, LISTED)[0]
    assert abs(found.mass / UNLISTED - 1.0) * 1e6 < 10.0
    assert found.cps == pytest.approx(400.0 / 30.0, rel=0.03)
    assert found.formulas[0][0] == "C4H9O+" and abs(found.formulas[0][2]) < 10.0


def test_left_over_peaks_anywhere_between_the_steps_get_their_mass():
    # five strong unlisted ions at masses that have nothing to do with the steps of the search
    ions = ["C3H5O+", "C5H9+", "C6H7+", "C7H9+", "C8H11+"]

    class Raw(FakeRaw):
        def __init__(self):
            super().__init__()
            self._expected = synthetic_spectrum(N, CAL.p1, CAL.p2, CALIBRANTS + PRESENT + [(ion_mass(i), 3000.0) for i in ions],
                                                2200.0, baseline=0.08)

    report = unexplained_signal(fit_file(Raw(), LISTED.masses, [m for m, _ in CALIBRANTS], model="sqrt"), LISTED)
    for ion in ions:
        nearest = min(report, key=lambda item: abs(item.mass - ion_mass(ion)))
        assert abs(nearest.mass / ion_mass(ion) - 1.0) * 1e6 < 5.0, ion
        assert nearest.cps == pytest.approx(100.0, rel=0.02)
        assert nearest.formulas[0][0] == ion


def test_the_search_can_be_kept_to_parts_of_the_mass_axis(fit):
    everywhere = unexplained_signal(fit, LISTED)[0]
    inside = unexplained_signal(fit, LISTED, ranges=[(72.7, 73.7)])
    assert len(inside) == 1 and inside[0].mass == pytest.approx(everywhere.mass, rel=2e-6)
    assert inside[0].cps == pytest.approx(everywhere.cps, rel=1e-3) and inside[0].switched_off == everywhere.switched_off
    assert unexplained_signal(fit, LISTED, ranges=[(60.0, 61.0), (72.0, 72.9), (73.3, 80.0)]) == []    # just beside it: nothing
    assert unexplained_signal(fit, LISTED, ranges=[]) == []
    two = unexplained_signal(fit, LISTED, ranges=[(72.0, 73.06), (73.06, 74.0), (73.0, 73.5)])          # touching and overlapping
    assert len(two) == 1 and two[0].mass == pytest.approx(everywhere.mass, rel=2e-6)


def test_nothing_is_reported_when_the_list_is_complete():
    complete = PeakList(tuple(sorted(LISTED.peaks + (Peak("butanone", "C4H9O+", UNLISTED),), key=lambda p: p.mass)))
    result = fit_file(FakeRaw(), complete.masses, [m for m, _ in CALIBRANTS], model="sqrt")
    assert unexplained_signal(result, complete) == []


def test_peak_checks_mark_absent_and_inseparable_peaks(fit):
    checks = {check.name: check for check in peak_checks(fit, LISTED.names)}
    assert checks["acetaldehyde"].remarks == () and checks["monoterpenes"].remarks == ()
    assert checks["absent"].remarks == ("not detected",)
    assert "not separable from at 100" in checks["twin of 100"].remarks
    assert "not separable from twin of 100" in checks["at 100"].remarks
    assert checks["twin of 100"].inflation > 2 and checks["acetaldehyde"].inflation == pytest.approx(1.0, abs=0.01)
    assert checks["at 100"].correlation < -0.5  # one signal split in two: the parts mirror each other
    assert checks["acetaldehyde"].mean_cps == pytest.approx(100.0, rel=0.02)


def test_candidate_formulas():
    names = [formula for formula, _, _ in candidate_formulas(59.0491, 20.0)]
    assert names[0] == "C3H7O+"
    assert candidate_formulas(47.024, 30.0)[0][0] == "H3N2O+"
    assert "C6H6+" not in [f for f, _, _ in candidate_formulas(78.0464, 10.0)]
    assert "C6H6+" in [f for f, _, _ in candidate_formulas(78.0464, 10.0, radicals=True)]
    for formula, mass, ppm in candidate_formulas(137.13, 100.0):
        assert mass == pytest.approx(ion_mass(formula), abs=1e-9) and abs(ppm) <= 100.0


def test_a_listed_peak_beyond_the_recorded_masses_is_not_fitted_and_said_so():
    masses = np.append(LISTED.masses, 400.0)                           # the spectra end near m/z 354
    fit = fit_file(FakeRaw(6), masses, [m for m, _ in CALIBRANTS], model="sqrt")
    assert np.all(np.isnan(fit.cps[:, -1])) and np.all(np.isfinite(fit.cps[:, :-1]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                 # said in the remark, not as a warning
        checks = peak_checks(fit)
    assert list(checks[-1].remarks) == ["not fitted (outside the recorded mass range)"]
    assert not any("not fitted" in remark for check in checks[:-1] for remark in check.remarks)
