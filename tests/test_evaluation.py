import numpy as np
import pytest

from fairtof.evaluation import evaluate
from fairtof.fit import fit_file
from fairtof.masscal import Calibration
from fairtof.peaklist import Peak, PeakList, ion_mass
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
CALIBRANTS = ["H3[18O]+", "H5[18O]O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TOLUENE, ACETALDEHYDE, BENZALDEHYDE = ion_mass("C7H9+"), ion_mass("C2H5O+"), ion_mass("C7H7O+")
SHIFT_PPM = 80.0  # the peak listed as benzaldehyde really lies this much higher
BASELINE = 0.08
PRESENT = ([(ion_mass(ion), 1e5) for ion in CALIBRANTS[:3]] + [(ion_mass("C6H4Cl3+"), 1e5), (ion_mass("C6H4Cl2[37Cl]+"), 0.9599e5)]
           + [(ACETALDEHYDE, 3000.0), (TOLUENE, 9000.0), (BENZALDEHYDE * (1 + SHIFT_PPM * 1e-6), 6000.0), (125.0, 4000.0)])
LISTED = PeakList(tuple(sorted(
    [Peak(ion, ion, ion_mass(ion)) for ion in CALIBRANTS]
    + [Peak("acetaldehyde", "C2H5O+", ACETALDEHYDE), Peak("toluene", "C7H9+", TOLUENE), Peak("benzaldehyde", "C7H7O+", BENZALDEHYDE)],
    key=lambda p: p.mass)))


class FakeRaw:
    n_samples, counts_to_cps, units_per_ion = N, 1.0 / 30.0, 1.0

    def __init__(self, n_spectra=40, drift_ppm=60.0):
        self.n_spectra, self._drift = n_spectra, drift_ppm
        self.time = np.datetime64("2023-01-01T00:00") + np.arange(n_spectra) * np.timedelta64(30, "s")

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        out = []
        for i in range(start, stop):  # the mass axis drifts during the file
            p1 = CAL.p1 * (1.0 + 0.5e-6 * self._drift * (i // 10) / max(self.n_spectra // 10 - 1, 1))
            expected = synthetic_spectrum(N, p1, CAL.p2, PRESENT, 2200.0, baseline=BASELINE)
            out.append(np.random.default_rng(i).poisson(expected).astype(float))
        return np.array(out)


@pytest.fixture(scope="module")
def fit():
    return fit_file(FakeRaw(), LISTED.masses, [ion_mass(ion) for ion in CALIBRANTS], model="sqrt")


@pytest.fixture(scope="module")
def evaluation(fit):
    return evaluate(fit, LISTED)


def test_file_averages_are_sharp_despite_drift(fit):
    # Without alignment the 60 ppm drift would smear the average and leave a residual of several per cent.
    k = int(np.argmin(np.abs(fit.masses - TOLUENE)))
    centre, half = fit.calibration.bin(TOLUENE), 60
    window = slice(int(centre) - half, int(centre) + half)
    residual = fit.mean_spectrum[window] - fit.mean_baseline[window] - fit.mean_model[window]
    assert np.abs(residual).sum() < 0.03 * fit.mean_model[window].sum()
    assert fit.baseline_nodes.shape == (4, len(fit.baseline_masses)) and list(fit.block_start) == [0, 10, 20, 30]
    assert np.nanmean(fit.cps[:, k]) == pytest.approx(300.0, rel=0.02)


def test_mass_error_and_width_of_independent_peaks(evaluation):
    peaks = {p.name: p for p in evaluation.peaks}
    assert peaks["toluene"].independent and peaks["acetaldehyde"].independent
    assert not peaks["C3H7O+"].independent  # calibration ions are not an independent test
    assert abs(peaks["toluene"].mass_error_ppm) < 3 and abs(peaks["acetaldehyde"].mass_error_ppm) < 3
    assert peaks["benzaldehyde"].mass_error_ppm == pytest.approx(SHIFT_PPM, abs=5)
    assert peaks["toluene"].resolution == pytest.approx(peaks["toluene"].resolution_assumed, rel=0.05)
    assert peaks["toluene"].misfit < 0.03 < peaks["benzaldehyde"].misfit
    assert peaks["toluene"].noise_ratio == pytest.approx(1.0, abs=0.35)


def test_unit_masses_baseline_and_isotope_ratio(evaluation):
    unit = dict(zip(evaluation.unit_mass, zip(evaluation.unit_misfit, evaluation.unit_listed)))
    assert unit[93.0][0] < 0.03 and unit[93.0][1]
    assert unit[125.0][0] > 0.9 and not unit[125.0][1]  # signal without any listed peak
    clean = evaluation.node_clean
    assert clean.sum() > 100 and abs(np.median(evaluation.node_excess[clean])) < 0.03
    assert np.median(evaluation.node_baseline[clean]) == pytest.approx(BASELINE / 30.0, rel=0.05)
    (ratio,) = evaluation.isotope_ratios
    assert (ratio.light, ratio.heavy) == ("C6H4Cl3+", "C6H4Cl2[37Cl]+")
    assert ratio.expected == pytest.approx(0.9599, abs=0.001) and ratio.measured == pytest.approx(0.9599, rel=0.02)


def test_checks_name_what_needs_a_look(evaluation):
    by_question = {check.question.split(" (")[0].split("?")[0]: check for check in evaluation.checks}
    assert by_question["Do the calibration ions lie on the fitted mass axis"].passed
    assignment = next(c for c in evaluation.checks if c.step == "Mass assignment" and "formula" in c.question)
    assert assignment.passed is False and "benzaldehyde (+8" in assignment.result
    assert next(c for c in evaluation.checks if c.step == "Baseline").passed
    assert next(c for c in evaluation.checks if c.step == "Isotopes").passed
    assert "125" in next(c for c in evaluation.checks if c.step == "Peak list").result


def test_the_baseline_under_a_peak_is_given_as_a_share_of_its_signal(fit):
    # found by the mutation run: nothing checked this number
    toluene = next(p for p in evaluate(fit, LISTED).peaks if p.name == "toluene")
    fwhm_bins = CAL.bin(TOLUENE * (1 + 0.5 / 2200.0)) - CAL.bin(TOLUENE * (1 - 0.5 / 2200.0))
    assert toluene.baseline_share == pytest.approx(3.0 * fwhm_bins * BASELINE / 9000.0, rel=0.1)   # over +-1.5 widths
