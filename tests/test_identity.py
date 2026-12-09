"""Which ion a peak is: the measured position and the isotope ratio, against known answers.

The raw file holds toluene with its 13C peak at the natural ratio, cresol with its 13C peak
but listed under another formula 187 ppm away (C3H9O4+), and butanone without any isotope peak.
"""
import csv

import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.evaluation import Check
from fairtof.identity import MORE, Identity, Verdict, axis_uncertainty_ppm, isotope_check, pattern, position_verdict, ratio_verdict
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result

HEAD = "Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks\n"
ROWS = [("Water_21", "H3[18O]+"), ("Acetaldehyde_45", "C2H5O+"), ("Acetone_59", "C3H7O+"), ("Butanone_73", "C4H9O+"),
        ("Low_85", "C4H5O2+"), ("High_85", "C5H9O+"), ("Toluene_93", "C7H9+"), ("WrongPair_97", "C2H9O4+"), ("C7H13_97", "C7H13+"),
        ("Wrong_109", "C3H9O4+"), ("Standard_181", "C6H4Cl3+"), ("Standard_183", "C6H4Cl2[37Cl]+")]
TABLE = HEAD + "".join(f"1;{name};{formula};{ion_mass(formula):.6f};0;0;1;M;N;1;1;none\n" for name, formula in ROWS)
LIBRARY = "ion\tx0\tsumFormula\tcharge\n" + "".join(
    f"{formula}\t{ion_mass(formula):.6f}\t{formula[:-1]}\t1\n" for formula in ("C7H9O+", "C3H9O4+", "C7H9+", "C3H9O3+", "C8H13+", "C6H9O+", "C2H9O4+"))
SETTINGS = ('[peak_table]\npath = "table.csv"\nlibrary = "known.txt"\n[calibration]\nmodel = "sqrt"\nblock = 5\nselect = false\n'
            'ions = ["H3[18O]+", "C2H5O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]\n[output]\nhistory = false\n')
C13 = 0.0108157


@pytest.fixture(scope="module")
def processed(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("identity")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "known.txt").write_text(LIBRARY, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    ions = [(ion_mass(ion), 40000.0) for ion in ("H3[18O]+", "C2H5O+", "C3H7O+", "C4H9O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+")]
    ions += [(ion_mass("C7H9+"), 40000.0), (ion_mass("[13C]C6H9+"), 40000.0 * 7 * C13),
             (ion_mass("C7H9O+"), 40000.0), (ion_mass("[13C]C6H9O+"), 40000.0 * 7 * C13)]
    ions += [(ion_mass(ion), 40000.0) for ion in ("C4H5O2+", "C5H9O+", "C6H9O+", "C7H13+")]   # two pairs, each 0.8 peak widths apart
    write_raw_file(folder / "raw.h5", ions, writes=6)
    done = process_file(folder / "raw.h5", load_config(folder / "settings.toml"), folder / "out")
    return done, Result.open(done.result)


# ── The pieces ───────────────────────────────────────────────────────────────

def test_the_isotope_peaks_one_and_two_units_up_are_summed_over_their_isotopes():
    toluene = pattern("C7H9+")
    assert set(toluene) == {1, 2} and toluene[1][1] == pytest.approx(7 * C13 + 9 * 0.000115, rel=0.01)
    assert toluene[1][0] == pytest.approx(ion_mass("[13C]C6H9+"), abs=2e-4) and toluene[2][1] == pytest.approx(21 * C13**2, rel=0.05)
    chlorine = pattern("C6H4Cl3+")
    assert chlorine[2][1] == pytest.approx(3 * 0.3199, rel=0.02) and chlorine[1][1] == pytest.approx(6 * C13, rel=0.02)
    assert set(pattern("O2+")) == {2} and pattern("O2+")[2][1] == pytest.approx(2 * 0.00205, rel=0.02)   # 17O alone is below 0.1 %
    assert pattern("H3[18O]+") == {} and pattern("C3[2H]6H3O2+") == {}    # written with a heavy isotope: not at natural abundance
    assert set(pattern("C6H4[35Cl]3+")) == {1, 2}                         # a light isotope written out changes nothing
    with pytest.raises(ValueError):
        pattern("Xx3+")


def test_an_ion_fits_the_position_within_the_uncertainties_and_else_gets_its_largest_share():
    assert position_verdict(4.0, 3.0, 0.0) == ("fits", 1.0)
    assert position_verdict(9.0, 3.0, 0.0) == ("fits", 1.0) and position_verdict(9.1, 3.0, 0.0)[0] == "does not fit"
    assert np.isnan(position_verdict(20.0, 3.0, 0.0)[1])                  # the listed ion itself has no share beside itself
    said, share = position_verdict(4.0, 3.0, 200.0)                       # 200 ppm above; the centre moved 4 +- 9 ppm at most
    assert said == "does not fit" and share == pytest.approx(13.0 / 200.0)
    said, share = position_verdict(4.0, 3.0, -200.0)                      # on the other side the centre did not move towards it
    assert said == "does not fit" and share == pytest.approx(5.0 / 200.0)
    assert position_verdict(-30.0, 3.0, 200.0) == ("does not fit", 0.0)
    assert position_verdict(195.0, 3.0, 200.0) == ("fits", 1.0)
    assert position_verdict(4.0, 3.0, 200.0, n_sigma=70.0) == ("fits", 1.0)
    assert position_verdict(9.5, 0.5, 0.0, floor_ppm=10.0) == ("fits", 1.0)        # within the mass error accepted for any peak
    assert position_verdict(10.5, 0.5, 0.0, floor_ppm=10.0)[0] == "does not fit"
    assert position_verdict(4.0, 0.5, 200.0, floor_ppm=10.0) == ("does not fit", pytest.approx(14.0 / 200.0))


def test_an_isotope_ratio_fits_is_too_small_or_decides_nothing():
    assert ratio_verdict(0.0767, 0.0001, 0.0767) == "fits" and ratio_verdict(0.0730, 0.0001, 0.0767) == "fits"   # within 5 %
    assert ratio_verdict(0.0722, 0.0001, 0.0767) == "does not fit"        # 6 % too little
    assert ratio_verdict(0.0722, 0.002, 0.0767) == "fits"                 # ... unless the uncertainty allows it
    assert ratio_verdict(0.0950, 0.0001, 0.0767) == MORE                  # more: other signal there, nothing decided
    assert ratio_verdict(0.0722, 0.0001, 0.0767, limit=0.10) == "fits" and ratio_verdict(0.0722, 0.0001, 0.0767, n_sigma=50) == "fits"


def test_the_uncertainty_of_the_mass_axis_comes_from_the_calibration_ions_left_out_in_turn():
    class Fit:
        calibration_residual_ppm = np.array([[1.0, -2.0, 3.0, np.nan]])

    class Evaluation:
        leave_one_out_ppm = np.array([[4.0, -8.0, 12.0, 16.0, np.nan]])

    assert axis_uncertainty_ppm(Evaluation, Fit) == pytest.approx(np.percentile([4, 8, 12, 16], 68))
    Evaluation.leave_one_out_ppm = None
    assert axis_uncertainty_ppm(Evaluation, Fit) == pytest.approx(np.percentile([1, 2, 3], 68))
    assert axis_uncertainty_ppm(None, Fit) == pytest.approx(np.percentile([1, 2, 3], 68))
    Fit.calibration_residual_ppm = np.array([[0.1, 0.2]])
    assert axis_uncertainty_ppm(None, Fit) == 1.0                         # never better than 1 ppm
    Fit.calibration_residual_ppm = np.array([[np.nan]])
    assert axis_uncertainty_ppm(None, Fit) == 1.0


def test_the_outcome_is_said_in_one_line():
    own = Verdict("C7H9+", 0.0, "fits", 1.0, "fits", 0.0767)
    other = Verdict("C3H9O3+", -164.0, "does not fit", 0.07, MORE, 0.0346)
    third = Verdict("C8H13+", 300.0, "does not fit", float("nan"), "does not fit", 0.0880)
    item = Identity("Toluene_93", 2.0, 3.0, 1, 0.0760, 0.0004, "", (own, other, third))
    assert item.text == ("position +2 +- 3 ppm fits C7H9+; not the main ion: C3H9O3+ (at most about 7 %), C8H13+. "
                         "isotope ratio (+1) 7.60 +- 0.04 % fits C7H9+ (7.67 %); needs more isotope signal than there is: "
                         "C8H13+ (8.80 %); not decided (other signal at that place could add to theirs): C3H9O3+")
    assert item.remaining == ("C7H9+",) and other.ruled_out and third.ruled_out and not own.ruled_out
    assert Identity("X").text == "" and Identity("X").listed is None and Identity("X").remaining == ()
    low = Identity("Y", verdicts=(Verdict("C4H9O+", 0.0, "", float("nan"), "does not fit", 0.0447),), isotope_step=1,
                   isotope_ratio=0.001, isotope_sigma=0.0005)
    assert low.text == "isotope ratio (+1) 0.10 +- 0.05 % is less than that of C4H9O+ (4.47 %)"
    both = Identity("Z", 1.0, 3.0, verdicts=(Verdict("A+", 0.0, "fits", 1.0), Verdict("B+", 5.0, "fits", 1.0)))
    assert both.text == "position +1 +- 3 ppm fits A+; fits as well: B+" and both.remaining == ("A+", "B+")


# ── A processed file ─────────────────────────────────────────────────────────

def test_the_position_tells_the_listed_ion_from_one_within_the_peak_width(processed):
    _, result = processed
    k = result.index("Toluene_93")
    assert abs(result.peak["mass_error"][k]) < 3 * result.peak["position_uncertainty"][k] < 30
    assert ion_mass("C7H9+") - ion_mass("C3H9O3+") < result.fwhm(93.07)   # the premise: closer than one peak width
    told = result.identity[k]
    assert " fits C7H9+; not the main ion: C3H9O3+ (at most about " in told
    share = float(told.split("at most about ")[1].split(" %")[0])
    assert share < 15                                                     # 164 ppm apart: little room for a second ion


def test_a_peak_listed_under_the_wrong_formula_is_found_out_by_its_position(processed):
    _, result = processed
    k = result.index("Wrong_109")
    offset = (ion_mass("C7H9O+") / ion_mass("C3H9O4+") - 1) * 1e6          # +187 ppm: where the signal really lies
    assert result.peak["mass_error"][k] == pytest.approx(offset, abs=25)
    told = result.identity[k]
    assert " does not fit C3H9O4+; fits as well: C7H9O+" in told and "at most about" not in told.split(". isotope")[0]
    assert "C8H13+" not in told                                           # further than one peak width from the listed m/z: no candidate
    described = dict(result.describe("Wrong_109"))
    assert described["Tests of which ion it is"] == told and described["Which ion"].startswith("C3H9O4+ or C7H9O+")


def test_the_isotope_ratio_fits_the_true_formula_also_where_the_peak_is_listed_under_another(processed):
    _, result = processed
    k = result.index("Toluene_93")
    assert result.peak["isotope_step"][k] == 1 and result.isotope_note[k] == ""
    assert result.peak["isotope_ratio"][k] == pytest.approx(7 * C13, rel=0.03)      # what the raw file holds
    assert result.peak["isotope_ratio_expected"][k] == pytest.approx(pattern("C7H9+")[1][1])
    assert result.peak["isotope_ratio_uncertainty"][k] < 0.002
    told = result.identity[k].split(". isotope ratio ")[1]
    assert " fits C7H9+ (7.67 %)" in told and "not decided (other signal at that place could add to theirs): C3H9O3+" in told
    wrong = result.identity[result.index("Wrong_109")].split(". isotope ratio ")[1]   # 7 carbon atoms, listed with 3
    assert "is more than that of C3H9O4+ (3.50 %)" in wrong and "fits as well: C7H9O+ (7.71 %)" in wrong


def test_missing_isotope_signal_is_outside_the_limit_and_more_of_it_is_information(processed):
    done, result = processed
    k = result.index("Butanone_73")                                       # the raw file holds no isotope peak of it
    assert abs(result.peak["isotope_ratio"][k]) < 0.005 and "is less than that of C4H9O+ (4.47 %)" in result.identity[k]
    check = next(c for c in done.checks if c.question.startswith("Do peaks whose isotope peak stands free"))
    assert check.passed is False and check.step == "Isotopes" and "Butanone_73 (-" in check.result
    assert "Toluene_93" not in check.result and "more (other signal at the place of the isotope peak" in check.result
    assert done.delivery.startswith("not for delivery") and "Isotopes" in done.delivery
    assert check.limit == "those below by more than 5 % or 3 uncertainties hold at most 5 % of the signal of the compounds"
    assert "too little, marked as not to be trusted (" in check.result


def test_what_could_not_be_tested_is_said(processed):
    _, result = processed
    notes = dict(zip(result.names, result.isotope_note))
    assert notes["Water_21"].startswith("its formula is written with a heavy isotope")
    assert notes["Standard_183"] == "the peak is itself tied to another as its isotope peak" or notes["Standard_183"].startswith("its formula")
    assert result.identity[result.index("Water_21")] == ""
    assert dict(result.describe("Water_21"))["Tests of which ion it is"].startswith("position not measured")
    assert np.isnan(result.peak["position_uncertainty"][result.index("Acetone_59")])   # a calibration ion: no test of its own position
    with open(done_csv(result), newline="", encoding="utf-8") as stream:
        rows = {row["name"]: row for row in csv.DictReader(stream)}
    assert rows["Toluene_93"]["tests_of_identity"] == result.identity[result.index("Toluene_93")]
    assert rows["Water_21"]["isotope_ratio_not_measured_because"] == notes["Water_21"]


def done_csv(result):
    return result.path.with_name(result.path.name.replace(".nc", ".peak_checks.csv"))


def test_the_check_counts_what_was_tested_and_names_the_largest():
    def item(name, ratio, said):
        return Identity(name, isotope_step=1, isotope_ratio=ratio, isotope_sigma=0.001, verdicts=(Verdict("X+", 0.0, "", 1.0, said, 0.05),))

    none = isotope_check([Identity("A"), Identity("B")])
    assert none.passed is None and none.result == "no isotope peak could be measured" and isinstance(none, Check)
    good = isotope_check([item("A", 0.05, "fits"), item("B", 0.09, MORE), Identity("C")])
    assert good.passed is True and good.question.startswith("Do peaks whose isotope peak stands free (2)")
    assert good.result == "1 have the ratio of their formula; 1 more (other signal at the place of the isotope peak, which decides nothing)"
    bad = isotope_check([item(f"P{n}", 0.04, "does not fit") for n in range(7)] + [item("A", 0.05, "fits")], limit=0.1)
    assert bad.passed is False and "7 too little: P0 (-20 %), P1 (-20 %), P2 (-20 %), P3 (-20 %), P4 (-20 %) and 2 more" in bad.result
    assert bad.limit == "none below by more than 10 % or 3 uncertainties"


# ── The position of a peak with neighbours ───────────────────────────────────

def test_the_position_of_a_peak_beside_a_neighbour_is_fitted_and_right(processed):
    _, result = processed
    assert ion_mass("C5H9O+") - ion_mass("C4H5O2+") < result.fwhm(85.05)   # the premise: closer than one peak width
    for name in ("Low_85", "High_85"):
        k = result.index(name)
        assert np.isnan(result.peak["mass_error"][k])                    # not measurable directly: the neighbour is too close
        told = result.identity[k].split(". isotope")[0]
        assert told.startswith("position ") and "(fitted beside its neighbours) fits " in told
        offset = float(told.split("position ")[1].split(" +- ")[0])
        assert abs(offset) <= 10 and 0 < result.peak["position_uncertainty"][k] < 25


def test_a_wrongly_listed_peak_beside_a_neighbour_is_found_out_by_the_fitted_position(processed):
    _, result = processed
    truth = (ion_mass("C6H9O+") / ion_mass("C2H9O4+") - 1) * 1e6           # +210 ppm: where the signal really lies
    told = result.identity[result.index("WrongPair_97")].split(". isotope")[0]
    offset = float(told.split("position ")[1].split(" +- ")[0])
    assert offset == pytest.approx(truth, abs=25)
    assert "(fitted beside its neighbours) does not fit C2H9O4+; fits as well: C6H9O+" in told
    right = result.identity[result.index("C7H13_97")].split(". isotope")[0]   # the neighbour that is listed rightly
    assert "fits C7H13+" in right


def test_no_position_where_it_cannot_be_said():
    from fairtof.identity import fitted_position

    class Shape:
        area_per_height = 1.0

        def __call__(self, x):
            return np.exp(-0.5 * (np.asarray(x) * 2.3548)**2)

    class Model:
        def resolution(self, mass):
            return 2000.0

        def shape(self, unit):
            return Shape()

    class Axis:
        def bin(self, mass):
            return 1000.0 * np.asarray(mass, dtype=float)

    class Fit:
        peak_shape = type("S", (), {"model": Model()})
        calibration = Axis()
        counts_to_cps, units_per_ion = 1.0, 1.0
        time = np.zeros(10)

    def spectrum(centre, size=1000.0, n=200_000):
        bins = np.arange(n)
        width = centre / 2000.0 * 1000.0
        return size * Shape()((bins - 1000.0 * centre) / width) / width

    fit = Fit()
    fit.mean_baseline = np.full(200_000, 0.01)
    fit.mean_spectrum = spectrum(100.02) + fit.mean_baseline             # the signal lies 200 ppm above the listed m/z
    fit.mean_model = spectrum(100.0)
    masses, mean, free = np.array([100.0]), np.array([1000.0]), np.array([True])
    offset, sigma = fitted_position(fit, masses, mean, 0, free)
    assert offset == pytest.approx(200.0, abs=3.0) and 0 < sigma < 20
    fit.mean_spectrum = spectrum(100.08) + fit.mean_baseline             # 800 ppm above: beyond the span that is tried
    assert fitted_position(fit, masses, mean, 0, free) is None
    fit.mean_spectrum = fit.mean_baseline - spectrum(100.0)              # a negative peak
    assert fitted_position(fit, masses, mean, 0, free) is None
    assert fitted_position(fit, np.array([0.0005]), mean, 0, free) is None   # outside the recorded range
