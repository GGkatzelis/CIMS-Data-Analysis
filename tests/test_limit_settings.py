"""The numbers that decide a check, a remark of the review or a proposal are settings, with the old values as defaults."""
import inspect

import netCDF4
import pytest

from fairtof import diagnostics, evaluation, identity
from fairtof.config import LIMIT_SETTINGS, load_config
from fairtof.peaklist import ion_mass
from fairtof.process import process_file

STRONG = ["H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Water_21;H3[18O]+;21.022086;0;0;1;M;N;1;1;none
1;Oxygen_32;O2+;31.989281;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Standard_181;C6H4Cl3+;180.937310;0;0;1;M;N;1;1;none
1;Standard_183;C6H4Cl2[37Cl]+;182.934360;0;0;1;M;N;1;1;none
"""
SETTINGS = '[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\n[output]\nhistory = false\n'
OXYGEN = ion_mass("O2+")


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("limits")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    write_raw_file(folder / "raw.h5", [(ion_mass(ion), 40000.0) for ion in STRONG]
                   + [(OXYGEN, 400000.0), (OXYGEN * (1 + 0.9 / 2200.0), 100000.0)])   # O2+ with a shoulder the fit cannot follow
    return folder


def config(folder, text):
    path = folder / "settings.toml"
    path.write_text(SETTINGS + text, encoding="utf-8")
    return load_config(path)


def check(done, start):
    return next(c for c in done.checks if c.question.startswith(start))


def test_the_defaults_are_the_numbers_the_functions_have(folder):
    plain = config(folder, "")
    assert plain.limits == evaluation.LIMITS
    assert plain.checks == {key: default for key, (default, _) in LIMIT_SETTINGS["checks"].items()}
    evaluate = inspect.signature(evaluation.evaluate).parameters
    assert (plain.checks["independent_min_cps"], plain.checks["independent_min_separation"]) == (
        evaluate["min_cps"].default, evaluate["min_separation"].default)
    search, review = inspect.signature(diagnostics.unexplained_signal).parameters, inspect.signature(diagnostics.peak_checks).parameters
    tests, echo = inspect.signature(identity.identify).parameters, inspect.signature(diagnostics.find_echo).parameters
    assert plain.review_limits == {
        "significance": search["min_significance"].default, "min_fraction": search["min_fraction"].default,
        "wing_fraction": search["min_wing_fraction"].default, "formula_tolerance": search["tolerance_fwhm"].default,
        "detection": review["detection"].default, "max_inflation": review["max_inflation"].default,
        "follow_correlation": review["follow_correlation"].default, "follow_distance": review["follow_fwhm"].default,
        "identity_sigmas": tests["n_sigma"].default, "isotope_significance": tests["min_significance"].default,
        "echo_share": echo["max_share"].default, "echo_places": echo["min_places"].default}
    assert all(meaning and meaning[0].islower() or meaning.startswith(("95", "...")) for section in LIMIT_SETTINGS.values()
               for _, meaning in section.values())


def test_a_limit_of_the_settings_decides_the_check_and_is_named_in_it(folder, tmp_path):
    strict = process_file(folder / "raw.h5", config(folder, ""), tmp_path / "a")
    share = check(strict, "How much of the signal at unit masses with listed peaks")
    assert share.passed is False and share.limit == "5 %"
    loose = process_file(folder / "raw.h5", config(folder, "[checks]\nnot_reproduced = 0.5\ncalibration_ppm = 0.001\n"), tmp_path / "b")
    share = check(loose, "How much of the signal at unit masses with listed peaks")
    assert share.passed is True and share.limit == "50 %" and share.result == check(strict, "How much of the signal at").result
    axis = check(loose, "Do the calibration ions lie on the fitted mass axis")
    assert axis.passed is False and axis.limit == "0.001 ppm" and check(strict, "Do the calibration ions lie").passed is True
    assert "more than 100 % not reproduced" in check(loose, "At how many of these").question
    with netCDF4.Dataset(loose.result) as data:                          # the result file says with which limits
        assert "not_reproduced = 0.5" in data.settings and "50 %" in list(data["check_limit"][:])


def test_noise_and_isotope_limits_reach_their_checks(folder, tmp_path):
    done = process_file(folder / "raw.h5", config(folder, "[checks]\nnoise_low = 5\nnoise_high = 6\n"), tmp_path)
    noise = check(done, "Is the scatter of the time series")
    assert noise.limit == "5 to 6" and noise.passed is False
    ratio = evaluation.IsotopeRatio("light", "heavy", measured=0.108, uncertainty=1e-6, expected=0.100)
    assert not evaluation.isotope_ratio_ok(ratio) and evaluation.isotope_ratio_ok(ratio, 0.1)
    assert not evaluation.isotope_ratio_ok(ratio, 0.07)


FIXED = ('[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\nselect = false\n'
         'ions = ["H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n[fit]\ntie_listed_isotopes = false\n[output]\nhistory = false\n')


def test_which_peaks_count_as_strong_and_separate_is_a_setting(folder, tmp_path):
    def run(text, out):
        path = folder / "fixed.toml"
        path.write_text(FIXED + text, encoding="utf-8")
        return process_file(folder / "raw.h5", load_config(path), tmp_path / out)

    usual = run("", "a")                                                 # O2+, acetaldehyde and the standard at m/z 183 are tested
    assert "(3) sit at the mass" in check(usual, "Do strong, separate peaks").question
    assert check(usual, "Do listed isotope peaks").limit == "all"
    for text in ("[checks]\nindependent_min_cps = 1e9\n", "[checks]\nindependent_min_separation = 1e9\n"):
        none = run(text, "b")
        assert [c.result for c in none.checks if c.step == "Peak shape"] == ["could not be tested"]
    wide = run("[checks]\nmass_error_ppm = 1e-6\nresolution_deviation = 1e-9\nmass_trend_ppm = 1e6\n", "c")
    assert check(wide, "Do strong, separate peaks").passed is False and check(wide, "Do the same peaks have the width").passed is False


def test_the_limits_of_the_review_decide_what_is_reported(folder, tmp_path):
    usual = process_file(folder / "raw.h5", config(folder, ""), tmp_path / "a")
    assert usual.n_unexplained >= 1 and usual.n_doubtful < usual.n_peaks
    blind = process_file(folder / "raw.h5", config(folder, "[review]\nsignificance = 1e9\ndetection = 1e9\n"), tmp_path / "b")
    assert blind.n_unexplained == 0 and blind.n_doubtful == blind.n_peaks      # nothing found, nothing "detected"
    keen = process_file(folder / "raw.h5", config(folder, "[review]\nmax_inflation = 1.0000001\nmin_fraction = 1e-6\n"
                                                  "wing_fraction = 1e-9\nsignificance = 3\n"), tmp_path / "c")
    assert keen.n_unexplained > usual.n_unexplained


@pytest.mark.parametrize("text, message", [
    ("[checks]\ncalibration_ppm = 0\n", r"'calibration_ppm' in \[checks\] must be a number above 0"),
    ("[checks]\nnot_reproduced = \"5 %\"\n", "must be a number above 0"),
    ("[checks]\nnoise_low = 1.5\n", r"'noise_low' in \[checks\] must be below 'noise_high'"),
    ("[checks]\nmisfit = 0.1\n", "unknown setting"),
    ("[review]\nfollow_correlation = 1\n", "must be a number above 0 and below 1"),
    ("[review]\ndetection = -3\n", r"'detection' in \[review\] must be a number above 0"),
    ("[review]\nsignificance = true\n", "must be a number above 0"),
])
def test_wrong_limits_are_refused_with_the_reason(folder, text, message):
    with pytest.raises(ValueError, match=message):
        config(folder, text)
