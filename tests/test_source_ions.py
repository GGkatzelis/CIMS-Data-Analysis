"""Ions from the ion source: their unit masses are summed up apart from those of the compounds measured."""
import netCDF4
import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.history import summary
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result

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
SETTINGS = '[instrument]\nname = "test"\n{line}\n[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\n'
OXYGEN = ion_mass("O2+")


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("source")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    # O2+ with a shoulder of a quarter of its size 0.9 peak widths above it: a peak the fit cannot reproduce
    write_raw_file(folder / "raw.h5", [(ion_mass(ion), 40000.0) for ion in STRONG]
                   + [(OXYGEN, 400000.0), (OXYGEN * (1 + 0.9 / 2200.0), 100000.0)])
    return folder


def run(folder, line, out):
    path = folder / "settings.toml"
    path.write_text(SETTINGS.format(line=line), encoding="utf-8")
    return process_file(folder / "raw.h5", load_config(path), out)


def fit_checks(done):
    return [c for c in done.checks if c.step == "Peak fit"]


def test_without_the_setting_the_shoulder_of_the_source_ion_decides_the_number(folder, tmp_path):
    done = run(folder, "", tmp_path)
    share = fit_checks(done)[0]
    assert "ion source" not in share.question and share.passed is False
    assert len(fit_checks(done)) == 2
    with netCDF4.Dataset(done.result) as data:
        assert "unit_mass_source_ion" not in data.variables
    assert not Result.open(done.result).unit_mass["source"].any()


def test_with_the_setting_the_source_ions_are_summed_up_apart(folder, tmp_path):
    before = run(folder, "", tmp_path / "before")
    done = run(folder, 'source_ions = ["O2+", "H3O+"]', tmp_path / "with")   # H3O+ is not in the data: no unit mass, no harm
    share, poor, apart = fit_checks(done)
    assert "those of the ions from the ion source and their isotope peaks apart" in share.question and share.passed is True
    assert float(share.result.rstrip(" %")) < 1.0
    assert "m/z 32)" in apart.question and apart.limit == "for information" and apart.passed is True
    assert float(apart.result.split(" %")[0]) > 10.0
    assert float(fit_checks(before)[0].result.rstrip(" %")) > 5.0     # the number that mixed the two
    unit = Result.open(done.result).unit_mass
    assert list(unit["mass"][unit["source"]]) == [32.0]
    assert unit["listed"][unit["source"]].all()
    assert int(poor.result) == int(fit_checks(before)[1].result) - 1   # m/z 32 no longer counts among the poor ones
    # nothing else in the result changes
    with netCDF4.Dataset(done.result) as new, netCDF4.Dataset(before.result) as old:
        for name in ("cps", "unit_mass_share_not_reproduced", "unit_mass_signal", "unexplained_mass"):
            assert np.array_equal(np.asarray(new[name][:]), np.asarray(old[name][:]), equal_nan=True), name


def test_the_unit_mass_of_a_source_ion_is_one_whole_number_wide(folder, tmp_path):
    done = run(folder, 'source_ions = ["C3H7O+"]', tmp_path)           # acetone, m/z 59.049: only m/z 59
    unit = Result.open(done.result).unit_mass
    assert list(unit["mass"][unit["source"]]) == [59.0]


def test_the_history_follows_the_number_of_the_compounds(folder, tmp_path):
    import fairtof.history as history
    numbers = {}
    original = history.summary

    def keep(fit, evaluation, ions):
        numbers[evaluation.unit_source is not None] = original(fit, evaluation, ions)
        return numbers[evaluation.unit_source is not None]

    import fairtof.process as process
    old = process.summary
    process.summary = keep
    try:
        run(folder, "", tmp_path / "a")
        run(folder, 'source_ions = ["O2+"]', tmp_path / "b")
    finally:
        process.summary = old
    assert summary is original
    differing = [key for key in numbers[True] if numbers[True][key] != numbers[False][key]]
    assert len(differing) == 1 and numbers[True][differing[0]] < 0.2 * numbers[False][differing[0]]


@pytest.mark.parametrize("line, message", [
    ('source_ions = "O2+"', "must be a list of ion formulas"),
    ("source_ions = [32]", "must be a list of ion formulas"),
    ('source_ions = ["O2"]', "must end in"),
    ('source_ions = ["Xx+"]', "unknown element"),
])
def test_a_wrong_setting_is_refused_with_the_reason(folder, line, message):
    path = folder / "wrong.toml"
    path.write_text(SETTINGS.format(line=line), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_ions_in_a_blanked_range_may_be_named(folder):
    path = folder / "blanked.toml"
    path.write_text(SETTINGS.format(line='blanked = [[18.5, 19.5]]\nsource_ions = ["H3O+", "O2+"]'), encoding="utf-8")
    assert load_config(path).source_ions == ("H3O+", "O2+")


# ── Ions that keep their own shape ([peak_shape] own) ──────────────────────────────

def test_an_ion_named_to_keep_its_own_shape_is_fitted_with_it_and_the_others_are_not(folder, tmp_path):
    # O2+ with its shoulder: no other peak looks like it. As a calibration ion named under 'own' it is fitted
    # with the shape measured on itself, so its unit mass is reproduced; the other peaks keep their areas.
    own = SETTINGS.format(line="") + 'ions = ["O2+", "H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n[peak_shape]\nown = ["O2+"]\n'
    (folder / "own.toml").write_text(own, encoding="utf-8")
    plain = SETTINGS.format(line="") + 'ions = ["O2+", "H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n'
    (folder / "plain.toml").write_text(plain, encoding="utf-8")
    after = Result.open(process_file(folder / "raw.h5", load_config(folder / "own.toml"), tmp_path / "own").result)
    before = Result.open(process_file(folder / "raw.h5", load_config(folder / "plain.toml"), tmp_path / "plain").result)
    k = after.names.index("Oxygen_32")
    at = lambda result: float(result.unit_mass["share_not_reproduced"][list(result.unit_mass["mass"]).index(32.0)])
    assert at(before) > 0.1 and at(after) < 0.02
    truth = 500000.0 / 30.0                                          # peak and shoulder together, ions per second
    assert np.nanmean(after.cps[:, k]) == pytest.approx(truth, rel=0.01)
    assert abs(np.nanmean(before.cps[:, k]) / truth - 1) > 0.03
    others = [i for i in range(len(after.names)) if i != k]
    assert np.nanmean(after.cps[:, others], axis=0) == pytest.approx(np.nanmean(before.cps[:, others], axis=0), rel=0.01)


def test_an_ion_to_keep_its_own_shape_must_be_a_calibration_ion(folder):
    text = SETTINGS.format(line="") + 'ions = ["H3[18O]+", "C3H7O+", "C7H9+"]\n[peak_shape]\nown = ["O2+"]\n'
    (folder / "bad.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="'own' in .peak_shape."):
        load_config(folder / "bad.toml")


def test_a_peak_with_too_many_ions_per_extraction_never_gives_the_shape_of_the_others(folder, tmp_path):
    # O2+ (with its shoulder) holds 0.58 ions per extraction here, the others 0.05. With the limit between the
    # two it keeps its own shape without being named, exactly as if it were named under 'own'.
    ions = 'ions = ["O2+", "H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n'
    texts = {"auto": ions + "[peak_shape]\nmax_ions_per_extraction = 0.3\n", "named": ions + '[peak_shape]\nown = ["O2+"]\n',
             "off": ions + "[peak_shape]\nmax_ions_per_extraction = 5\n"}
    results = {}
    for name, text in texts.items():
        (folder / f"{name}.toml").write_text(SETTINGS.format(line="") + text, encoding="utf-8")
        results[name] = Result.open(process_file(folder / "raw.h5", load_config(folder / f"{name}.toml"), tmp_path / name).result)
    assert np.array_equal(results["auto"].cps, results["named"].cps, equal_nan=True)
    k = results["auto"].names.index("Oxygen_32")
    truth = 500000.0 / 30.0
    assert np.nanmean(results["auto"].cps[:, k]) == pytest.approx(truth, rel=0.01)
    assert abs(np.nanmean(results["off"].cps[:, k]) / truth - 1) > 0.03       # above every peak: the rule does nothing
    assert load_config(folder / "named.toml").max_ions_per_extraction == 1.0    # the first choice


@pytest.mark.parametrize("value", ["0", "-1", "true", '"many"'])
def test_the_limit_of_ions_per_extraction_must_be_a_number_above_zero(folder, value):
    (folder / "bad.toml").write_text(SETTINGS.format(line="") + f"[peak_shape]\nmax_ions_per_extraction = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_ions_per_extraction"):
        load_config(folder / "bad.toml")


# ── Formulas that cannot exist ([formulas]) ────────────────────────────────────────

def test_a_formula_the_settings_refuse_is_fitted_as_before_and_marked_as_not_reported(folder, tmp_path):
    plain = Result.open(run(folder, "", tmp_path / "plain").result)
    done = run(folder, "[formulas]\nradical_ions = false", tmp_path / "strict")
    strict = Result.open(done.result)
    k = strict.names.index("Oxygen_32")
    assert np.array_equal(strict.cps, plain.cps, equal_nan=True)              # the fit does not know of the test
    assert plain.reported.all() and not any(plain.formula_problem)
    assert list(np.flatnonzero(~strict.reported)) == [k]
    assert strict.formula_problem[k] == "radical ion (odd number of electrons); the settings allow none"
    assert ("Not reported", "the formula " + strict.formula_problem[k]) in strict.describe("Oxygen_32")
    check = [c for c in done.checks if c.step == "Formulas"][0]
    assert check.passed is True and check.result.startswith("1 cannot and are not reported") and "Oxygen_32" in check.result
    assert [c for c in run(folder, "", tmp_path / "again").checks if c.step == "Formulas"][0].result == "yes"
    with netCDF4.Dataset(done.result) as data:
        assert data["peak_reported"][:].sum() == len(strict.names) - 1


@pytest.mark.parametrize("line", ['[formulas]\nradical_ions = false\nkeep = ["O2+"]', 'source_ions = ["O2+"]\n[formulas]\nradical_ions = false'])
def test_an_ion_named_in_the_settings_is_vouched_for(folder, tmp_path, line):
    assert Result.open(run(folder, line, tmp_path).result).reported.all()


def test_a_result_file_written_before_the_test_existed_reports_every_peak(folder, tmp_path):
    done = run(folder, "", tmp_path)
    with netCDF4.Dataset(done.result, "a") as data:
        data.renameVariable("peak_formula_problem", "old_a")
        data.renameVariable("peak_reported", "old_b")
    assert Result.open(done.result).reported.all()


@pytest.mark.parametrize("line, word", [("max_attached = -1", "max_attached"), ("max_attached = 1.5", "max_attached"),
                                        ("max_attached = true", "max_attached"), ('radical_ions = "no"', "radical_ions"),
                                        ('keep = ["Xx+"]', "keep"), ("keep = 3", "keep")])
def test_the_settings_of_the_formula_test_are_checked(folder, line, word):
    (folder / "bad.toml").write_text(SETTINGS.format(line="") + f"[formulas]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=word):
        load_config(folder / "bad.toml")


def test_the_limit_on_attached_molecules_reaches_the_run(folder):
    (folder / "limit.toml").write_text(SETTINGS.format(line="") + "[formulas]\nmax_attached = 2\n", encoding="utf-8")
    config = load_config(folder / "limit.toml")
    assert config.max_attached == 2 and config.radical_ions is True and config.keep_formulas == ()
