"""Peaks beside the ions from the ion source: flagged as uncertain and set apart in the checks that decide on delivery."""
import netCDF4
import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.evaluation import source_shares
from fairtof.identity import Identity, Verdict, isotope_check
from fairtof.peaklist import ion_mass, isotope_peaks
from fairtof.process import process_file
from fairtof.results import Result

SOURCE = "H2ONH4+"
HEAVY = isotope_peaks(SOURCE, 1e-4)


def test_the_share_of_the_source_ions_counts_their_isotope_peaks_listed_or_not():
    listed = max(HEAVY, key=lambda peak: peak[1])                       # the largest isotope peak, in the list and fitted freely
    others = [peak for peak in HEAVY if peak is not listed]
    two_up = [m for m, _ in HEAVY if np.floor(m + 0.2) == 38][0]
    masses = np.array([ion_mass(SOURCE), listed[0], 37.10, two_up + 0.03, 59.049141, 59.10])
    mean = np.array([1e6, listed[1] * 1e6, 50.0, 100.0, 500.0, -20.0])
    satellites = [others, [], [], [], [], []]
    related, share = source_shares(masses, mean, [SOURCE, "", "", "", "C3H7O+", ""], satellites, np.full(6, -1), [ion_mass(SOURCE)])
    assert list(related) == [True, True, False, False, False, False]
    assert share[0] == pytest.approx(1.0) and share[4] == 0.0 and share[5] == 0.0   # negative signal counts as none
    at_37 = listed[1] * 1e6 + sum(r for m, r in others if np.floor(m + 0.2) == 37) * 1e6
    at_38 = sum(r for m, r in others if np.floor(m + 0.2) == 38) * 1e6
    assert share[2] == pytest.approx(at_37 / (at_37 + 50.0)) and share[1] == share[2]
    assert share[3] == pytest.approx(at_38 / (at_38 + 100.0)) and 0.5 < share[3] < 1.0


def test_a_listed_isotope_peak_that_is_tied_is_counted_once_and_no_source_ion_means_no_share():
    listed = max(HEAVY, key=lambda peak: peak[1])
    masses = np.array([ion_mass(SOURCE), listed[0], 37.10])
    mean = np.array([1e6, listed[1] * 1e6, 1000.0])
    related, share = source_shares(masses, mean, [SOURCE, "", ""], [[listed], [], []], np.array([-1, 0, -1]), [ion_mass(SOURCE)])
    assert list(related) == [True, True, False]
    assert share[2] == pytest.approx(listed[1] * 1e6 / (listed[1] * 1e6 + 1000.0))
    related, share = source_shares(masses, mean, [SOURCE, "", ""], [[listed], [], []], np.array([-1, 0, -1]), [])
    assert not related.any() and not share.any()
    related, _ = source_shares(masses, mean, ["no formula", "", ""], [[], [], []], np.full(3, -1), [ion_mass(SOURCE)])
    assert list(related) == [True, False, False]                        # a source ion without a readable formula has no isotope peaks to look for
    related, share = source_shares(masses, mean, ["no formula", "", ""], [[], [], []], np.array([-1, 0, -1]), [ion_mass(SOURCE)])
    assert list(related) == [True, True, False]                         # yet a peak tied to it is one of its own
    assert share[2] == 0.0                                              # and a tied peak is not counted by itself
    _, share = source_shares(masses[:1], [0.5], [SOURCE], [[]], np.array([-1]), [ion_mass(SOURCE)])
    assert share[0] == 1.0                                              # however weak, alone at its unit mass it holds all of it


STRONG = ["H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Water_21;H3[18O]+;21.022086;0;0;1;M;N;1;1;none
1;Oxygen_32;O2+;31.989281;0;0;1;M;N;1;1;none
1;Phosphine_35;H4P+;35.004510;0;0;1;M;N;1;1;none
1;Peroxide_34;H2O2+;34.004930;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Standard_181;C6H4Cl3+;180.937310;0;0;1;M;N;1;1;none
1;Standard_183;C6H4Cl2[37Cl]+;182.934360;0;0;1;M;N;1;1;none
"""
SETTINGS = '[instrument]\nname = "test"\n{line}\n[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\n{more}'
OXYGEN = ion_mass("O2+")


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("beside")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    peaks = [(ion_mass(ion), 40000.0) for ion in STRONG] + [(OXYGEN, 400000.0), (ion_mass("H2O2+"), 600.0), (ion_mass("H4P+"), 3000.0)]
    peaks += [(mass, ratio * 400000.0) for mass, ratio in isotope_peaks("O2+", 1e-5)]
    write_raw_file(folder / "raw.h5", peaks)
    return folder


def run(folder, out, line="", more=""):
    path = folder / "settings.toml"
    path.write_text(SETTINGS.format(line=line, more=more), encoding="utf-8")
    return Result.open(process_file(folder / "raw.h5", load_config(path), out).result)


def test_a_peak_beside_the_isotope_peak_of_a_source_ion_is_flagged(folder, tmp_path):
    result = run(folder, tmp_path, 'source_ions = ["O2+"]')
    flagged = [name for name, beside in zip(result.names, result.beside_source) if beside]
    assert flagged == ["Peroxide_34"]                                    # the 18O peak of O2+ holds most of m/z 34
    k = result.names.index("Peroxide_34")
    assert "beside an ion from the ion source" in result.remarks[k] and "uncertain" in result.remarks[k]
    assert not any("ion source" in remark for i, remark in enumerate(result.remarks) if i != k)
    with netCDF4.Dataset(result.path) as data:
        share = np.asarray(data["peak_source_share"][:])
    assert 0.6 < share[k] < 0.9 and share[result.names.index("Oxygen_32")] == pytest.approx(1.0)
    assert share[result.names.index("Phosphine_35")] == 0.0 and share[result.names.index("Acetone_59")] == 0.0
    unit = result.unit_mass
    assert list(unit["mass"][unit["source"]]) == [32.0, 34.0]            # m/z 34 is summed up with the source ions
    apart = [check for check in result.checks if check["step"] == "Peak fit"][-1]
    assert "m/z 32, 34)" in apart["question"]


def test_no_peak_is_flagged_without_source_ions_or_below_the_limit(folder, tmp_path):
    plain = run(folder, tmp_path / "plain")
    assert not plain.beside_source.any() and not any("ion source" in remark for remark in plain.remarks)
    with netCDF4.Dataset(plain.path) as data:
        assert "peak_source_share" not in data.variables and "peak_beside_source" not in data.variables
    lenient = run(folder, tmp_path / "lenient", 'source_ions = ["O2+"]', "[checks]\nsource_share = 0.95\n")
    assert not lenient.beside_source.any()
    unit = lenient.unit_mass
    assert list(unit["mass"][unit["source"]]) == [32.0]
    same = run(folder, tmp_path / "same", 'source_ions = ["O2+"]')
    assert np.array_equal(same.cps, plain.cps, equal_nan=True)           # the flag changes no value


def test_the_isotope_check_sets_source_ions_and_peaks_beside_them_apart():
    def item(name, verdict):
        return Identity(name, isotope_step=1, isotope_ratio=0.04, isotope_sigma=0.001, verdicts=(Verdict("X+", 0.0, "", 1.0, verdict, 0.05),))

    items = [item("Source", "does not fit"), item("Beside", "does not fit"), item("Compound", "fits")]
    all_in = isotope_check(items)
    assert all_in.passed is False and "(3)" in all_in.question and "apart" not in all_in.question
    apart = isotope_check(items, apart=[True, True, False])
    assert apart.passed is True and "(1)" in apart.question and "ion source and the peaks beside them apart" in apart.question
    assert "apart, too little: Source (-20 %), Beside (-20 %)" in apart.result
    still = isotope_check(items[:2] + [item("Compound", "does not fit")], apart=[True, True, False])
    assert still.passed is False and "1 too little: Compound" in still.result
