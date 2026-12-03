import numpy as np
import pytest

from fairtof.peaklist import ion_mass, read_peak_table


@pytest.mark.parametrize("formula, expected", [
    ("H3O+", 19.017841), ("H3[18O]+", 21.022086), ("NO+", 29.997440), ("O2+", 31.989281),
    ("H5O2+", 37.028406), ("C3H7O+", 59.049141), ("C[13C]H3O+", 44.021196),
    ("C6H4Cl3+", 180.937310), ("C6H4Cl2[37Cl]+", 182.934360), ("I-", 126.905021),
    ("C3H4O2H+", 73.028406), ("[56Fe]H3O2+", 90.947693),
])
def test_ion_mass(formula, expected):
    assert ion_mass(formula) == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("formula", ["C3H7O", "Xx2+", "C3h7O+", "+"])
def test_ion_mass_rejects_bad_formulas(formula):
    with pytest.raises(ValueError):
        ion_mass(formula)


TABLE = """0: No evaluation, 1: H3O, 2: NO;;;;;;legend;legend;legend;;;
Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
0;H3O;H3[18O]+;21.02234;21.01;21.03;1;M;N;13.43;2.00E-09;none
1;Toluene_93;C7H9+;93.069877;93.0;93.1;1;M;S;6.29;2.00E-09;gas standard
1;Acetone_59;C3H7O+;59.049141;59.0;59.1;1;M;S;13.07;2.00E-09;none
1;Imprecise_83;C4H3O2+;83.013304;83.0;83.1;1;M;N;13.43;2.00E-09;none
1;Wrong_111;C6H6OH+;111.0440545;111.0;111.1;1;M;N;13.43;2.00E-09;none
1;Unknown_57;[99Xx]+;56.934841;56.9;57.0;1;M;N;13.43;2.00E-09;none
2;NO_mode_only;C6H6+;78.046401;78.0;78.1;2;M;N;13.43;2.00E-09;none
;;;;;;;;;;;
"""


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text(TABLE, encoding="latin1")
    return path


def test_read_peak_table_keeps_rows_of_the_mode_sorted_by_mass(table):
    peaks = read_peak_table(table)
    assert peaks.names == ["Unknown_57", "Acetone_59", "Imprecise_83", "Toluene_93", "Wrong_111"]
    assert len(peaks) == 5 and np.all(np.diff(peaks.masses) > 0)
    assert read_peak_table(table, mode=2).names == ["NO_mode_only"]
    assert peaks.peaks[3].columns["sensitivity"] == "6.29"


def test_read_peak_table_takes_masses_from_formulas_and_notes_exceptions(table):
    peaks = read_peak_table(table)
    mass = dict(zip(peaks.names, peaks.masses))
    assert mass["Imprecise_83"] == pytest.approx(83.012756, abs=2e-6)  # formula, not the table's 83.013304
    assert mass["Wrong_111"] == 111.0440545  # formula is for another ion: table mass kept
    assert mass["Unknown_57"] == 56.934841  # formula unreadable: table mass kept
    notes = "\n".join(peaks.notes)
    assert "Imprecise_83" in notes and "+6.6 ppm" in notes
    assert "Wrong_111" in notes and "check this row" in notes
    assert "Unknown_57" in notes
    assert "Acetone_59" not in notes and "Toluene_93" not in notes


def test_with_ions_adds_only_what_is_missing(table):
    peaks = read_peak_table(table).with_ions(["H3[18O]+", "C3H7O+", "C6H4Cl3+"])
    assert peaks.names == ["H3[18O]+", "Unknown_57", "Acetone_59", "Imprecise_83", "Toluene_93", "Wrong_111", "C6H4Cl3+"]
    assert any("C3H7O+ not added" in note for note in peaks.notes)


def test_read_peak_table_notes_duplicates_and_refuses_other_files(tmp_path):
    lines = TABLE.splitlines()
    path = tmp_path / "twins.csv"
    path.write_text("\n".join(lines[:4] + ["1;Toluene_93;C7H9+;93.069877;93.0;93.1;1;M;N;1;1;none"]), encoding="latin1")
    notes = "\n".join(read_peak_table(path).notes)
    assert "more than once" in notes and "same m/z" in notes
    other = tmp_path / "other.csv"
    other.write_text("a;b;c\n1;2;3\n")
    with pytest.raises(ValueError):
        read_peak_table(other)
