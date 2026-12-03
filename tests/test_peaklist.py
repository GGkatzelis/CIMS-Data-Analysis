import numpy as np
import pytest

from fairtof.peaklist import Peak, PeakList, ion_mass, isotope_peaks, read_peak_table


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


def test_isotope_peaks_of_trichlorobenzene():
    peaks = dict((round(mass, 3), ratio) for mass, ratio in isotope_peaks("C6H4Cl3+", threshold=1e-3))
    r = 0.2424 / 0.7576
    assert peaks[182.934] == pytest.approx(3 * r, rel=1e-6)
    assert peaks[184.931] == pytest.approx(3 * r * r, rel=1e-6)
    assert peaks[186.928] == pytest.approx(r**3, rel=1e-6)
    assert peaks[181.941] == pytest.approx(6 * 0.0107 / 0.9893, rel=1e-6)  # one 13C
    assert peaks[183.938] == pytest.approx(3 * r * 6 * 0.0107 / 0.9893, rel=1e-6)  # one 37Cl and one 13C
    assert all(mass > 180.94 for mass in peaks)


def test_isotope_peaks_small_ions_and_threshold():
    acetaldehyde = isotope_peaks("C2H5O+", threshold=1e-3)
    assert [round(m, 4) for m, _ in acetaldehyde] == [46.0368, 47.0377]  # 13C and 18O
    assert acetaldehyde[0][1] == pytest.approx(2 * 0.0107 / 0.9893, rel=1e-6)
    assert len(isotope_peaks("C2H5O+", threshold=1e-4)) > 2  # now also 2H and 17O
    assert isotope_peaks("I-") == []
    assert isotope_peaks("C6H4[35Cl]3+", 1e-3) == isotope_peaks("C6H4Cl3+", 1e-3)  # lightest isotope written out
    labelled = dict((round(m, 3), r) for m, r in isotope_peaks("C6H4Cl2[37Cl]+", 1e-3))
    assert labelled[184.931] == pytest.approx(0.2424 / 0.7576, rel=1e-6)  # ratio of two 37Cl to one
    assert labelled[183.938] == pytest.approx(6 * 0.0107 / 0.9893, rel=1e-6) and min(labelled) > 182.94
    assert [round(m, 3) for m, _ in isotope_peaks("H3[18O]+", 1e-4)] == [22.028]  # one 2H more
    total = 1.0 + sum(ratio for _, ratio in isotope_peaks("C10H17+", threshold=1e-9))
    assert 1.0 / total == pytest.approx(0.9893**10 * 0.999885**17, rel=1e-6)  # share of the main peak


def test_peak_list_leaves_out_isotope_peaks_that_are_listed():
    listed = PeakList((Peak("TCB_181", "C6H4Cl3+", ion_mass("C6H4Cl3+")),
                       Peak("TCB_183", "C6H4Cl2[37Cl]+", ion_mass("C6H4Cl2[37Cl]+")),
                       Peak("no formula", "", 100.0), Peak("formula of another ion", "C6H7O+", 111.044)))
    first, second, third, fourth = listed.isotope_peaks(threshold=1e-3)
    assert fourth == []
    assert not any(abs(mass - 182.934) < 0.001 for mass, _ in first)
    assert any(abs(mass - 184.931) < 0.001 for mass, _ in first)
    assert any(abs(mass - 183.938) < 0.001 for mass, _ in first)  # 13C peak of the listed 183, carried by 181
    assert second == [] and third == []


def test_listed_isotope_peaks_are_tied_to_the_lightest_listed_peak_of_the_ion():
    formulas = ["C3H5+", "[13C]C2H5+", "C6H4Cl3+", "C6H4Cl2[37Cl]+", "[54Fe]+", "[56Fe]+", "H3[18O]+"]
    peaks = PeakList(tuple(sorted((Peak(f, f, ion_mass(f)) for f in formulas), key=lambda p: p.mass)))
    names = peaks.names
    tied = dict(zip(names, peaks.tied_isotopes(keep_free=[ion_mass("C6H4Cl2[37Cl]+")])))
    main, ratio = tied["[13C]C2H5+"]
    assert names[main] == "C3H5+" and ratio == pytest.approx(3 * 0.010816, rel=0.01)
    assert tied["C6H4Cl2[37Cl]+"] is None  # kept free on request
    assert tied["[56Fe]+"] is None  # more abundant than the lightest isotope: not tied to it
    assert tied["H3[18O]+"] is None and tied["C3H5+"] is None
    # A tied peak is no longer "listed on its own": its main peak carries it as an isotope peak.
    plain = dict(zip(names, peaks.isotope_peaks()))
    with_tied = dict(zip(names, peaks.isotope_peaks(tied=peaks.tied_isotopes())))
    at_13c = ion_mass("[13C]C2H5+")
    assert not any(abs(mass - at_13c) < 1e-4 for mass, _ in plain["C3H5+"])
    assert any(abs(mass - at_13c) < 1e-4 for mass, _ in with_tied["C3H5+"])
