"""The library of known ions: reading the files, looking a mass up, and its use for left-over signal."""
import csv

import netCDF4
import numpy as np
import pytest

from fairtof import trial
from fairtof.config import load_config
from fairtof.library import Library, read_library
from fairtof.peaklist import ion_mass
from fairtof.process import process_file

HEADER = "def\tfit\tion\tx0\ttag\tsumFormula\tx_Lo\tx_Hi\tcharge\n"
STRONG = ["H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Water_21;H3[18O]+;21.022086;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Standard_181;C6H4Cl3+;180.937310;0;0;1;M;N;1;1;none
0;Standard_183;C6H4Cl2[37Cl]+;182.934360;0;0;1;M;N;1;1;none
1;No_formula_150;unknown;150.1;0;0;1;M;N;1;1;none
0;Wrong_mass_110;C7H9O+;110.1;0;0;1;M;N;1;1;none
"""
SETTINGS = '[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\n'


def tofware(path, rows):
    path.write_text(HEADER + "".join("\t".join(row) + "\n" for row in rows), encoding="latin1")
    return path


def row(ion, mass, formula, charge="1"):
    return ["1", "1", ion, mass, "", formula, "", "", charge]


# ── Reading ──────────────────────────────────────────────────────────────────

def test_a_tofware_list_gives_the_identified_ions_with_the_mass_of_their_formula(tmp_path):
    library = read_library(tofware(tmp_path / "list.txt", [
        row("C7H8+", "92.062052", "C7H8"),
        row("<unknown0004>", "27.021894", ""),                         # nobody knows what it is: no entry, no note
        row("H3O(H2O)2+", "55.038971", "H7O3"),                        # the name has brackets, the sum formula has not
        row("NiH3O2+", "92.948098", "H3O2Ni"),
        row("C2H6S+", "63.1478", "C2H6S"),                             # a slip in the mass
        row("XeH+", "132.9", "HXe"),                                   # an element the code has no mass for
        row("C3H4", "40.030752", "C3H4"),                              # no sign in the name: the charge column says +
        row("C2H4O", "44.025666", "C2H4O", charge=""),                 # no sign anywhere
    ]))
    assert library.formulas == ("C3H4+", "H7O3+", "C7H8+", "H3O2Ni+")  # in order of mass
    assert library.masses == pytest.approx([40.030752, 55.038971, 92.062052, 92.948098], abs=2e-6)
    assert library.masses[2] == ion_mass("C7H8+")                      # computed, not copied from the file
    assert len(library) == 4 and library.sources == (("list.txt",),) * 4
    assert len(library.notes) == 3
    assert "line 6" in library.notes[0] and "C2H6S+" in library.notes[0] and "63.1478" in library.notes[0]
    assert "XeH+" in library.notes[1] and "Xe" in library.notes[1]
    assert "C2H4O" in library.notes[2] and "charge" in library.notes[2]


def test_a_negative_ion_gets_the_mass_of_an_anion(tmp_path):
    library = read_library(tofware(tmp_path / "list.txt", [row("NO3-", "61.988366", "NO3", charge="-1"),
                                                           row("HSO4", "96.960103", "HSO4", charge="-1")]))
    assert library.formulas == ("NO3-", "HSO4-")
    assert library.masses[0] == pytest.approx(61.988366, abs=2e-6)


def test_the_mass_tolerance_of_a_row_is_five_ppm(tmp_path):
    exact = ion_mass("C7H8+")
    rows = [row("C7H8+", f"{exact * (1 + 4e-6):.7f}", "C7H8"), row("C7H9+", f"{ion_mass('C7H9+') * (1 - 6e-6):.7f}", "C7H9")]
    library = read_library(tofware(tmp_path / "list.txt", rows))
    assert library.formulas == ("C7H8+",) and len(library.notes) == 1
    assert len(read_library(tmp_path / "list.txt", max_ppm=10.0)) == 2


def test_several_files_make_one_library_and_an_ion_in_two_of_them_counts_once(tmp_path):
    first = tofware(tmp_path / "a.txt", [row("C7H8+", "92.062052", "C7H8"), row("C2H5NOH+", "60.044390", "C2H6NO")])
    second = tofware(tmp_path / "b.txt", [row("C2H6NO+", "60.044390", "C2H6NO"), row("C3H7O+", "59.049141", "C3H7O"),
                                          row("C2H6NO+", "60.044390", "C2H6NO")])
    library = read_library([first, second])
    assert library.formulas == ("C3H7O+", "C2H6NO+", "C7H8+")
    assert library.sources == (("b.txt",), ("a.txt", "b.txt"), ("a.txt",))
    assert library.files == (first, second)
    assert read_library([second, first]).sources[1] == ("b.txt", "a.txt")


def test_a_peak_table_is_a_library_of_all_its_rows_switched_on_or_off(tmp_path):
    (tmp_path / "table.csv").write_text(TABLE, encoding="latin1")
    library = read_library(str(tmp_path / "table.csv"))
    assert library.formulas == ("H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+")
    assert len(library.notes) == 2                                     # the row without a formula, the row with a wrong mass
    assert any("No_formula_150" in note for note in library.notes) and any("Wrong_mass_110" in note for note in library.notes)


def test_a_file_that_is_neither_kind_is_refused(tmp_path):
    (tmp_path / "other.txt").write_text("mass;name\n59.049;acetone\n", encoding="latin1")
    with pytest.raises(ValueError, match="neither a Tofware peak list"):
        read_library(tmp_path / "other.txt")
    (tmp_path / "empty.txt").write_text("", encoding="latin1")
    with pytest.raises(ValueError, match="neither a Tofware peak list"):
        read_library(tmp_path / "empty.txt")


def test_a_list_without_ions_is_an_empty_library(tmp_path):
    library = read_library(tofware(tmp_path / "list.txt", []))
    assert len(library) == 0 and library.near(59.0, 1.0) == []


# ── Looking up ───────────────────────────────────────────────────────────────

def test_near_returns_the_ions_within_the_tolerance_closest_first():
    library = Library(("A+", "B+", "C+", "D+"), np.array([59.000, 59.040, 59.050, 59.100]), ((),) * 4)
    found = library.near(59.046, 0.02)
    assert [item[0] for item in found] == ["C+", "B+"]
    assert found[0][1] == 59.050 and found[0][2] == pytest.approx((59.050 / 59.046 - 1) * 1e6)
    assert found[1][2] < 0                                             # the sign: library ion minus the place
    assert library.near(59.046, 0.003) == []
    assert [item[0] for item in library.near(59.045, 0.0051)] == ["B+", "C+"]  # equally far: in order of mass
    assert library.near(59.045, 0.0049) == []
    assert [item[0] for item in library.near(10.0, 100.0)] == ["A+", "B+", "C+", "D+"]


@pytest.mark.parametrize("ion, listed", [
    ("K+", 38.963158), ("Ni+", 57.934794), ("Cu+", 62.929049), ("Zn+", 63.928593), ("H3O3Cr+", 102.948177),
    ("H3O4Mo+", 164.907990), ("H4OAl+", 47.007205), ("C5H20O2Ca3+", 232.033554), ("NOTi+", 77.945382),
    ("H4O2Mn+", 90.958625), ("H3OCo+", 77.951035)])
def test_metal_ions_have_the_masses_that_published_peak_lists_give(ion, listed):
    assert ion_mass(ion) == pytest.approx(listed, abs=1.5e-6)


# ── In the settings and in a run ─────────────────────────────────────────────

@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("library")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    tofware(folder / "known.txt", [row("C7H8+", "92.062052", "C7H8"), row("C2H7S+", "63.026312", "C2H7S")])
    write_raw_file(folder / "raw.h5", [(ion_mass(ion), 40000.0) for ion in STRONG]
                   + [(ion_mass("C7H8+"), 5000.0), (ion_mass("C2H7S+"), 5000.0), (ion_mass("C4H9O+"), 5000.0)])
    return folder


def write_settings(folder, line, name):
    path = folder / name
    path.write_text(SETTINGS.replace("[calibration]", line + "\n[calibration]"), encoding="utf-8")
    return path


def test_the_setting_takes_one_path_or_several_from_the_folder_of_the_settings(folder):
    assert load_config(write_settings(folder, "", "none.toml")).library == ()
    assert load_config(write_settings(folder, 'library = "known.txt"', "one.toml")).library == (folder / "known.txt",)
    both = load_config(write_settings(folder, 'library = ["known.txt", "table.csv"]', "two.toml")).library
    assert both == (folder / "known.txt", folder / "table.csv")
    absolute = str(folder / "known.txt").replace("\\", "/")
    assert load_config(write_settings(folder, f'library = ["{absolute}"]', "abs.toml")).library == (folder / "known.txt",)


@pytest.mark.parametrize("line, message", [
    ('library = "missing.txt"', "ion library not found"),
    ("library = 3", "must be the path of a file"),
    ('library = ["known.txt", 3]', "must be the path of a file"),
    ('library = [""]', "must be the path of a file"),
])
def test_a_wrong_library_setting_is_refused_with_the_reason(folder, line, message):
    with pytest.raises(ValueError, match=message):
        load_config(write_settings(folder, line, "wrong.toml"))


def test_left_over_signal_is_named_from_the_library_first(folder, tmp_path):
    def suggestions(settings, out):
        done = process_file(folder / "raw.h5", load_config(settings), out)
        with netCDF4.Dataset(done.result) as data:
            masses, text = np.asarray(data["unexplained_mass"][:]), list(data["unexplained_suggestions"][:])
            attributes = set(data.ncattrs())
            library = data.ion_library if "ion_library" in attributes else None
        with open(done.review_files[0], newline="") as stream:
            table = list(csv.DictReader(stream))

        def at(ion):
            k = int(np.argmin(np.abs(masses - ion_mass(ion))))
            assert abs(masses[k] - ion_mass(ion)) < 0.006    # the search goes in steps of a quarter peak width
            return text[k], table[k]["candidate_formulas_ppm"]
        return at, library

    at, library = suggestions(write_settings(folder, 'library = "known.txt"', "with.toml"), tmp_path / "with")
    assert library.startswith("known.txt (sha256 ") and len(library) == len("known.txt (sha256 )") + 64
    toluene, in_csv = at("C7H8+")                                      # a radical cation: only the library knows it
    assert toluene.startswith("C7H8+ (") and " ppm, library)" in toluene.split("),")[0] + ")"
    assert in_csv.startswith("C7H8+ (") and ", library)" in in_csv
    assert "C2H7S+" in at("C2H7S+")[0] and "library" in at("C2H7S+")[0]   # sulfur: not among the made-up formulas
    butanal = at("C4H9O+")[0]                                          # not in the library: a made-up formula, not marked
    assert "C4H9O+" in butanal and "library" not in butanal
    assert toluene.count("library") == 1                               # formulas made up for the same place are not marked

    at, library = suggestions(write_settings(folder, "", "without.toml"), tmp_path / "without")
    assert library is None
    assert "C7H8+" not in at("C7H8+")[0] and "C2H7S+" not in at("C2H7S+")[0]
    assert at("C4H9O+")[0] == butanal                                  # nothing else changes


def test_an_ion_in_the_library_and_among_the_made_up_formulas_is_named_once(folder, tmp_path):
    tofware(folder / "butanal.txt", [row("C4H9O+", "73.064791", "C4H9O")])
    done = process_file(folder / "raw.h5", load_config(write_settings(folder, 'library = "butanal.txt"', "once.toml")), tmp_path)
    with netCDF4.Dataset(done.result) as data:
        k = int(np.argmin(np.abs(np.asarray(data["unexplained_mass"][:]) - ion_mass("C4H9O+"))))
        text = data["unexplained_suggestions"][k]
    assert text.count("C4H9O+") == 1 and text.startswith("C4H9O+ (") and "library" in text.split(")")[0]


def test_beside_a_fitted_peak_the_library_is_searched_towards_that_peak_only(folder, tmp_path, write_raw_file):
    # an unlisted ion 0.55 peak widths above acetaldehyde; its residue lies at about 0.8 widths
    second = ion_mass("C2H5O+") * (1 + 0.55 / 2200)
    write_raw_file(folder / "beside.h5", [(ion_mass(ion), 40000.0) for ion in STRONG] + [(second, 20000.0)])
    tofware(folder / "sides.txt", [row("CH5N2+", "45.044724", "CH5N2"), row("C2H7N+", "45.057849", "C2H7N")])
    done = process_file(folder / "beside.h5", load_config(write_settings(folder, 'library = "sides.txt"', "sides.toml")), tmp_path)
    with netCDF4.Dataset(done.result) as data:
        k = int(np.argmax(np.asarray(data["unexplained_cps"][:])))
        place, text = float(data["unexplained_mass"][k]), data["unexplained_suggestions"][k]
    width = 45.03 / 2200
    assert 0.7 * width < place - ion_mass("C2H5O+") < 0.9 * width
    assert (place - ion_mass("CH5N2+")) > 0.2 * width                   # further than the usual reach, on the near side: named
    assert "CH5N2+ (-" in text and "library" in text
    assert (ion_mass("C2H7N+") - place) > 0.2 * width and "C2H7N+" not in text   # as far on the other side: not named


def test_proposals_read_a_library_ion_and_say_where_it_is_from():
    found = trial.proposals("isotope peak of X; C7H8+ (+1 ppm, library), C3H10NO2+ (+93 ppm)", "31 cps at 92.062")
    assert [(c.action, c.what) for c in found] == [("add", "C7H8+"), ("add", "C3H10NO2+")]
    assert found[0].reason == "31 cps at 92.062 (+1 ppm, library)" and found[1].reason == "31 cps at 92.062 (+93 ppm)"
