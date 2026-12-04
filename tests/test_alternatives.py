"""What else a peak could be, and who answers for the data: both are written into every result file."""
import csv
import shutil

import numpy as np
import pytest

from fairtof.config import METADATA_SETTINGS, load_config
from fairtof.library import Library, alternatives_text
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result

MASSES = np.array([92.0495, 92.062052, 92.0626, 92.09])
LIBRARY = Library(("A+", "C7H8+", "B+", "C+"), MASSES, ((), (), (), ()))


def test_library_ions_within_one_peak_width_are_named_closest_first():
    found = LIBRARY.alternatives(92.062052, 0.02)
    assert [formula for formula, _ in found] == ["B+", "A+"]             # the ion itself and C+ (too far) are not named
    assert found[0][1] == pytest.approx((92.0626 / 92.062052 - 1) * 1e6) and found[1][1] < 0
    assert LIBRARY.alternatives(92.062052, 0.0004) == ()
    assert alternatives_text(found) == "B+ (+6 ppm), A+ (-136 ppm)" and alternatives_text(()) == ""


def test_an_ion_with_a_peak_of_its_own_is_no_alternative():
    assert [f for f, _ in LIBRARY.alternatives(92.062052, 0.02, fitted=[92.0495, 150.0])] == ["B+"]
    assert LIBRARY.alternatives(92.062052, 0.02, fitted=[92.0495, 92.0626]) == ()
    assert [f for f, _ in LIBRARY.alternatives(92.0623, 0.02)] == ["C7H8+", "B+", "A+"]   # a peak that is not the library ion itself


@pytest.fixture(scope="module")
def with_library(result_file, tmp_path_factory):
    """The test file processed with an ion library and with a contact named."""
    source, folder = result_file.parent.parent, tmp_path_factory.mktemp("alternatives")
    shutil.copy(source / "table.csv", folder / "table.csv")
    (folder / "known.txt").write_text(
        "ion\tx0\tsumFormula\tcharge\nC6H5O2+\t109.028406\tC6H5O2\t1\nC8H13+\t109.101177\tC8H13\t1\n", encoding="latin1")
    text = (source / "settings.toml").read_text(encoding="utf-8").replace('path = "table.csv"', 'path = "table.csv"\nlibrary = "known.txt"')
    text += ('[metadata]\npi = "A. Person"\ncontact = "group@institute.example"\ninstitution = "Institute"\nstation = "Chamber"\n'
             'project = "Campaign"\ndata_licence = "CC-BY-4.0"\ncomment = "test"\n')
    (folder / "settings.toml").write_text(text, encoding="utf-8")
    done = process_file(source / "2024.01.01-00h00m00s.h5", load_config(folder / "settings.toml"), folder / "out")
    return done, Result.open(done.result)


def test_the_result_names_for_each_peak_what_else_it_could_be(with_library, result_file):
    done, result = with_library
    width = result.fwhm(109.06)
    assert abs(ion_mass("C6H5O2+") - ion_mass("C7H9O+")) < width         # the premise: the two cannot be told apart
    k = result.index("Cresol_109")
    assert result.library_used and result.alternatives[k].startswith("C6H5O2+ (-")
    assert result.group("Cresol_109") == "C7H9O+ or C6H5O2+"
    assert result.alternatives[result.index("C8H13_109")] == ""          # the library ion there is the fitted peak itself
    assert result.group("C8H13_109") == "C8H13+"
    told = dict(result.describe("Cresol_109"))["Which ion"]
    assert told.startswith("C7H9O+ or C6H5O2+: the ion library knows these within one peak width")
    assert dict(result.describe("C8H13_109"))["Which ion"] == "the only ion of the library within one peak width"
    with open(done.review_files[1], newline="", encoding="utf-8") as stream:
        rows = {row["name"]: row for row in csv.DictReader(stream)}
    assert rows["Cresol_109"]["library_ions_within_one_peak_width"].startswith("C6H5O2+ (-")
    assert rows["C8H13_109"]["library_ions_within_one_peak_width"] == ""
    plain = Result.open(result_file)                                     # without a library nothing is claimed
    assert not plain.library_used and "Which ion" not in dict(plain.describe("Cresol_109")) and set(plain.alternatives) == {""}
    assert plain.group("Cresol_109") == "C7H9O+"
    assert "library_ions" not in (result_file.parent / result_file.name.replace(".nc", ".peak_checks.csv")).read_text(encoding="utf-8")


def test_who_answers_for_the_data_is_written_under_standard_names(with_library, result_file):
    _, result = with_library
    a = result.attributes
    assert (a["creator_name"], a["creator_email"], a["institution"], a["station"], a["project"], a["license"], a["comment"]) == (
        "A. Person", "group@institute.example", "Institute", "Chamber", "Campaign", "CC-BY-4.0", "test")
    assert a["Conventions"] == "CF-1.8, ACDD-1.3" and a["software_license"] == "GPL-3.0-or-later"
    assert a["time_coverage_start"] == str(result.time[0])[:19] + "Z" and a["time_coverage_end"] == str(result.time[-1])[:19] + "Z"
    plain = Result.open(result_file).attributes                          # what the settings do not say is not written
    assert not {attribute for attribute, _ in METADATA_SETTINGS.values()} & set(plain) and "time_coverage_start" in plain


def test_settings_of_the_metadata_are_checked(with_library, tmp_path):
    folder = with_library[0].result.parent.parent
    for name in ("table.csv", "known.txt"):
        shutil.copy(folder / name, tmp_path / name)
    text = (folder / "settings.toml").read_text(encoding="utf-8")
    assert load_config(folder / "settings.toml").metadata["pi"] == "A. Person"
    for wrong, message in (('pi = "A. Person"', "pi = 3"), ('station = "Chamber"', 'station = " "')):
        (tmp_path / "settings.toml").write_text(text.replace(wrong, message), encoding="utf-8")
        with pytest.raises(ValueError, match=r"in \[metadata\] must be text"):
            load_config(tmp_path / "settings.toml")
    (tmp_path / "settings.toml").write_text(text.replace("comment =", "orcid ="), encoding="utf-8")
    with pytest.raises(ValueError, match=r"unknown setting\(s\) \['orcid'\] in \[metadata\]"):
        load_config(tmp_path / "settings.toml")


def test_the_windows_name_the_contact(with_library, result_file):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer.before import BeforeRun
    from fairtof.viewer.window import Viewer

    application = QApplication.instance() or QApplication([])
    done, _ = with_library
    viewer = Viewer(done.result)
    assert "contact: A. Person, group@institute.example, Institute" in viewer.file_label.text()
    viewer.load(result_file)
    assert "contact:" not in viewer.file_label.text()
    before = BeforeRun(done.result.parent.parent / "settings.toml")
    assert "Contact: A. Person." in before.summary.text()
    before.load_settings(result_file.parent.parent / "settings.toml")
    assert "No contact person is named (settings: [metadata] pi, contact)." in before.summary.text()
    for window in (viewer, before):
        window.close()
    application.processEvents()
