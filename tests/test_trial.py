"""Trying a change to the peak list: the trial table, the trial settings, the trial run and what it changed.

The processed file of conftest has an ion that the table has switched off (butanone, m/z 73) and a
listed peak that is not there (m/z 121): the two changes one would want to try.
"""
import hashlib

import numpy as np
import pytest
from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE

from fairtof.peaklist import ion_mass, read_peak_table
from fairtof.results import Result
from fairtof.trial import (CHANGES_NAME, SETTINGS_NAME, TABLE_NAME, Change, apply_changes, effect, find_nearby, new_trial_folder,
                           proposals, run_trial, settings_changed, write_trial)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "table.csv"
    path.write_bytes(("a line before the header;;\n" + RESULT_TABLE).encode("latin1"))
    return path


# ── What can be proposed ─────────────────────────────────────────────

def test_suggestions_for_unexplained_signal_become_proposals():
    text = "switched off in the table: C7H7O2_123, Other_123; isotope peak of Toluene_93; C3H7O5+ (-9 ppm), C10H3+ (+57 ppm)"
    assert proposals(text, "45.7 cps at 123.0299") == [
        Change("switch on", "C7H7O2_123", "45.7 cps at 123.0299"), Change("switch on", "Other_123", "45.7 cps at 123.0299"),
        Change("add", "C3H7O5+", "45.7 cps at 123.0299 (-9 ppm)"), Change("add", "C10H3+", "45.7 cps at 123.0299 (+57 ppm)")]
    # as the result file writes two rows at one place: the words before each of them
    assert proposals("switched off in the table: A_62, switched off in the table: B_62; isotope peak of X, isotope peak of Y") == [
        Change("switch on", "A_62"), Change("switch on", "B_62")]
    assert proposals("isotope peak of Acetaldehyde_45") == [] and proposals("") == []
    assert proposals("CH4NO+ (-46 ppm)") == [Change("add", "CH4NO+", "(-46 ppm)")]
    assert str(Change("switch off", "Absent_121")) == "switch off Absent_121"
    with pytest.raises(ValueError, match="unknown change"):
        Change("delete", "Absent_121")
    with pytest.raises(ValueError, match="needs the name or formula"):
        Change("add", " ")


def test_what_the_result_file_suggests_is_understood(result_file):
    result = Result.open(result_file)
    place = min(result.unexplained, key=lambda u: abs(u["mass"] - ion_mass("C4H9O+")))
    assert Change("switch on", "Butanone_73") in proposals(place["suggestions"])


# ── The trial table ──────────────────────────────────────────────────

def test_only_the_cells_concerned_change_and_new_rows_come_last(table, tmp_path):
    before = table.read_bytes().decode("latin1").splitlines(keepends=True)
    notes = apply_changes(table, [Change("switch on", "Butanone_73"), Change("switch off", "Absent_121"),
                                  Change("add", "C2H7O+")], tmp_path / "trial.csv")
    after = (tmp_path / "trial.csv").read_bytes().decode("latin1").splitlines(keepends=True)
    different = [k for k, (old, new) in enumerate(zip(before, after)) if old != new]
    assert [before[k].split(";")[1] for k in different] == ["Absent_121", "Butanone_73"]
    assert [(before[k][0], after[k][0]) for k in different] == [("1", "0"), ("0", "1")]
    assert all(before[k][1:] == after[k][1:] for k in different) and len(after) == len(before) + 1
    assert after[-1] == f"1;C2H7O_47;C2H7O+;{ion_mass('C2H7O+'):.6f};;;;;;;;added in a trial with fairtof\n"
    assert [note.split(": ", 1)[1] for note in notes] == [
        "line 12 of the table", "line 11 of the table", f"new row C2H7O_47 at m/z {ion_mass('C2H7O+'):.5f}"]
    names = read_peak_table(tmp_path / "trial.csv").names                # and the reader takes it as meant
    assert "Butanone_73" in names and "C2H7O_47" in names and "Absent_121" not in names
    assert "Butanone_73" not in read_peak_table(table).names            # the table itself is as it was


def test_adding_an_ion_the_table_knows_switches_its_row_on_and_a_fitted_one_is_left_alone(table, tmp_path):
    notes = apply_changes(table, [Change("add", "C4H9O+"), Change("add", "C3H7O+"), Change("add", "C2H7O+"),
                                  Change("add", "C2H7O+"), Change("switch on", "Acetone_59")], tmp_path / "trial.csv")
    assert "row Butanone_73 of the table switched on" in notes[0]
    assert "nothing to do, the ion is fitted already (Acetone_59)" in notes[1]
    assert "new row C2H7O_47" in notes[2] and "nothing to do, the ion is fitted already" in notes[3]
    assert "nothing to do, it is switched on already" in notes[4]
    trial = read_peak_table(tmp_path / "trial.csv")
    assert trial.names.count("C2H7O_47") == 1 and "Butanone_73" in trial.names and len(trial) == len(read_peak_table(table)) + 2


def test_a_change_made_and_taken_back_leaves_the_table_as_it_was(table, tmp_path):
    apply_changes(table, [Change("switch off", "Acetone_59"), Change("switch on", "Acetone_59")], tmp_path / "trial.csv")
    assert (tmp_path / "trial.csv").read_bytes() == table.read_bytes()


def test_line_ends_and_a_missing_last_line_end_are_kept(tmp_path):
    table = tmp_path / "windows.csv"
    table.write_bytes(RESULT_TABLE.rstrip("\n").replace("\n", "\r\n").encode("latin1"))
    apply_changes(table, [Change("add", "C2H7O+"), Change("switch on", "Butanone_73")], tmp_path / "trial.csv")
    raw = (tmp_path / "trial.csv").read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") == RESULT_TABLE.count("\n") + 1 and raw.endswith(b"with fairtof\r\n")
    assert b"\r\n1;Butanone_73;" in raw


def test_a_change_that_cannot_be_made_is_refused_and_nothing_is_written(table, tmp_path):
    target = tmp_path / "trial.csv"
    for change, message in [(Change("switch off", "NO+"), "ions named in the settings"),
                            (Change("switch on", "Nobody_99"), "no row called Nobody_99"),
                            (Change("add", "Xx2+"), "Xx")]:
        with pytest.raises(ValueError, match=message):
            apply_changes(table, [Change("switch on", "Butanone_73"), change], target)
        assert not target.exists()
    with pytest.raises(ValueError, match="never written over the peak table"):
        apply_changes(table, [Change("switch on", "Butanone_73")], table)
    headless = tmp_path / "headless.csv"
    headless.write_text("1;Acetone_59;C3H7O+;59.049141\n", encoding="latin1")
    with pytest.raises(ValueError, match="no header line"):
        apply_changes(headless, [Change("add", "C2H7O+")], target)


def test_a_table_for_another_reagent_ion_mode_is_switched_with_that_mode(table, tmp_path):
    apply_changes(table, [Change("switch on", "Butanone_73"), Change("add", "C2H7O+")], tmp_path / "trial.csv", mode=2)
    lines = (tmp_path / "trial.csv").read_text(encoding="latin1").splitlines()
    assert lines[11].startswith("2;Butanone_73;") and lines[-1].startswith("2;C2H7O_47;")
    assert read_peak_table(tmp_path / "trial.csv", mode=2).names == ["C2H7O_47", "Butanone_73"]


# ── Trial settings, trial run and its effect ─────────────────────────

@pytest.fixture(scope="module")
def tried(result_file):
    """The processed file of conftest and a trial on it: butanone switched on, the absent peak switched off."""
    source = result_file.parent.parent
    folder = new_trial_folder(result_file)
    changes = [Change("switch on", "Butanone_73", "unexplained signal"), Change("switch off", "Absent_121")]
    marks = {name: sha(source / name) for name in ("table.csv", "settings.toml")}
    settings, notes = write_trial(source / "settings.toml", changes, folder)
    trial = run_trial(source / "2024.01.01-00h00m00s.h5", settings)
    return {"source": source, "folder": folder, "settings": settings, "notes": notes, "marks": marks,
            "before": Result.open(result_file), "after": Result.open(trial)}


def test_the_trial_is_written_into_a_folder_of_its_own_and_the_originals_stay(tried, result_file):
    folder, source = tried["folder"], tried["source"]
    assert folder.parent == result_file.parent and folder.name.startswith("2024.01.01-00h00m00s.trial_")
    assert tried["settings"] == folder / SETTINGS_NAME
    following = new_trial_folder(result_file)                           # the next trial does not overwrite this one
    assert following != folder and not following.exists() and following.name.startswith("2024.01.01-00h00m00s.trial_")
    assert {name: sha(source / name) for name in tried["marks"]} == tried["marks"]
    assert tried["after"].path.parent == folder and tried["after"].attributes["peak_table"] == TABLE_NAME
    assert not list(folder.glob("fairtof_history_*.csv"))                # a trial is not part of the instrument's history
    assert not list(folder.glob("*.report.html"))
    text = (folder / CHANGES_NAME).read_text(encoding="utf-8")
    assert "peak table table.csv (sha256 " + tried["marks"]["table.csv"] in text
    assert "switch on Butanone_73   [unexplained signal]\n    -> line 11 of the table" in text
    assert "switch off Absent_121\n    -> line 10 of the table" in text


def test_the_trial_fits_what_was_switched_on_and_no_longer_what_was_switched_off(tried):
    before, after = tried["before"], tried["after"]
    assert set(after.names) - set(before.names) == {"Butanone_73"} and set(before.names) - set(after.names) == {"Absent_121"}
    expected = RESULT_IONS["C4H9O+"] / 30.0038
    assert after.mean_cps[after.index("Butanone_73")] == pytest.approx(expected, rel=0.05)
    same = [name for name in before.names if name in after.names and name != "Butanone_73"]
    assert np.allclose([after.mean_cps[after.index(n)] for n in same], [before.mean_cps[before.index(n)] for n in same],
                       rtol=0.02, atol=0.05)                              # the other ions are what they were


def test_the_effect_names_the_unit_masses_concerned_and_what_changed_there(tried):
    found = effect(tried["before"], tried["after"])
    assert [row["unit_mass"] for row in found["rows"]] == [73, 121]
    butanone, absent = found["rows"]
    assert butanone["added"].startswith("Butanone_73 (") and " cps" in butanone["added"] and butanone["added"].endswith(")") and butanone["removed"] == ""
    assert butanone["before"] > 0.9 and butanone["after"] < 0.05 and butanone["signal"] == pytest.approx(50.0, rel=0.1)
    assert absent["removed"].startswith("Absent_121 (") and absent["added"] == ""
    assert butanone["kept"] == "" and absent["kept"] == ""              # no other peak at these unit masses
    assert found["unexplained"][1] < found["unexplained"][0]
    assert all(0 <= share < 0.05 for share in found["not_reproduced"])
    assert effect(tried["before"], tried["before"])["rows"] == []


def test_the_effect_tells_what_a_new_neighbour_took_from_a_peak_that_stayed(result_file):
    """C8H13+ is switched off: the peak beside it at m/z 109 (cresol) stays and is named with both its numbers."""
    source = result_file.parent.parent
    settings, _ = write_trial(source / "settings.toml", [Change("switch off", "C8H13_109")], new_trial_folder(result_file))
    before, after = Result.open(result_file), Result.open(run_trial(source / "2024.01.01-00h00m00s.h5", settings))
    (row,) = effect(before, after)["rows"]
    cresol = (before.mean_cps[before.index("Cresol_109")], after.mean_cps[after.index("Cresol_109")])
    assert row["unit_mass"] == 109 and row["removed"].startswith("C8H13_109 (") and row["added"] == ""
    assert row["kept"] == f"Cresol_109: {cresol[0]:.3g} cps before, {cresol[1]:.3g} in the trial"
    assert row["after"] > row["before"] + 0.1                            # and the fit there is worse without it


def test_the_files_of_a_result_are_found_nearby_by_name_and_checksum(tried, result_file):
    before, source = tried["before"], tried["source"]
    raw = find_nearby(before.attributes["raw_file"], result_file.parent, before.attributes["raw_file_sha256"])
    assert raw == (source / "2024.01.01-00h00m00s.h5").resolve()
    assert find_nearby("settings.toml", result_file.parent) == (source / "settings.toml").resolve()
    assert find_nearby(TABLE_NAME, source) is None                       # two folders down: not looked for
    assert find_nearby(TABLE_NAME, result_file.parent) == (tried["folder"] / TABLE_NAME).resolve()
    assert find_nearby(before.attributes["raw_file"], result_file.parent, "0" * 64) is None  # same name, another file
    assert find_nearby("no_such_file.h5", result_file.parent) is None
    assert not settings_changed(before, source / "settings.toml")
    assert settings_changed(before, tried["settings"]) and settings_changed(before, source / "missing.toml")


def test_the_path_of_the_table_is_replaced_wherever_it_stands_in_its_section(tmp_path):
    (tmp_path / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    moved = RESULT_SETTINGS.replace('path = "table.csv"\nextra_ions = ["NO+"]', 'extra_ions = ["NO+"]  # [not a section]\n  path = "table.csv"')
    assert moved != RESULT_SETTINGS
    (tmp_path / "settings.toml").write_text(moved + '[output]\ndirectory = "results"\n', encoding="utf-8")
    settings, _ = write_trial(tmp_path / "settings.toml", [Change("add", "C2H7O+")], tmp_path / "trial")
    text = settings.read_text(encoding="utf-8")
    assert f'path = "{TABLE_NAME}"   # trial copy of table.csv' in text and 'path = "table.csv"' not in text
    assert text.count("path") == 1 and 'extra_ions = ["NO+"]  # [not a section]' in text
    with pytest.raises(ValueError, match="no changes to try"):
        write_trial(tmp_path / "settings.toml", [], tmp_path / "trial")


# ── In the viewer ────────────────────────────────────────────────────

@pytest.fixture
def viewer(result_file, monkeypatch):
    import os
    from types import SimpleNamespace

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer import window as module

    application = QApplication.instance() or QApplication([])
    said = []
    monkeypatch.setattr(module, "QMessageBox", SimpleNamespace(warning=lambda _, title, text: said.append(text)))
    window = module.Viewer(result_file)
    window.said, window.module = said, module
    yield window
    for other in window.trials:
        other.close()
    window.close()
    application.processEvents()


def test_changes_are_marked_at_a_unit_mass_and_listed(viewer):
    viewer.show_unit_mass(73)
    proposal = viewer.proposal_box.itemData(0)
    assert (proposal.action, proposal.what) == ("switch on", "Butanone_73") and "cps unexplained at 73.06" in proposal.reason
    viewer._mark_proposal()
    viewer._mark_proposal()                                            # marked twice: listed once
    assert viewer.marks == [proposal] and viewer.pages.item(6).text() == "Changes to try (1)"
    viewer.show_unit_mass(121)
    assert viewer.proposal_box.itemData(0) is None and viewer.proposal_box.itemText(0) == "no proposal at this unit mass"
    viewer._mark_proposal()                                            # nothing proposed, nothing typed: nothing marked
    viewer._mark_off()                                                 # no peak selected
    assert len(viewer.marks) == 1 and "Select a peak" in viewer.statusBar().currentMessage()
    viewer.unit_peak_table.selectRow(0)
    viewer._mark_off()
    assert viewer.marks[1] == Change("switch off", "Absent_121", "marked at m/z 121")
    viewer.own_formula.setText("not a formula")
    viewer._mark_proposal()
    assert len(viewer.marks) == 2 and "cannot be read as the formula of an ion" in viewer.said[0]
    viewer.own_formula.setText("C2H7O+")
    viewer._mark_proposal()
    assert viewer.marks[2].action == "add" and viewer.marks[2].what == "C2H7O+" and viewer.own_formula.text() == ""
    table = viewer.marks_table
    assert [[table.item(r, c).text() for c in range(3)] for r in range(3)] == [
        ["1", "switch on", "Butanone_73"], ["2", "switch off", "Absent_121"], ["3", "add", "C2H7O+"]]
    table.selectRow(1)
    viewer._unmark()
    assert [str(change) for change in viewer.marks] == ["switch on Butanone_73", "add C2H7O+"]
    viewer.clear_marks()
    assert viewer.marks == [] and table.rowCount() == 0 and viewer.pages.item(6).text() == "Changes to try"


def test_a_trial_run_from_the_window_opens_its_outcome_and_leaves_the_table_alone(viewer, result_file):
    source = result_file.parent.parent
    before = sha(source / "table.csv")
    assert viewer.run_trial() is None and "Nothing is marked" in viewer.statusBar().currentMessage()
    viewer.mark(Change("switch on", "Butanone_73"))
    viewer.mark(Change("switch off", "Absent_121"))
    second = viewer.run_trial()
    assert second is not None and second is not viewer and "TRIAL" in second.windowTitle() and second.isVisible()
    assert "Butanone_73" in second.result.names and "Butanone_73" not in viewer.result.names
    assert second.result.path.parent.name.startswith("2024.01.01-00h00m00s.trial_") and sha(source / "table.csv") == before
    rows = viewer.effect_table
    assert [rows.item(r, 0).text() for r in range(rows.rowCount())] == ["73", "121"]
    assert rows.item(0, 4).text().startswith("Butanone_73 (") and rows.item(1, 5).text().startswith("Absent_121 (")
    text = viewer.trial_label.text()
    assert "The peak table is unchanged" in text and "switch on Butanone_73: line 11 of the table" in text and "Note:" not in text
    assert len(viewer.marks) == 2 and not viewer.said                   # the marks stay, to go on from
    rows.cellDoubleClicked.emit(0, 0)
    assert viewer.unit_mass == 73 and viewer.stack.currentIndex() == 3


def test_a_trial_that_cannot_be_run_says_why_and_a_new_file_starts_a_new_list(viewer, result_file, monkeypatch):
    from types import SimpleNamespace

    viewer.mark(Change("switch off", "NO+"))                           # an ion of the settings, not a row of the table
    folders = len(list(result_file.parent.glob("*.trial_*")))
    assert viewer.run_trial() is None
    assert "The trial could not be run" in viewer.said[0] and "ions named in the settings" in viewer.said[0]
    assert len(list(result_file.parent.glob("*.trial_*"))) == folders   # nothing was written
    # the files of the result are not found nearby and the question for them is closed without an answer
    monkeypatch.setattr(viewer.module.trial, "find_nearby", lambda *_, **__: None)
    asked = []
    monkeypatch.setattr(viewer.module, "QFileDialog",
                        SimpleNamespace(getOpenFileName=lambda _, title, *__: (asked.append(title), ("", ""))[1]))
    assert viewer.run_trial() is None and len(asked) == 1 and "settings.toml" in asked[0] and len(viewer.said) == 1
    viewer.load(result_file)
    assert viewer.marks == [] and viewer.trial_label.text() == "No trial run yet."
