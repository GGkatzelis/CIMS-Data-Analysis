"""The window before a run: the limits it shows are those of the settings, and a run uses only what was saved.

Also `config.with_limits`, which writes limits into the text of a settings file.
"""
import os
import runpy
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

from fairtof.config import LIMIT_SETTINGS, load_config, with_limits

N_LIMITS = sum(len(settings) for settings in LIMIT_SETTINGS.values())
TEXT = """[instrument]
name = "x"   # checks = 3 in a comment is no setting
[review]
# significance = 9
significance = 6 # how sure
  detection=3

[fit]
half_window = 4.0
"""


# ── Limits written into a settings text ──────────────────────────────────────

def test_a_limit_the_text_has_keeps_its_line_and_comment():
    out = with_limits(TEXT, {"review": {"significance": 4.5, "detection": 2.0}})
    assert "significance = 4.5 # how sure\n" in out and "  detection=2\n" in out
    assert "# significance = 9\n" in out                               # a line that is commented out is left alone
    changed = [(a, b) for a, b in zip(TEXT.splitlines(), out.splitlines()) if a != b]
    assert len(changed) == 2 and len(out.splitlines()) == len(TEXT.splitlines())


def test_a_limit_the_text_lacks_is_added_to_its_section_with_its_meaning():
    out = with_limits(TEXT, {"review": {"max_inflation": 3.0}, "checks": {"noise_low": 0.7}, "extend": {"max_rounds": 2}})
    lines = out.splitlines()
    at = lines.index("  detection=3")
    assert lines[at + 1] == f"max_inflation = 3    # {LIMIT_SETTINGS['review']['max_inflation'][1]}"
    assert lines.index("[fit]") > at + 1                               # inside [review], before the next section
    assert lines[-6:] == ["", "[checks]", f"noise_low = 0.7    # {LIMIT_SETTINGS['checks']['noise_low'][1]}",
                          "", "[extend]", f"max_rounds = 2    # {LIMIT_SETTINGS['extend']['max_rounds'][1]}"]
    data = tomllib.loads(out)
    assert data["extend"]["max_rounds"] == 2 and isinstance(data["extend"]["max_rounds"], int)
    assert data["fit"] == {"half_window": 4.0} and data["instrument"] == {"name": "x"}


def test_nothing_to_set_changes_nothing():
    assert with_limits(TEXT, {}) == TEXT


@pytest.mark.parametrize("section, key", [(section, key) for section, settings in LIMIT_SETTINGS.items() for key in settings])
def test_every_limit_arrives_in_the_settings_that_are_read_back(tmp_path, result_file, section, key):
    source = result_file.parent.parent
    shutil.copy(source / "table.csv", tmp_path / "table.csv")
    default = LIMIT_SETTINGS[section][key][0]
    value = default + 1 if isinstance(default, int) else default * 0.73
    text = with_limits((source / "settings.toml").read_text(encoding="utf-8"), {section: {key: value}})
    (tmp_path / "settings.toml").write_text(text, encoding="utf-8")
    values = load_config(tmp_path / "settings.toml").limit_values
    assert values[section][key] == value
    others = {(s, k): v for s, settings in values.items() for k, v in settings.items() if (s, k) != (section, key)}
    assert all(v == LIMIT_SETTINGS[s][k][0] for (s, k), v in others.items())


def test_numbers_are_written_so_that_they_read_back_exactly():
    out = with_limits("", {"review": {"wing_fraction": 3e-4, "significance": 1 / 3}, "extend": {"wing_ratio": 1e7}})
    data = tomllib.loads(out)
    assert data["review"] == {"wing_fraction": 3e-4, "significance": 1 / 3} and data["extend"]["wing_ratio"] == 1e7
    assert "wing_fraction = 0.0003 " in out


def test_what_is_no_limit_or_no_number_is_refused():
    with pytest.raises(ValueError, match="'half_window' in .fit. is not a limit"):
        with_limits(TEXT, {"fit": {"half_window": 3.0}})
    with pytest.raises(ValueError, match="is not a limit"):
        with_limits(TEXT, {"checks": {"significance": 3.0}})
    for value in ("6", True, None):
        with pytest.raises(ValueError, match="must be a number"):
            with_limits(TEXT, {"review": {"significance": value}})


def test_a_text_the_limit_cannot_be_written_into_is_said():
    with pytest.raises(ValueError, match="could not be written"):
        with_limits("[review\nsignificance = 6\n", {"review": {"significance": 5.0}})
    with pytest.raises(ValueError, match="could not be written.*'significance' in .review."):
        with_limits('[review]\nnote = """\nsignificance = 6\n"""\n', {"review": {"significance": 5.0}})  # a line inside a text
    with pytest.raises(ValueError, match="could not be written"):
        with_limits("review.significance = 6\n", {"review": {"significance": 5.0}})  # set in a form that is not looked for


def test_the_settings_give_every_limit_by_section(result_file):
    values = load_config(result_file.parent.parent / "settings.toml").limit_values
    assert {section: set(settings) for section, settings in values.items()} == {s: set(k) for s, k in LIMIT_SETTINGS.items()}
    assert values["extend"]["max_rounds"] == 4 and values["checks"]["noise_high"] == 1.3


# ── The window ───────────────────────────────────────────────────────────────

@pytest.fixture
def application():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


@pytest.fixture
def run_folder(tmp_path, result_file):
    """A folder with settings and peak table; the raw file is that of the processed test file."""
    source = result_file.parent.parent
    for name in ("table.csv", "settings.toml"):
        shutil.copy(source / name, tmp_path / name)
    return tmp_path, source / "2024.01.01-00h00m00s.h5"


@pytest.fixture
def window(application, run_folder):
    from fairtof.viewer.before import BeforeRun

    folder, raw = run_folder
    opened = BeforeRun(folder / "settings.toml", [raw])
    yield opened
    opened.close()
    application.processEvents()


def cell(window, key):
    from fairtof.viewer.before import VALUE

    for row in range(window.table.rowCount()):
        if window.table.item(row, 1).text() == key:
            return window.table.item(row, VALUE)
    raise KeyError(key)


def test_the_window_shows_every_limit_with_value_first_choice_and_meaning(window):
    from fairtof.viewer.before import COLUMNS

    table = window.table
    assert table.rowCount() == N_LIMITS and [table.horizontalHeaderItem(c).text() for c in range(5)] == COLUMNS
    rows = {table.item(r, 1).text(): [table.item(r, c).text() for c in range(5)] for r in range(N_LIMITS)}
    assert rows["wing_fraction"] == ["[review] review of a result", "wing_fraction", "0.0003", "0.0003",
                                     LIMIT_SETTINGS["review"]["wing_fraction"][1]]
    assert rows["max_rounds"][2:4] == ["4", "4"] and rows["calibration_ppm"][0].startswith("[checks]")
    assert window.values() == window.config.limit_values and window.changed() == []
    assert f"0 of {N_LIMITS} limits differ from the first choice" in window.state.text() and "not saved" not in window.state.text()
    assert "test instrument" in window.summary.text() and "table.csv: " in window.summary.text()
    assert "[calibration]" in window.text.toPlainText()                # the whole settings file can be read
    assert window.run.isEnabled() and window.save.isEnabled() and not window.view.isEnabled()
    editable = [bool(table.item(0, c).flags() & table.item(0, c).flags().ItemIsEditable) for c in range(5)]
    assert editable == [False, False, True, False, False]


def test_a_changed_limit_is_marked_counted_and_can_be_taken_back(window):
    cell(window, "calibration_ppm").setText("7,5")                     # a decimal comma is read as well
    assert window.changed() == [("checks", "calibration_ppm", 10.0, 7.5)]
    assert cell(window, "calibration_ppm").font().bold() and not cell(window, "mass_error_ppm").font().bold()
    assert f"1 of {N_LIMITS} limits differ" in window.state.text() and "1 changed here and not saved yet" in window.state.text()
    window.undo.click()
    assert window.changed() == [] and cell(window, "calibration_ppm").text() == "10"


def test_what_is_no_number_is_said_and_stops_the_run(window):
    cell(window, "significance").setText("six")
    assert window.state.text() == "'significance' in [review]: 'six' is not a number"
    with pytest.raises(ValueError, match="is not a number"):
        window.values()
    assert window.process() == [] and "is not a number" in window.log.toPlainText()
    window.undo.click()
    cell(window, "max_rounds").setText("2.5")
    assert window.state.text() == "'max_rounds' in [extend]: '2.5' is not a whole number"


def test_changed_limits_are_not_used_before_they_are_saved(window, run_folder):
    cell(window, "calibration_ppm").setText("7.5")
    assert window.process() == [] and window.results == []
    said = window.log.toPlainText()
    assert "calibration_ppm in [checks] 10 -> 7.5" in said and "Save them as a settings file first" in said
    assert not list(run_folder[0].glob("*.nc"))


def test_saving_writes_every_limit_and_loads_the_new_file(window, run_folder):
    folder = run_folder[0]
    cell(window, "calibration_ppm").setText("7.5")
    cell(window, "max_rounds").setText("2")
    window.save_settings(folder / "agreed.toml")
    saved = load_config(folder / "agreed.toml")
    assert saved.checks["calibration_ppm"] == 7.5 and saved.extend_max_rounds == 2
    data = tomllib.loads(saved.text)
    assert {s: set(data[s]) for s in LIMIT_SETTINGS} == {s: set(k) for s, k in LIMIT_SETTINGS.items()}  # all are named now
    assert window.config.path == folder / "agreed.toml" and window.changed() == []
    assert window.settings_path.text() == str(folder / "agreed.toml") and f"2 of {N_LIMITS} limits differ" in window.state.text()
    assert (folder / "settings.toml").read_text(encoding="utf-8") == (run_folder[1].parent / "settings.toml").read_text(encoding="utf-8")
    assert not list(folder.glob("*.check"))


def test_limits_that_are_not_in_order_are_not_saved(window, run_folder):
    folder = run_folder[0]
    (folder / "kept.toml").write_text("kept", encoding="utf-8")
    cell(window, "noise_low").setText("2")                             # above noise_high
    with pytest.raises(ValueError, match="'noise_low' in .checks. must be below 'noise_high'"):
        window.save_settings(folder / "kept.toml")
    assert (folder / "kept.toml").read_text(encoding="utf-8") == "kept" and not list(folder.glob("*.check"))
    assert window.config.path == folder / "settings.toml"


def test_settings_that_name_files_from_their_folder_are_saved_there_only(window, run_folder, tmp_path_factory):
    from fairtof.viewer.before import relative_paths

    elsewhere = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(ValueError, match=r"name files from their own folder \(table.csv\)"):
        window.save_settings(elsewhere / "agreed.toml")
    assert not list(elsewhere.iterdir())
    table = (run_folder[0] / "table.csv").as_posix()
    assert relative_paths(f'[peak_table]\npath = "{table}"\nlibrary = "a.txt"\n[output]\ndirectory = "out"\n') == ["out", "a.txt"]
    assert relative_paths(f'[peak_table]\npath = "{table}"\nlibrary = ["{table}", "b.txt"]\n') == ["b.txt"]
    full = window.config.text.replace('"table.csv"', f'"{table}"')
    (run_folder[0] / "full.toml").write_text(full, encoding="utf-8")
    window.load_settings(run_folder[0] / "full.toml")
    window.save_settings(elsewhere / "agreed.toml")                    # with full paths any folder will do
    assert load_config(elsewhere / "agreed.toml").peak_table == Path(table)


def test_a_run_uses_the_saved_limits_and_reports_each_file(window, run_folder):
    from fairtof.results import Result

    folder, raw = run_folder
    cell(window, "calibration_ppm").setText("0.001")                   # no calibration is that good: the check must say so
    window.save_settings(folder / "strict.toml")
    window.output.setText(str(folder / "out"))
    window.add_raw([raw, folder / "missing.h5"])                       # the raw file is on the list already
    assert window.raw.count() == 2
    results = window.process()
    assert results == [folder / "out" / "2024.01.01-00h00m00s.fairtof.nc"] and results[0].is_file()
    said = window.log.toPlainText()
    assert f"Settings: {folder / 'strict.toml'}" in said and "missing.h5: FAILED: " in said and "1 of 2 files processed." in said
    assert "look at: Mass calibration" in said and "0.001" in said
    assert "calibration_ppm = 0.001" in Result.open(results[0]).attributes["settings"]  # the result carries what was agreed
    assert window.view.isEnabled() and window.run.isEnabled()


def test_the_result_opens_in_a_viewer_and_the_viewer_opens_the_window(window, run_folder, application):
    from fairtof.viewer.before import BeforeRun
    from fairtof.viewer.window import Viewer

    assert window.open_result() is None                                # nothing processed yet
    window.output.setText(str(run_folder[0] / "out"))
    result = window.process()[0]
    viewer = window.open_result()
    assert isinstance(viewer, Viewer) and viewer.result.path == result and window.open_result() is viewer
    opened = viewer.before_run()
    assert isinstance(opened, BeforeRun) and opened.viewer is viewer and opened.config is None
    assert not opened.run.isEnabled() and not opened.save.isEnabled()
    opened._fill()
    opened._value_edited()                                             # nothing loaded yet: no error
    opened.close()
    viewer.close()
    application.processEvents()


def test_raw_files_are_listed_once_and_can_be_removed(window, run_folder):
    window.add_raw([run_folder[1], "b.h5", "b.h5"])
    assert [window.raw.item(row).text() for row in range(window.raw.count())] == [str(run_folder[1]), "b.h5"]
    window.raw.item(0).setSelected(True)
    window.raw.item(1).setSelected(True)
    window._remove_raw()
    assert window.raw.count() == 0 and not window.run.isEnabled()


def test_the_dialogs_remember_where_and_say_what_fails(window, run_folder, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    folder, raw = run_folder
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text: warned.append(text)))
    (folder / "broken.toml").write_text("[instrument\n", encoding="utf-8")
    answers = iter([(str(folder / "broken.toml"), ""), ("", ""), (str(folder / "settings.toml"), "")])
    starts = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda parent, title, start, kind: (starts.append(start), next(answers))[1]))
    window._choose_settings()
    assert len(warned) == 1 and "broken.toml" in warned[0] and window.config.path == folder / "settings.toml"
    window._choose_settings()                                          # cancelled
    window._choose_settings()
    assert len(warned) == 1 and starts[1] == str((folder / "settings.toml").resolve())
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda parent, title, start, kind: ([str(folder / "new.h5")], "")))
    window._choose_raw()
    assert window.raw.item(window.raw.count() - 1).text() == str(folder / "new.h5")
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda parent, title, start, kind: ([], "")))
    window._choose_raw()
    assert window.raw.count() == 2
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda parent, title, start: str(folder)))
    window._choose_output()
    assert window.output.text() == str(folder)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda parent, title, start: ""))
    window._choose_output()
    assert window.output.text() == str(folder)
    targets = iter([(str(folder / "saved.toml"), ""), ("", "")])
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda parent, title, start, kind: next(targets)))
    window._choose_target()
    assert (folder / "saved.toml").is_file() and window.config.path == folder / "saved.toml"
    window._choose_target()                                            # cancelled
    cell(window, "noise_low").setText("5")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda parent, title, start, kind: (str(folder / "bad.toml"), "")))
    window._choose_target()
    assert len(warned) == 2 and "noise_low" in warned[1] and not (folder / "bad.toml").exists()


def test_the_command_and_the_script_open_the_window(application, run_folder, monkeypatch, capsys):
    from PyQt6.QtWidgets import QApplication

    from fairtof.cli import main
    from fairtof.viewer.before import BeforeRun

    folder, raw = run_folder
    seen = []

    def run():
        seen.extend(w for w in QApplication.topLevelWidgets() if isinstance(w, BeforeRun) and w.isVisible() and w not in seen)
        return 0

    monkeypatch.setattr(QApplication, "exec", staticmethod(run))
    assert main(["run", str(folder / "settings.toml"), str(raw)]) == 0
    assert seen[-1].config.path == folder / "settings.toml" and seen[-1].raw.item(0).text() == str(raw)
    assert main(["run"]) == 0 and seen[-1].config is None and seen[-1].raw.count() == 0
    assert main(["run", str(folder / "none.toml")]) == 2 and "error: " in capsys.readouterr().err
    script = Path(__file__).parent.parent / "scripts" / "start_run.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(folder / "settings.toml"), str(raw)])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert stopped.value.code == 0 and seen[-1].raw.count() == 1
    monkeypatch.setattr(sys, "argv", [str(script), str(folder / "none.toml")])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert str(stopped.value.code).startswith("error: ")
    for opened in seen:
        opened.close()
