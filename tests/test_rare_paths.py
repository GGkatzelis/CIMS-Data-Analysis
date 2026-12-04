"""Paths that are rarely taken: what is refused, what is missing, what an unusual file holds.

Each test names the situation; the answer is known beforehand in every case.
"""
import os
import shutil
import sys
from types import SimpleNamespace

import h5py
import netCDF4
import numpy as np
import pytest
from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE

from fairtof.cli import main
from fairtof.config import load_config
from fairtof.peaklist import candidate_formulas, ion_mass, read_peak_table
from fairtof.peakshape import DEFAULT_GRID, PeakShape, PeakShapeModel, fit_resolution
from fairtof.process import process_file
from fairtof.results import Result


# ── Peak shape and peak table ────────────────────────────────────────

def test_peak_shape_refuses_what_it_cannot_build_on():
    with pytest.raises(ValueError, match="at least two peaks"):
        fit_resolution([21.0, 59.0, 181.0], [2000.0, np.nan, np.nan])
    with pytest.raises(ValueError, match="at least one shape ion"):
        PeakShapeModel([], [], [])
    bell = np.exp(-4 * np.log(2) * DEFAULT_GRID ** 2)
    fine = PeakShape(DEFAULT_GRID, bell, np.zeros_like(bell), 1)
    coarse = PeakShape(DEFAULT_GRID[::2], bell[::2], np.zeros_like(bell[::2]), 1)
    with pytest.raises(ValueError, match="same grid"):
        PeakShapeModel([21.0, 59.0], [fine, coarse], [2000.0, 2100.0])


def test_a_table_line_that_is_not_a_number_is_skipped_with_a_note_and_a_missing_column_is_refused(tmp_path, capsys):
    header, *rows = RESULT_TABLE.splitlines()
    table = tmp_path / "table.csv"
    table.write_text("\n".join([header, "yes;Odd_31;CH3O+;31.017841;0;0;1;M;N;1;1;none", *rows]) + "\n", encoding="latin1")
    peaks = read_peak_table(table)
    assert "Odd_31" not in peaks.names and len(peaks) == 9
    assert any(note.startswith("line 2 skipped") for note in peaks.notes)
    (tmp_path / "settings.toml").write_text(RESULT_SETTINGS, encoding="utf-8")
    assert main(["peaks", str(tmp_path / "settings.toml")]) == 0       # the command says it too
    assert "note: line 2 skipped" in capsys.readouterr().out
    table.write_text("Evaluate;Compound;m_peak\n1;Acetone_59;59.049141\n", encoding="latin1")
    with pytest.raises(ValueError, match=r"missing columns \['Formula'\]"):
        read_peak_table(table)


def test_an_element_heavier_than_the_mass_itself_adds_no_suggestion():
    mass = ion_mass("C2H5O+")
    assert candidate_formulas(mass, 20.0, extra={"I": 1}) == candidate_formulas(mass, 20.0)


# ── Processing an unusual file ───────────────────────────────────────

@pytest.fixture(scope="module")
def unusual(tmp_path_factory, write_raw_file):
    """A file whose instrument channels share a name or have the wrong length, processed without tying isotope peaks."""
    folder = tmp_path_factory.mktemp("unusual")
    (folder / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    (folder / "settings.toml").write_text(RESULT_SETTINGS + "[fit]\ntie_listed_isotopes = false\n", encoding="utf-8")
    raw = write_raw_file(folder / "2024.01.02-00h00m00s.h5", [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()],
                         writes=3, seed=6)
    with h5py.File(raw, "a") as h5:
        twin = h5.create_group("AddTraces/PTR Misc")                  # becomes the same variable name as "PTR-Misc"
        twin.create_dataset("TwInfo", data=np.array([b"DO3_Set[]  ", b"1st valve"], dtype="S256"))
        twin.create_dataset("TwData", data=np.full((3, 5, 2), 2.0))
        short = h5.create_group("AddTraces/Short")                    # fewer values than spectra: cannot be a time series
        short.create_dataset("TwInfo", data=np.array([b"lost"], dtype="S256"))
        short.create_dataset("TwData", data=np.ones((1, 5, 1)))
    return process_file(raw, load_config(folder / "settings.toml"), folder / "out").result


def test_instrument_channels_keep_apart_when_their_names_collide_and_are_left_out_when_too_short(unusual):
    with netCDF4.Dataset(unusual) as data:
        channels = {name: variable[:] for name, variable in data.groups["instrument"].variables.items()}
    assert sorted(channels) == ["PTR_Misc_1st_valve", "PTR_Misc_DO3_Set", "PTR_Misc_DO3_Set_2"]
    assert sorted(float(channels[name][0]) for name in ("PTR_Misc_DO3_Set", "PTR_Misc_DO3_Set_2")) == [1.0, 2.0]
    assert all(len(values) == 15 for values in channels.values())


def test_listed_isotope_peaks_are_fitted_freely_when_the_settings_say_so(unusual, result_file):
    free, tied = Result.open(unusual), Result.open(result_file)
    at = tied.names.index("Toluene_13C_94")
    assert tied.tied_to[at] == "Toluene_93" and free.tied_to == [""] * len(free.names)
    expected = RESULT_IONS["[13C]C6H9+"] / 30.0038
    assert free.mean_cps[at] == pytest.approx(expected, rel=0.05)      # found on its own, with its own noise
    assert free.mean_cps[at] != tied.mean_cps[at]


def test_a_result_file_with_unreadable_settings_or_formula_is_still_shown(result_file, tmp_path):
    odd = tmp_path / "odd.fairtof.nc"
    shutil.copy(result_file, odd)
    whole = Result.open(result_file)
    at = whole.names.index("Acetone_59")
    with netCDF4.Dataset(odd, "a") as data:
        data.settings = "this is = = not a settings file"
        data["peak_formula"][at] = "acetone?"
    result = Result.open(odd)
    window, before = result.window(58.7, 59.7), whole.window(58.7, 59.7)
    assert result.formulas[at] == "acetone?" and np.array_equal(window.fit, before.fit)
    assert window.parts["Acetone_59"].max() == pytest.approx(before.parts["Acetone_59"].max())  # its main peak, no isotope peaks


# ── Report ───────────────────────────────────────────────────────────

def test_points_beyond_the_edge_of_a_report_figure_are_drawn_at_the_edge_and_named():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from fairtof import report

    axis = Figure().add_subplot()
    report._clipped(axis, [1.0, 2.0, 3.0, 4.0], [5.0, 30.0, -40.0, np.nan], 10.0, "black", "ions", names=["a", "b", "c", "d"])
    inside, up, down = axis.get_lines()
    assert list(inside.get_ydata()) == [5.0] and list(up.get_ydata()) == [10.0] and list(down.get_ydata()) == [-10.0]
    assert (up.get_marker(), down.get_marker()) == ("^", "v")
    assert [text.get_text() for text in axis.texts] == ["b +30", "c -40"]
    report._clipped(axis, [2.0], [30.0], 10.0, "black", "ions")
    assert axis.texts[-1].get_text() == "+30"


# ── Viewer ───────────────────────────────────────────────────────────

@pytest.fixture
def qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def test_the_view_command_opens_the_window_on_the_file(qt, result_file, monkeypatch):
    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer.window import Viewer

    seen = []

    def run():                                                         # stands in for the user: looks and closes
        seen.extend(w for w in QApplication.topLevelWidgets() if isinstance(w, Viewer) and w.isVisible())
        return 0

    monkeypatch.setattr(QApplication, "exec", staticmethod(run))
    assert main(["view", str(result_file)]) == 0
    assert len(seen) == 1 and seen[0].result is not None and seen[0].result.path == result_file
    seen[0].close()


def test_without_pyqt_the_view_command_says_what_to_install(result_file, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "PyQt6.QtWidgets", None)
    assert main(["view", str(result_file)]) == 2
    assert "pip install fairtof[viewer]" in capsys.readouterr().err


def test_opening_a_file_from_the_window(qt, result_file, tmp_path, monkeypatch):
    from fairtof.viewer import window as module

    viewer, chosen, warnings = module.Viewer(), [""], []
    monkeypatch.setattr(module, "QFileDialog", SimpleNamespace(getOpenFileName=lambda *_: (chosen[0], "")))
    monkeypatch.setattr(module, "QMessageBox", SimpleNamespace(warning=lambda _, title, text: warnings.append(text)))
    viewer._choose()                                                   # the dialog was closed without a choice
    assert viewer.result is None and not warnings
    chosen[0] = str(result_file)
    viewer._choose()
    assert viewer.result.path == result_file and not warnings
    other = tmp_path / "other.nc"
    other.write_bytes(b"not a result file")
    chosen[0] = str(other)
    viewer._choose()
    assert len(warnings) == 1 and warnings[0].startswith("other.nc could not be opened")
    assert viewer.result.path == result_file                           # the open file stays
    viewer.close()


def test_the_window_shows_an_older_result_file_with_what_it_has(qt, result_file, tmp_path):
    from fairtof.viewer.window import Viewer, _Cell

    old = tmp_path / "old.fairtof.nc"
    later = ("calibration_p", "calibration_ion_mass", "calibration_ion_bin", "calibration_leave", "baseline", "average_", "check_",
             "unit_mass", "unexplained_", "peak_mass_error", "peak_resolution", "peak_share", "peak_baseline", "peak_scatter",
             "peak_position", "calibration_candidate", "peak_remarks", "peak_tied_to")
    with netCDF4.Dataset(result_file) as source, netCDF4.Dataset(old, "w") as target:
        target.setncatts({name: source.getncattr(name) for name in source.ncattrs() if not name.startswith(("average_", "counts_to"))})
        for name, dimension in source.dimensions.items():
            target.createDimension(name, len(dimension))
        for name, variable in source.variables.items():
            if not name.startswith(later):
                target.createVariable(name, variable.dtype, variable.dimensions)[:] = variable[:]
    viewer = Viewer(old)
    table = viewer.unit_table
    shown = [table.item(row, 0).value for row in range(table.rowCount())]
    assert shown == sorted({int(np.floor(m + 0.3)) for m in viewer.result.masses})
    assert {table.item(row, 1).text() for row in range(table.rowCount())} == {""}
    assert viewer.ion_table.rowCount() == len(viewer.result.names)
    viewer.show_ion("Acetone_59")                                      # figures say what is missing, no error
    viewer.show_unit_mass(59)
    viewer.close()
    assert _Cell("Acetone") < _Cell("Benzene") and not _Cell("benzene") < _Cell("Acetone")   # words sort without regard to case
    assert _Cell("12", 12.0) < _Cell("text")                           # a number beside a word: compared as text, no error


def test_started_without_a_file_the_viewer_asks_for_one_beginning_where_the_last_was_opened(qt, result_file, monkeypatch):
    import runpy
    from pathlib import Path

    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer import window as module

    asked, seen = [], []
    monkeypatch.setattr(module, "QFileDialog",
                        SimpleNamespace(getOpenFileName=lambda _, title, start, pattern: (asked.append(start), (str(result_file), ""))[1]))

    def run():
        seen.extend(w for w in QApplication.topLevelWidgets() if isinstance(w, module.Viewer) and w.isVisible())
        return 0

    monkeypatch.setattr(QApplication, "exec", staticmethod(run))
    module.Viewer(result_file).close()                                 # a file was opened before: its folder is remembered
    script = Path(__file__).parent.parent / "scripts" / "view_results.py"
    monkeypatch.setattr(sys, "argv", [str(script)])
    with pytest.raises(SystemExit) as stopped:                         # the script, as run from the editor
        runpy.run_path(str(script), run_name="__main__")
    assert stopped.value.code == 0 and asked == [str(result_file.resolve().parent)]
    assert seen[-1].result.path == result_file
    monkeypatch.setattr(sys, "argv", [str(script), "missing.fairtof.nc"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script), run_name="__main__")
    assert str(stopped.value.code).startswith("error: ")
    for window in seen:
        window.close()
