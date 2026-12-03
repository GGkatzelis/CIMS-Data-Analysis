"""The viewer: its figures (drawn without a window) and the window itself (without a screen).

The figures are checked through what is drawn - the lines and their data - not through pixels:
a figure is right if the curve of an ion holds that ion's numbers.
"""
import os

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

from fairtof.results import Result  # noqa: E402
from fairtof.viewer import plots  # noqa: E402


@pytest.fixture(scope="module")
def result(result_file):
    return Result.open(result_file)


def lines(axis):
    """The labelled lines of an axis (guide lines such as the zero line have no label of their own)."""
    return {line.get_label(): line for line in axis.get_lines() if not line.get_label().startswith("_")}


# ── Figures ──────────────────────────────────────────────────────────────────

def test_unit_mass_figure_shows_signal_parts_fit_and_what_is_left(result):
    figure = Figure()
    window = plots.draw_unit_mass(figure, result, 109)
    top, bottom = figure.axes
    drawn = lines(top)
    assert {"Cresol_109", "C8H13_109", "fit, all peaks"} <= set(drawn)
    for name in ("Cresol_109", "C8H13_109"):                           # the curve of a peak is the part of that peak
        assert np.array_equal(drawn[name].get_ydata(), window.parts[name]) and np.array_equal(drawn[name].get_xdata(), window.mass)
    assert drawn["Cresol_109"].get_color() != drawn["C8H13_109"].get_color()
    assert np.array_equal(drawn["fit, all peaks"].get_ydata(), window.fit)
    assert np.array_equal(bottom.get_lines()[-1].get_ydata(), window.signal - window.fit)
    assert top.get_title(loc="left").startswith("m/z 109: 2 fitted peaks") and bottom.get_xlabel() == "m/z"
    assert [text.get_text() for text in top.get_legend().get_texts()][0] == "signal less baseline"
    assert window.mass[0] < 108.71 and window.mass[-1] > 109.69


def test_unit_mass_without_a_listed_peak_marks_the_unexplained_signal(result):
    figure = Figure()
    plots.draw_unit_mass(figure, result, 73)
    top = figure.axes[0]
    assert "(the signal here belongs to isotope peaks or is not in the peak list)" in top.get_title(loc="left")
    assert [note.get_text() for note in top.texts] == ["unexplained"]
    marks = [line for line in top.get_lines() if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]]
    assert len(marks) == 1 and marks[0].get_xdata()[0] == pytest.approx(73.065, abs=0.003)


def test_many_peaks_at_one_unit_mass_keep_their_own_colour_only_for_the_largest(result, monkeypatch):
    monkeypatch.setattr(plots, "MAX_PARTS", 1)
    figure = Figure()
    plots.draw_unit_mass(figure, result, 109)
    drawn = lines(figure.axes[0])
    assert "Cresol_109" in drawn and "C8H13_109" not in drawn and "1 smaller peaks together" in drawn
    plots.draw_unit_mass(figure, result, 109, highlight="C8H13_109")   # the one asked for is always drawn on its own
    drawn = lines(figure.axes[0])
    assert "C8H13_109" in drawn and "Cresol_109" not in drawn


def test_ion_figure_shows_the_time_series_with_uncertainty_and_the_fit_around_the_peak(result):
    figure = Figure()
    window = plots.draw_ion(figure, result, "Toluene_93")
    series, top, bottom = figure.axes
    k = result.index("Toluene_93")
    assert np.array_equal(lines(series)["Toluene_93"].get_ydata(), result.cps[:, k]) and len(series.collections) == 1
    assert series.get_title(loc="left") == "Toluene_93, m/z 93.0699" and series.get_ylabel() == "ions per second"
    assert np.array_equal(lines(top)["Toluene_93"].get_ydata(), window.parts["Toluene_93"])
    reach = 6 * result.fwhm(result.masses[k])
    assert window.mass[0] == pytest.approx(result.masses[k] - reach, abs=0.002)
    plots.draw_ion(figure, result, "Toluene_13C_94")
    assert figure.axes[0].get_title(loc="left").endswith("(tied to Toluene_93)")
    with pytest.raises(KeyError):
        plots.draw_ion(figure, result, "Nothing")


def test_in_the_ion_figure_only_the_ion_asked_for_is_in_colour(result):
    figure = Figure()
    plots.draw_ion(figure, result, "C8H13_109")
    drawn = lines(figure.axes[1])
    assert drawn["C8H13_109"].get_color() != plots.MUTED and drawn["Cresol_109"].get_color() == plots.MUTED


def test_calibration_figure_shows_each_ion_in_the_fit_and_left_out(result):
    figure = Figure()
    plots.draw_calibration(figure, result)
    left, right = figure.axes
    drawn = lines(left)
    assert np.allclose(drawn["in the fit"].get_xdata(), np.nanmedian(result.calibration_residual, axis=0))
    assert np.allclose(drawn["left out of the fit"].get_xdata(), np.nanmedian(result.calibration_leave_one_out, axis=0))
    labels = [tick.get_text() for tick in left.get_yticklabels()]
    assert len(labels) == len(result.calibration_ions) and labels[0].startswith(result.calibration_ions[0])
    drift = lines(right)
    assert set(drift) >= {"m/z 30", "m/z 100", "m/z 300"} and drift["m/z 100"].get_ydata()[0] == 0.0
    assert len(drift["m/z 100"].get_ydata()) == len(result.block_time)


def test_baseline_and_shape_figures(result):
    figure = Figure()
    plots.draw_baseline(figure, result)
    left, right = figure.axes
    assert np.allclose(lines(left)["median"].get_ydata(), np.nanmedian(result.baseline, axis=0))
    assert len(right.get_lines()) == 3 and all(len(line.get_ydata()) == len(result.block_time) for line in right.get_lines())
    plots.draw_shape(figure, result)
    left, right = figure.axes
    assert len(left.get_lines()) == len(result.shape.masses) and left.get_yscale() == "log"
    assert np.allclose(lines(right)["shape ions"].get_ydata(), result.shape.resolutions)


def test_figures_of_a_file_without_the_later_additions_say_what_is_missing(result, monkeypatch):
    figure = Figure()
    monkeypatch.setattr(result, "_average", None)
    plots.draw_unit_mass(figure, result, 59)
    assert not figure.axes and "process the raw file again" in figure.texts[0].get_text()
    plots.draw_ion(figure, result, "Acetone_59")
    assert len(figure.axes) == 1 and "process the raw file again" in figure.texts[0].get_text()   # the time series is there
    monkeypatch.setattr(result, "baseline", None)
    plots.draw_baseline(figure, result)
    assert not figure.axes and "baseline" in figure.texts[0].get_text()
    monkeypatch.setattr(result, "calibration", None)
    monkeypatch.setattr(result, "calibration_leave_one_out", None)
    plots.draw_calibration(figure, result)
    assert list(lines(figure.axes[0])) == ["in the fit"] and not figure.axes[1].axison
    monkeypatch.setattr(result, "calibration_residual", None)
    plots.draw_calibration(figure, result)
    assert not figure.axes


def test_a_unit_mass_outside_the_recorded_range_is_a_note_not_an_error(result):
    figure = Figure()
    plots.draw_unit_mass(figure, result, 900)
    assert not figure.axes and "outside the recorded range" in figure.texts[0].get_text()


def test_ramp_of_blues_runs_from_light_to_dark():
    assert plots.ramp(0) == [] and plots.ramp(1) == [plots.BLUE_RAMP[3]]
    assert plots.ramp(2) == [plots.BLUE_RAMP[0], plots.BLUE_RAMP[-1]] and plots.ramp(6) == plots.BLUE_RAMP
    assert len(plots.ramp(9)) == 9 and plots.ramp(9)[0] == plots.BLUE_RAMP[0] and plots.ramp(9)[-1] == plots.BLUE_RAMP[-1]


# ── The window ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def window(result_file):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer.window import Viewer

    application = QApplication.instance() or QApplication([])
    viewer = Viewer(result_file)
    yield viewer
    viewer.close()
    application.processEvents()


def column(table, index):
    return [table.item(row, index).text() for row in range(table.rowCount())]


def test_the_window_opens_a_file_and_fills_every_page(window, result):
    from fairtof.viewer.window import PAGES

    assert window.windowTitle().endswith(result.path.name) and window.stack.count() == len(PAGES) == window.pages.count()
    assert "2024.01.01-00h00m00s.h5" in window.file_label.text() and "15 spectra" in window.file_label.text()
    assert "2023-07-09 23:43:43 to 2023-07-09 23:50:43 UTC" in window.file_label.text()
    assert window.check_table.item(0, 3).toolTip() == result.checks[0]["result"]     # long texts in full when pointed at
    assert column(window.check_table, 2) == [check["question"] for check in result.checks]
    assert column(window.candidate_table, 0) == [c["name"] for c in result.candidates]
    assert "not used" in column(window.candidate_table, 2) and any("too wide" in why for why in column(window.candidate_table, 3))
    assert window.unit_table.rowCount() == len(result.unit_mass["mass"])
    assert column(window.ion_table, 0) == result.names
    assert column(window.unexplained_table, 3) == [u["suggestions"] for u in result.unexplained]
    assert "1 places with unexplained signal" in window.statusBar().currentMessage()
    for plot in (window.calibration_plot, window.baseline_plot, window.shape_plot, window.unit_plot, window.ion_plot):
        assert plot.figure.axes and not any("could not be drawn" in text.get_text() for text in plot.figure.texts)


def test_the_status_of_each_check_is_said_in_words_not_by_colour_alone(window, result):
    status = column(window.check_table, 1)
    for check, text in zip(result.checks, status):
        if check["limit"] == "for information":
            assert text == "for information"
        else:
            assert text.endswith({True: "within the limit", False: "look at this", None: "could not be tested"}[check["passed"]])


def test_a_double_click_on_a_check_leads_to_the_page_it_is_about(window):
    from fairtof.viewer.window import PAGE_OF_STEP, PAGES

    steps = column(window.check_table, 0)
    assert set(steps) <= set(PAGE_OF_STEP)                             # every step that has checks has a page
    for row in (steps.index("Mass calibration"), steps.index("Baseline"), steps.index("Peak fit")):
        window._check_chosen(row, 0)
        assert PAGES[window.stack.currentIndex()] == PAGE_OF_STEP[steps[row]]


def test_choosing_a_unit_mass_shows_its_peaks_and_what_is_unexplained_there(window):
    window.show_unit_mass(109)
    assert window.stack.currentIndex() == 3 and window.unit_mass == 109
    assert column(window.unit_peak_table, 0) == ["Cresol_109", "C8H13_109"]
    assert {"Cresol_109", "C8H13_109"} <= set(lines(window.unit_plot.figure.axes[0]))
    selected = window.unit_table.selectionModel().selectedRows()
    assert window.unit_table.item(selected[0].row(), 0).text() == "109"
    window.show_unit_mass(73)
    assert window.unit_peak_table.rowCount() == 0 and "Unexplained signal at 73.06" in window.unit_label.text()
    assert "Butanone_73" in window.unit_label.text()
    window.unit_table.selectRow(0)                                     # a click in the list draws that unit mass
    assert window.unit_mass == int(window.unit_table.item(0, 0).text())
    window.show_unit_mass(4000)                                        # nothing there: a note in the figure, no error
    assert not window.unit_plot.figure.axes and "outside the recorded range" in window.unit_plot.figure.texts[0].get_text()


def test_choosing_an_ion_shows_its_time_series_and_all_its_numbers(window, result):
    window.show_ion("Toluene_93")
    assert window.stack.currentIndex() == 4 and window.ion_name == "Toluene_93"
    assert window.ion_plot.figure.axes[0].get_title(loc="left").startswith("Toluene_93")
    assert column(window.ion_info, 0) == [what for what, _ in result.describe("Toluene_93")]
    assert column(window.ion_info, 1) == [value for _, value in result.describe("Toluene_93")]
    window.show_unit_mass(109)
    window.unit_peak_table.cellDoubleClicked.emit(1, 0)                # from a unit mass to one of its peaks
    assert window.ion_name == "C8H13_109" and window.stack.currentIndex() == 4
    row = window.ion_table.selectionModel().selectedRows()[0].row()
    assert window.ion_table.item(row, 0).text() == "C8H13_109"
    window.show_ion("Nothing")                                         # an unknown name changes nothing
    assert window.ion_name == "C8H13_109"


def test_ions_are_found_by_name_formula_or_mass(window, result):
    def shown():
        return [window.ion_table.item(row, 0).text() for row in range(window.ion_table.rowCount()) if not window.ion_table.isRowHidden(row)]

    window.ion_filter.setText("tolu")
    assert shown() == ["Toluene_93", "Toluene_13C_94"]
    window.ion_filter.setText("C7H9")
    assert shown() == ["Toluene_93", "Cresol_109"]                     # C7H9+ and C7H9O+
    window.ion_filter.setText("109.10")
    assert shown() == ["C8H13_109"]
    window.ion_filter.setText("109")
    assert set(shown()) == {"Cresol_109", "C8H13_109"}
    window.ion_filter.setText("nothing like this")
    assert shown() == []
    window.ion_filter.setText("")
    assert shown() == result.names


def test_tables_sort_by_number_with_missing_values_last(window, result):
    from PyQt6.QtCore import Qt

    table = window.ion_table
    table.sortItems(3, Qt.SortOrder.DescendingOrder)                   # ions per second
    assert column(table, 0)[0] == result.names[int(np.nanargmax(result.mean_cps))]
    table.sortItems(2, Qt.SortOrder.AscendingOrder)                    # m/z: 109.06 after 94.07, not before as text would be
    assert column(table, 0) == result.names
    table.sortItems(5, Qt.SortOrder.AscendingOrder)                    # mass error: most ions have none
    errors = column(table, 5)
    filled = [text for text in errors if text]
    assert errors[:len(filled)] == filled and all(not text for text in errors[len(filled):])
    table.sortItems(2, Qt.SortOrder.AscendingOrder)


def test_a_double_click_on_unexplained_signal_leads_to_its_unit_mass(window):
    window.unexplained_table.cellDoubleClicked.emit(0, 0)
    assert window.unit_mass == 73 and window.stack.currentIndex() == 3


def test_a_file_that_cannot_be_read_leaves_the_open_one_in_place(window, result, tmp_path):
    bad = tmp_path / "bad.fairtof.nc"
    bad.write_bytes(b"no result file")
    with pytest.raises(Exception):
        window.load(bad)
    assert window.result.path == result.path and window.windowTitle().endswith(result.path.name)


def test_a_figure_that_fails_is_replaced_by_its_error_and_the_window_goes_on(window, result):
    def broken(figure, *_):
        raise ZeroDivisionError("nothing to divide")

    window.unit_plot.draw(broken, result, 59)
    assert "could not be drawn" in window.unit_plot.figure.texts[0].get_text() and "ZeroDivisionError" in window.unit_plot.figure.texts[0].get_text()
    window.show_unit_mass(59)
    assert window.unit_plot.figure.axes


def test_the_window_opens_empty_and_the_command_checks_the_file(capsys):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from fairtof.cli import main
    from fairtof.viewer.window import Viewer

    application = QApplication.instance() or QApplication([])
    empty = Viewer()
    assert empty.result is None and "No file open" in empty.file_label.text() and empty.windowTitle() == "FAIRTOF viewer"
    empty.show_unit_mass(59)                                           # nothing to show yet: no error
    empty.show_ion("Acetone_59")
    empty.close()
    application.processEvents()
    assert main(["view", "missing.fairtof.nc"]) == 2
    assert "no such result file" in capsys.readouterr().err
