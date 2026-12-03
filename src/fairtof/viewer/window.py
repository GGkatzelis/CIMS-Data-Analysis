"""The viewer window (PyQt6). What is shown comes from `results.Result`, how it is drawn from `plots`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QColor
from PyQt6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPushButton,
                             QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from fairtof.results import Result
from fairtof.viewer import plots

PAGES = ["Overview", "Mass calibration", "Baseline and peak shape", "Unit masses", "Ions", "Unexplained signal"]
# the page that shows what a check of this processing step is about
PAGE_OF_STEP = {"Mass calibration": "Mass calibration", "Mass assignment": "Ions", "Peak shape": "Baseline and peak shape",
                "Baseline": "Baseline and peak shape", "Peak list": "Unit masses", "Peak fit": "Unit masses",
                "Uncertainty": "Ions", "Isotopes": "Ions", "History": "Overview"}
MAX_COLUMN_WIDTH = 520
STATUS = {True: ("within the limit", "#0aac23"), False: ("look at this", "#d9480f"), None: ("could not be tested", "#666666")}


class _Cell(QTableWidgetItem):
    """A table cell that sorts by its value, not by its text."""

    def __init__(self, text, value=None):
        super().__init__(text)
        self.value = text.lower() if value is None else value
        self.setFlags(self.flags() & ~Qt.ItemFlag.ItemIsEditable)

    def __lt__(self, other):
        mine, theirs = self.value, getattr(other, "value", None)
        if isinstance(mine, str) or isinstance(theirs, str):
            return str(mine) < str(theirs)
        if np.isnan(mine) or np.isnan(theirs):                         # missing values last when sorted upwards
            return not np.isnan(mine) and bool(np.isnan(theirs))
        return mine < theirs


def number_cell(value, pattern):
    """A cell showing a number in ``pattern``; empty for a missing value, which sorts last."""
    value = float(value)
    return _Cell("" if np.isnan(value) else format(value, pattern), value)


def fill(table, header, rows):
    """Put ``rows`` (lists of text or of cells) into a table, replacing what it held."""
    table.setSortingEnabled(False)
    table.clear()
    table.setColumnCount(len(header))
    table.setHorizontalHeaderLabels(header)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            table.setItem(r, c, cell if isinstance(cell, QTableWidgetItem) else _Cell(str(cell)))
    table.resizeColumnsToContents()
    for column in range(len(header)):  # room for the sort arrow; long texts are cut and shown in full when pointed at
        table.setColumnWidth(column, min(table.columnWidth(column) + 22, MAX_COLUMN_WIDTH))
    for r in range(table.rowCount()):
        for c in range(table.columnCount()):
            table.item(r, c).setToolTip(table.item(r, c).text())
    table.horizontalHeader().setStretchLastSection(True)
    table.setSortingEnabled(True)


def _table():
    table = QTableWidget()
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    return table


class _Plot(QWidget):
    """A matplotlib figure with its zoom and save bar."""

    def __init__(self, height=4.5):
        super().__init__()
        self.figure = Figure(figsize=(9, height), layout=None)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)

    def draw(self, function, *arguments, **keywords):
        try:
            function(self.figure, *arguments, **keywords)
        except Exception as problem:  # a figure that cannot be drawn must not take the window down
            self.figure.clear()
            self.figure.text(0.5, 0.5, f"This figure could not be drawn:\n{type(problem).__name__}: {problem}",
                             ha="center", va="center", color="#666666", wrap=True)
        self.canvas.draw_idle()


class Viewer(QMainWindow):
    """The viewer window. ``Viewer(path)`` opens a result file; `load` opens another."""

    def __init__(self, path=None):
        super().__init__()
        self.result = None
        self.setWindowTitle("FAIRTOF viewer")
        self.resize(1400, 850)
        self.pages = QListWidget()
        self.pages.addItems(PAGES)
        self.pages.setFixedWidth(190)
        self.stack = QStackedWidget()
        for build in (self._overview_page, self._calibration_page, self._shape_page, self._unit_page, self._ion_page,
                      self._unexplained_page):
            self.stack.addWidget(build())
        self.pages.currentRowChanged.connect(self.stack.setCurrentIndex)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.pages)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        menu = self.menuBar().addMenu("&File")
        open_action = QAction("&Open result file...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._choose)
        menu.addAction(open_action)
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)
        self.statusBar().showMessage("File > Open result file (a .fairtof.nc file written by 'fairtof process')")
        self.pages.setCurrentRow(0)
        if path is not None:
            self.load(path)

    # ── Pages ────────────────────────────────────────────────────────────────

    def _overview_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.file_label = QLabel("No file open.")
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        layout.addWidget(QLabel("<b>Checks of each processing step</b> (double-click a line to see what it is about)"))
        self.check_table = _table()
        self.check_table.cellDoubleClicked.connect(self._check_chosen)
        layout.addWidget(self.check_table, 1)
        return page

    def _calibration_page(self):
        page = QSplitter(Qt.Orientation.Vertical)
        self.calibration_plot = _Plot()
        page.addWidget(self.calibration_plot)
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.addWidget(QLabel("<b>Ions offered as calibration ions</b> and why some were not used in this file"))
        self.candidate_table = _table()
        layout.addWidget(self.candidate_table)
        page.addWidget(box)
        return page

    def _shape_page(self):
        page = QSplitter(Qt.Orientation.Vertical)
        self.baseline_plot, self.shape_plot = _Plot(3.6), _Plot(3.6)
        page.addWidget(self.baseline_plot)
        page.addWidget(self.shape_plot)
        return page

    def _unit_page(self):
        page = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        layout = QVBoxLayout(left)
        layout.addWidget(QLabel("<b>Unit masses with signal</b><br>click a column to sort"))
        self.unit_table = _table()
        self.unit_table.itemSelectionChanged.connect(self._unit_chosen)
        layout.addWidget(self.unit_table, 1)
        steps = QHBoxLayout()
        for text, step in (("< lighter", -1), ("heavier >", 1)):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, step=step: self.show_unit_mass(self.unit_mass + step))
            steps.addWidget(button)
        layout.addLayout(steps)
        page.addWidget(left)
        right = QSplitter(Qt.Orientation.Vertical)
        self.unit_plot = _Plot(5.0)
        right.addWidget(self.unit_plot)
        box = QWidget()
        box_layout = QVBoxLayout(box)
        self.unit_label = QLabel("")
        box_layout.addWidget(self.unit_label)
        self.unit_peak_table = _table()
        self.unit_peak_table.cellDoubleClicked.connect(lambda row, _: self.show_ion(self.unit_peak_table.item(row, 0).text()))
        box_layout.addWidget(self.unit_peak_table)
        right.addWidget(box)
        right.setSizes([560, 220])
        page.addWidget(right)
        page.setSizes([400, 930])
        self.unit_mass = 0
        return page

    def _ion_page(self):
        page = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        layout = QVBoxLayout(left)
        self.ion_filter = QLineEdit()
        self.ion_filter.setPlaceholderText("Find: part of a name or formula, or a mass such as 93.07")
        self.ion_filter.textChanged.connect(self._filter_ions)
        layout.addWidget(self.ion_filter)
        self.ion_table = _table()
        self.ion_table.itemSelectionChanged.connect(self._ion_chosen)
        layout.addWidget(self.ion_table, 1)
        page.addWidget(left)
        right = QSplitter(Qt.Orientation.Vertical)
        self.ion_plot = _Plot(6.0)
        right.addWidget(self.ion_plot)
        self.ion_info = _table()
        right.addWidget(self.ion_info)
        right.setSizes([560, 240])
        page.addWidget(right)
        page.setSizes([520, 880])
        self.ion_name = None
        return page

    def _unexplained_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("<b>Signal the fit left over</b>, largest first: candidates for the peak list "
                                "(double-click to see the place)"))
        self.unexplained_table = _table()
        self.unexplained_table.cellDoubleClicked.connect(
            lambda row, _: self.show_unit_mass(int(np.floor(self.unexplained_table.item(row, 0).value + 0.3))))
        layout.addWidget(self.unexplained_table, 1)
        return page

    # ── Loading ──────────────────────────────────────────────────────────────

    def _choose(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open result file", "", "fairtof result files (*.fairtof.nc *.nc)")
        if path:
            try:
                self.load(path)
            except Exception as problem:
                QMessageBox.warning(self, "FAIRTOF viewer", f"{Path(path).name} could not be opened:\n{problem}")

    def load(self, path):
        """Open the result file ``path``; raises if it cannot be read (the file shown before then stays)."""
        result = Result.open(path)
        self.result = result
        a = result.attributes
        self.setWindowTitle(f"FAIRTOF viewer - {result.path.name}")
        span = (f"{str(result.time[0])[:19].replace('T', ' ')} to {str(result.time[-1])[:19].replace('T', ' ')} UTC"
                if len(result.time) else "")
        self.file_label.setText(
            f"<b>{result.path.name}</b><br>raw file {a.get('raw_file', '?')}, instrument {a.get('instrument', '') or '?'}, "
            f"reagent ion {a.get('reagent_ion', '') or '?'}<br>{len(result.time)} spectra, {span}; {len(result.names)} peaks; "
            f"settings {a.get('settings_file', '?')}, peak table {a.get('peak_table', '?')}<br>"
            f"processed {a.get('created', '?')} with {a.get('software', '?')}; {a.get('processing_level', '')}")
        self._fill_checks()
        self._fill_candidates()
        self.calibration_plot.draw(plots.draw_calibration, result)
        self.baseline_plot.draw(plots.draw_baseline, result)
        self.shape_plot.draw(plots.draw_shape, result)
        self._fill_units()
        self._fill_ions()
        fill(self.unexplained_table, ["m/z", "ions per second", "uncertainty", "what it may be"],
             [[number_cell(u["mass"], ".4f"), number_cell(u["cps"], ".4g"), number_cell(u["uncertainty"], ".2g"), u["suggestions"]]
              for u in result.unexplained])
        failed = sum(check["passed"] is False for check in result.checks)
        self.statusBar().showMessage(f"{result.path}: {len(result.checks)} checks, {failed} to look at; "
                                     f"{len(result.unexplained)} places with unexplained signal")

    def _fill_checks(self):
        rows = []
        for check in self.result.checks:
            informative = check["limit"] == "for information"
            text, colour = ("for information", "#666666") if informative else STATUS[check["passed"]]
            status = _Cell(("✓ " if check["passed"] and not informative else "⚠ " if check["passed"] is False else "") + text)
            status.setForeground(QColor(colour))
            rows.append([check["step"], status, check["question"], check["result"], check["limit"]])
        fill(self.check_table, ["Step", "Status", "What was tested", "Found", "Limit"], rows)
        self.check_table.setSortingEnabled(False)                      # the order of the processing steps is the reading order

    def _fill_candidates(self):
        rows = [[c["name"], number_cell(c["mass"], ".4f"), "used" if c["used"] else "not used", c["remark"],
                 number_cell(c["ions"], ".0f"), number_cell(c["resolution"], ".0f"), number_cell(c["offset"], "+.1f")]
                for c in self.result.candidates]
        fill(self.candidate_table, ["Ion", "m/z", "In this file", "Why not", "Ions per block", "Resolution",
                                    "From the mass axis, ppm"], rows)

    def _fill_units(self):
        unit = self.result.unit_mass
        rows = []
        if unit:
            for mass, signal, share, listed in zip(unit["mass"], unit["signal"], unit["share_not_reproduced"], unit["listed"]):
                rows.append([number_cell(mass, ".0f"), number_cell(signal, ".4g"), number_cell(100 * share, ".1f"),
                             "yes" if listed else "no"])
        else:  # an older file: the unit masses of the fitted peaks
            rows = [[number_cell(m, ".0f"), "", "", "yes"] for m in sorted({int(np.floor(m + 0.3)) for m in self.result.masses})]
        fill(self.unit_table, ["m/z", "ions per second", "not reproduced, %", "in the peak list"], rows)
        if rows:
            self.unit_table.selectRow(0)

    def _fill_ions(self):
        result, peak = self.result, self.result.peak
        rows = [[name, formula, number_cell(mass, ".4f"), number_cell(mean, ".4g"), number_cell(100 * share, ".1f"),
                 number_cell(error, "+.1f"), remark]
                for name, formula, mass, mean, share, error, remark in zip(
                    result.names, result.formulas, result.masses, result.mean_cps, peak["share_not_reproduced"],
                    peak["mass_error"], result.remarks)]
        fill(self.ion_table, ["Ion", "Formula", "m/z", "ions per second", "not reproduced, %", "mass error, ppm", "Remarks"], rows)
        self.ion_filter.clear()
        if rows:
            self.ion_table.selectRow(0)

    # ── Moving about ─────────────────────────────────────────────────────────

    def show_page(self, name):
        """Show the page called ``name`` (one of `PAGES`)."""
        self.pages.setCurrentRow(PAGES.index(name))

    def _check_chosen(self, row, _column):
        self.show_page(PAGE_OF_STEP.get(self.check_table.item(row, 0).text(), "Overview"))

    def _unit_chosen(self):
        rows = self.unit_table.selectionModel().selectedRows()
        if rows:
            self.show_unit_mass(int(self.unit_table.item(rows[0].row(), 0).value), select=False)

    def show_unit_mass(self, unit_mass, select=True):
        """Show the unit-mass page for the whole-number m/z ``unit_mass``."""
        result = self.result
        if result is None:
            return
        self.unit_mass = int(unit_mass)
        self.show_page("Unit masses")
        if select:  # mark it in the list, if it is there, without drawing twice
            self.unit_table.blockSignals(True)
            self.unit_table.clearSelection()
            for row in range(self.unit_table.rowCount()):
                if int(self.unit_table.item(row, 0).value) == self.unit_mass:
                    self.unit_table.selectRow(row)
                    self.unit_table.scrollToItem(self.unit_table.item(row, 0))
                    break
            self.unit_table.blockSignals(False)
        self.unit_plot.draw(plots.draw_unit_mass, result, self.unit_mass)
        names = result.peaks_at(self.unit_mass)
        rows = []
        for name in names:
            k = result.index(name)
            rows.append([name, result.formulas[k], number_cell(result.masses[k], ".4f"), number_cell(result.mean_cps[k], ".4g"),
                         number_cell(100 * result.peak["share_not_reproduced"][k], ".1f"),
                         number_cell(result.peak["separation"][k], ".2f"), result.remarks[k]])
        fill(self.unit_peak_table, ["Ion", "Formula", "m/z", "ions per second", "not reproduced, %", "nearest peak, widths",
                                    "Remarks"], rows)
        left_over = [u for u in result.unexplained if self.unit_mass - 0.3 <= u["mass"] < self.unit_mass + 0.7]
        text = f"<b>Fitted peaks at m/z {self.unit_mass}</b> (double-click one for its time series)"
        for u in left_over:
            text += f"<br>Unexplained signal at {u['mass']:.4f}: {u['cps']:.3g} ions per second. {u['suggestions']}"
        self.unit_label.setText(text)

    def _ion_chosen(self):
        rows = self.ion_table.selectionModel().selectedRows()
        if rows:
            self.show_ion(self.ion_table.item(rows[0].row(), 0).text(), select=False)

    def show_ion(self, name, select=True):
        """Show the ion page for the peak called ``name``."""
        result = self.result
        if result is None or name not in result.names:
            return
        self.ion_name = name
        self.show_page("Ions")
        if select:
            self.ion_filter.clear()
            self.ion_table.blockSignals(True)
            for row in range(self.ion_table.rowCount()):
                if self.ion_table.item(row, 0).text() == name:
                    self.ion_table.selectRow(row)
                    self.ion_table.scrollToItem(self.ion_table.item(row, 0))
                    break
            self.ion_table.blockSignals(False)
        self.ion_plot.draw(plots.draw_ion, result, name)
        fill(self.ion_info, ["", name], [[what, value] for what, value in result.describe(name)])
        self.ion_info.setSortingEnabled(False)

    def _filter_ions(self, text):
        """Show only the ions whose name or formula holds ``text``, or whose mass is near the number typed."""
        text = text.strip().lower()
        try:
            wanted = float(text)
        except ValueError:
            wanted = None
        for row in range(self.ion_table.rowCount()):
            name, formula = self.ion_table.item(row, 0).text().lower(), self.ion_table.item(row, 1).text().lower()
            mass = self.ion_table.item(row, 2).value
            if wanted is None:
                near = False
            elif "." not in text:                                      # a whole number: the peaks of that unit mass
                near = wanted - 0.3 <= mass < wanted + 0.7
            else:                                                      # as exact as it was typed: 93.07 finds 93.065 to 93.075
                near = abs(mass - wanted) <= 0.5 * 10.0 ** -len(text.split(".")[1]) + 1e-9
            self.ion_table.setRowHidden(row, bool(text) and not (text in name or text in formula or near))
