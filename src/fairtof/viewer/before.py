"""The window before a run (PyQt6): see the settings and every limit, agree or change them, then process.

The limits that decide what a check accepts, what the review remarks on and what a
proposal keeps are settings (`config.LIMIT_SETTINGS`). This window shows each of
them with what it means and with the first choice of the software, so that a run
starts from numbers its user has seen. Changed limits are not applied from the
window: they are saved as a settings file first, and the run reads that file. The
record of a run thus stays in one place, the settings file, whose text every result
file carries.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QPlainTextEdit,
                             QPushButton, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from fairtof.config import LIMIT_SETTINGS, load_config, with_limits
from fairtof.process import load_peak_list, process_file

SECTION_TITLES = {"checks": "checks of a result", "review": "review of a result", "extend": "proposal of more peaks"}
COLUMNS = ["Used for", "Setting", "Value", "First choice", "Meaning"]
VALUE = COLUMNS.index("Value")


def relative_paths(text):
    """Return the paths in the text of a settings file that are meant from the folder of that file."""
    data = tomllib.loads(text)
    table = data.get("peak_table", {})
    library = table.get("library", [])
    paths = [table.get("path"), data.get("output", {}).get("directory"), *([library] if isinstance(library, str) else library)]
    return [path for path in paths if isinstance(path, str) and not Path(path).is_absolute()]


def read_number(text, whole=False):
    """Read a number as typed into the table (a decimal comma is accepted); raises ValueError."""
    text = text.strip().replace(",", ".")
    return int(text) if whole else float(text)


class BeforeRun(QWidget):
    """The window before a run. ``viewer`` is the viewer window it was opened from, if any: results open there."""

    def __init__(self, settings=None, raw_files=(), viewer=None):
        super().__init__()
        self.config = None    # the settings as loaded (`config.Config`)
        self.results = []     # the result files of the last run
        self.viewer = viewer
        self.setWindowTitle("FAIRTOF: before a run")
        self.resize(1200, 900)
        layout = QVBoxLayout(self)

        row = QHBoxLayout()
        row.addWidget(QLabel("Settings file:"))
        self.settings_path = QLineEdit()
        self.settings_path.setReadOnly(True)
        row.addWidget(self.settings_path, 1)
        choose = QPushButton("Choose...")
        choose.clicked.connect(self._choose_settings)
        row.addWidget(choose)
        layout.addLayout(row)
        self.summary = QLabel("Choose a settings file (TOML); examples/ptr_h3o.toml is a commented example.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.tabs = QTabWidget()
        limits = QWidget()
        limits_layout = QVBoxLayout(limits)
        note = QLabel("These numbers decide what a check accepts, what the review reports and which peaks a proposal keeps. "
                      "<b>First choice</b> is what the software takes if the settings file does not name the limit. Change a value "
                      "in the column <i>Value</i>; a changed limit is used only after it has been saved to a settings file.")
        note.setWordWrap(True)
        limits_layout.addWidget(note)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.itemChanged.connect(self._value_edited)
        limits_layout.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.state = QLabel("")
        row.addWidget(self.state, 1)
        self.undo = QPushButton("Back to the settings file")
        self.undo.clicked.connect(self._fill)
        row.addWidget(self.undo)
        self.save = QPushButton("Save as settings file...")
        self.save.setToolTip("Writes the settings with every limit named, also those left at the first choice")
        self.save.clicked.connect(self._choose_target)
        row.addWidget(self.save)
        limits_layout.addLayout(row)
        self.tabs.addTab(limits, "Limits")
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(QFont("Consolas", 9))
        self.tabs.addTab(self.text, "Settings file (all settings, as text)")
        layout.addWidget(self.tabs, 1)

        row = QHBoxLayout()
        column = QVBoxLayout()
        column.addWidget(QLabel("Raw files to process:"))
        self.raw = QListWidget()
        self.raw.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.raw.setMaximumHeight(90)
        column.addWidget(self.raw)
        row.addLayout(column, 1)
        column = QVBoxLayout()
        add = QPushButton("Add...")
        add.clicked.connect(self._choose_raw)
        column.addWidget(add)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove_raw)
        column.addWidget(remove)
        column.addStretch(1)
        row.addLayout(column)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Folder for the results:"))
        self.output = QLineEdit()
        self.output.setPlaceholderText("as the settings file says, else next to each raw file")
        row.addWidget(self.output, 1)
        choose = QPushButton("Choose...")
        choose.clicked.connect(self._choose_output)
        row.addWidget(choose)
        layout.addLayout(row)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("What a run reports appears here. A long list of files is better run with 'fairtof process': "
                                    "this window waits while a file is processed.")
        self.log.setMaximumHeight(130)
        layout.addWidget(self.log)
        row = QHBoxLayout()
        row.addStretch(1)
        self.run = QPushButton("Agree and process")
        self.run.clicked.connect(self.process)
        row.addWidget(self.run)
        self.view = QPushButton("Open the result in the viewer")
        self.view.clicked.connect(self.open_result)
        row.addWidget(self.view)
        layout.addLayout(row)

        self.add_raw(raw_files)
        self._buttons()
        if settings is not None:
            self.load_settings(settings)

    # ── settings and limits ──────────────────────────────────────────────────

    def load_settings(self, path):
        """Read the settings file ``path`` and show it; raises ValueError if it is not in order (what was shown then stays)."""
        config = load_config(path)
        peaks = load_peak_list(config)
        self.config = config
        QSettings("fairtof", "viewer").setValue("settings", str(config.path.resolve()))
        self.settings_path.setText(str(config.path))
        self.text.setPlainText(config.text)
        parts = [f"Instrument: {config.instrument or 'not named'}; reagent ion: {config.reagent_ion or 'not named'}.",
                 f"Peak table {config.peak_table.name}: {len(peaks)} peaks are fitted, {len(peaks.unused)} rows are switched off."]
        who = config.metadata.get("pi") or config.metadata.get("contact")
        parts.append(f"Contact: {who}." if who else "No contact person is named (settings: [metadata] pi, contact).")
        if peaks.notes:
            parts.append(f"{len(peaks.notes)} notes on the table (see 'fairtof peaks').")
        if config.library:
            names = [item.name for item in config.library]
            parts.append(f"Ion library: {', '.join(names)}." if len(names) < 3 else f"Ion library: {len(names)} files.")
        self.summary.setText(" ".join(parts))
        self._fill()

    def _fill(self):
        """Fill the table of limits from the settings as loaded."""
        if self.config is None:
            return
        values = self.config.limit_values
        self.table.blockSignals(True)
        self.table.setRowCount(sum(len(settings) for settings in LIMIT_SETTINGS.values()))
        row = 0
        for section, settings in LIMIT_SETTINGS.items():
            for key, (default, meaning) in settings.items():
                for column, text in enumerate((f"[{section}] {SECTION_TITLES[section]}", key, f"{values[section][key]:g}",
                                               f"{default:g}", meaning)):
                    item = QTableWidgetItem(text)
                    if column != VALUE:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(row, column, item)
                self.table.item(row, VALUE).setData(Qt.ItemDataRole.UserRole, (section, key))
                row += 1
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self._value_edited()

    def values(self):
        """Return the limits as the table shows them, {section: {setting: number}}; raises ValueError naming what cannot be read."""
        found = {section: {} for section in LIMIT_SETTINGS}
        for row in range(self.table.rowCount()):
            item = self.table.item(row, VALUE)
            section, key = item.data(Qt.ItemDataRole.UserRole)
            try:
                found[section][key] = read_number(item.text(), whole=isinstance(LIMIT_SETTINGS[section][key][0], int))
            except ValueError:
                kind = "a whole number" if isinstance(LIMIT_SETTINGS[section][key][0], int) else "a number"
                raise ValueError(f"'{key}' in [{section}]: '{item.text()}' is not {kind}") from None
        return found

    def changed(self):
        """Return the limits that differ from the settings file as [(section, setting, value in the file, value in the table)]."""
        loaded, shown = self.config.limit_values, self.values()
        return [(section, key, loaded[section][key], value) for section, settings in shown.items()
                for key, value in settings.items() if value != loaded[section][key]]

    def _value_edited(self, *_):
        """Say how the table differs from the settings file and from the first choices; mark the values that differ."""
        if self.config is None:
            return
        self.table.blockSignals(True)
        apart = 0
        for row in range(self.table.rowCount()):
            item = self.table.item(row, VALUE)
            section, key = item.data(Qt.ItemDataRole.UserRole)
            try:
                differs = read_number(item.text()) != LIMIT_SETTINGS[section][key][0]
            except ValueError:
                differs = True
            font = item.font()
            font.setBold(differs)  # with the column 'First choice' beside it, so not told by the look alone
            item.setFont(font)
            apart += differs
        self.table.blockSignals(False)
        try:
            unsaved = len(self.changed())
            problem = ""
        except ValueError as failure:
            unsaved, problem = 0, str(failure)
        self.state.setText(problem or (f"{apart} of {self.table.rowCount()} limits differ from the first choice (bold)."
                                       + (f" {unsaved} changed here and not saved yet." if unsaved else "")))
        self._buttons()

    def save_settings(self, target):
        """Write the settings with the limits of the table to ``target`` and load them; raises ValueError if they are not in order.

        Every limit is written, also those at the first choice: the file then names all of them.
        """
        target = Path(target)
        text = with_limits(self.config.text, self.values())
        source = self.config.path.resolve()
        if target.resolve().parent != source.parent and relative_paths(text):
            raise ValueError(f"the settings name files from their own folder ({', '.join(relative_paths(text))}): "
                             f"save them in {source.parent}")
        check = target.with_name(target.name + ".check")  # tested under another name first: a file in order is not replaced by one that is not
        check.write_text(text, encoding="utf-8")
        try:
            load_config(check)
        finally:
            check.unlink()
        target.write_text(text, encoding="utf-8")
        self.load_settings(target)

    # ── the run ──────────────────────────────────────────────────────────────

    def add_raw(self, paths):
        """Put raw files on the list; one that is on it already is not added again."""
        listed = {self.raw.item(row).text() for row in range(self.raw.count())}
        for path in paths:
            if str(path) not in listed:
                self.raw.addItem(str(path))
                listed.add(str(path))
        self._buttons()

    def process(self):
        """Process the raw files with the settings file as loaded; returns the result files (none if the run did not start)."""
        self.results = []
        try:
            unsaved = self.changed()
        except ValueError as problem:
            self._say(str(problem))
            return []
        if unsaved:
            self._say("Limits were changed here and are not saved: " + ", ".join(
                f"{key} in [{section}] {was:g} -> {now:g}" for section, key, was, now in unsaved)
                + ". Save them as a settings file first, or go back to the settings file.")
            return []
        config = load_config(self.config.path)  # read again: the file may have been changed since
        output = self.output.text().strip() or None
        files = [Path(self.raw.item(row).text()) for row in range(self.raw.count())]
        self._say(f"Settings: {config.path}")
        self.run.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for raw_path in files:
                self._say(f"{raw_path.name}: processing ...")
                try:
                    done = process_file(raw_path, config, output)
                except Exception as problem:  # one bad file must not stop the others
                    self._say(f"{raw_path.name}: FAILED: {type(problem).__name__}: {problem}")
                    continue
                self.results.append(done.result)
                self._say(f"{raw_path.name}: {done.n_spectra} spectra of {done.time_resolution:.3g} s, {done.n_peaks} peaks, {done.seconds:.0f} s; "
                          f"{done.n_doubtful} doubtful peaks, {done.n_unexplained} places with unexplained signal -> {done.result}")
                self._say(f"  {done.delivery}")
                for check in done.checks:
                    if check.passed is False:
                        self._say(f"  look at: {check.step}: {check.question} {check.result} (limit {check.limit})")
        finally:
            QApplication.restoreOverrideCursor()
        self._say(f"{len(self.results)} of {len(files)} files processed.")
        self._buttons()
        return list(self.results)

    def open_result(self):
        """Show the last result of the run in the viewer (the one this window was opened from, or a new one)."""
        if not self.results:
            return None
        from fairtof.viewer.window import Viewer

        if self.viewer is None:
            self.viewer = Viewer()
        self.viewer.load(self.results[-1])
        self.viewer.show()
        self.viewer.raise_()
        return self.viewer

    def _say(self, text):
        self.log.appendPlainText(text)
        QApplication.processEvents()  # the line is seen before the next file is processed

    def _buttons(self):
        loaded = self.config is not None
        self.save.setEnabled(loaded)
        self.undo.setEnabled(loaded)
        self.run.setEnabled(loaded and self.raw.count() > 0)
        self.view.setEnabled(bool(self.results))

    # ── dialogs ──────────────────────────────────────────────────────────────

    def _warn(self, text):
        QMessageBox.warning(self, "FAIRTOF", text)

    def _choose_settings(self):
        start = str(QSettings("fairtof", "viewer").value("settings", "") or "")
        path, _ = QFileDialog.getOpenFileName(self, "Settings file", start, "settings files (*.toml)")
        if path:
            try:
                self.load_settings(path)
            except (ValueError, OSError) as problem:
                self._warn(str(problem))

    def _choose_target(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save settings as", str(self.config.path), "settings files (*.toml)")
        if path:
            try:
                self.save_settings(path)
            except (ValueError, OSError) as problem:
                self._warn(str(problem))

    def _choose_raw(self):
        start = str(QSettings("fairtof", "viewer").value("raw_folder", "") or "")
        paths, _ = QFileDialog.getOpenFileNames(self, "Raw files", start, "TofDaq files (*.h5)")
        if paths:
            QSettings("fairtof", "viewer").setValue("raw_folder", str(Path(paths[0]).parent))
            self.add_raw(paths)

    def _remove_raw(self):
        for item in self.raw.selectedItems():
            self.raw.takeItem(self.raw.row(item))
        self._buttons()

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Folder for the results", self.output.text())
        if path:
            self.output.setText(path)
