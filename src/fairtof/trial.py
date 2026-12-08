"""Trying a change to the peak list without touching the peak table.

Looking through a processed file one finds things to change: signal that no peak
of the list explains, an entry of the table that is switched off but clearly
there, a listed peak that is not there. Such a change is first *tried*: a copy
of the peak table is written with the changes (`apply_changes`), together with a
copy of the settings that points to it (`write_trial`), the raw file is processed
again into a folder of its own (`run_trial`), and the two results are compared
(`effect`). The peak table itself is never written to. Whoever is responsible
for it takes the change over by hand, or not.

A change is one of three (`Change`):

- "switch on": a row of the table that is switched off is fitted,
- "add": an ion given by its formula is fitted (a new row; if the table has a
  row for it that is switched off, that row is switched on instead),
- "switch off": a row of the table is no longer fitted.

A better fit is not by itself a better peak list: every added peak takes up
signal. `effect` therefore also gives, for each added peak, what the review of
the trial says about it (for instance that it cannot be told from its neighbour).
"""

from __future__ import annotations

import csv
import re
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from fairtof.config import load_config
from fairtof.export import file_sha256
from fairtof.peaklist import ion_mass
from fairtof.process import process_file

ACTIONS = ("switch on", "add", "switch off")
TABLE_NAME, SETTINGS_NAME, CHANGES_NAME = "peak_table_trial.csv", "settings_trial.toml", "changes.txt"


@dataclass(frozen=True)
class Change:
    """One change to try: ``action`` (one of `ACTIONS`) on ``what`` (a name of the table, or a formula for "add")."""

    action: str
    what: str
    reason: str = ""

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError(f"unknown change {self.action!r}: must be one of {', '.join(ACTIONS)}")
        if not self.what.strip():
            raise ValueError("a change needs the name or formula it is about")

    def __str__(self):
        return f"{self.action} {self.what}"


def proposals(suggestions, reason=""):
    """Return the changes that the suggestions for one place of unexplained signal amount to.

    ``suggestions`` is the text of the result file ("switched off in the table:
    A, B; isotope peak of C; CH4NO+ (-46 ppm, library), ..."): entries that are switched
    off become "switch on", formulas become "add". An isotope peak of a fitted
    ion is no proposal: it is fitted already. Nor is anything proposed for the echo
    of a strong peak: no ion lies there.
    """
    found = []
    if any(part.strip().startswith("echo of") for part in suggestions.split(";")):
        return found
    for part in suggestions.split(";"):
        part = part.strip()
        if part.startswith("switched off in the table:"):
            names = [name.strip().removeprefix("switched off in the table:").strip() for name in part.split(",")]
            found += [Change("switch on", name, reason) for name in names if name]
        elif not part.startswith("isotope peak of"):
            found += [Change("add", formula, f"{reason} ({ppm} ppm{known})".strip())
                      for formula, ppm, known in re.findall(r"(\S+\+) \(([+-]?\d+) ppm(, library)?\)", part)]
    return found


def apply_changes(table, changes, target, mode=1):
    """Write a copy of the peak table ``table`` with ``changes`` to ``target``; return a note on each change.

    ``mode`` is the value of the column "Evaluate" that means "fit this row" (see
    `peaklist.read_peak_table`). Only that column of the rows concerned is changed
    and rows for added ions are put at the end; every other character of the table
    is copied as it is. A new row holds name, formula and m/z; the other columns
    (sensitivity and so on) are left empty, because nothing is known about them.

    A change that cannot be made (no such row, a formula that cannot be read) is
    a ValueError, and nothing is written.
    """
    table, target = Path(table), Path(target)
    if target.resolve() == table.resolve():
        raise ValueError("a trial is never written over the peak table itself")
    with open(table, encoding="latin1", newline="") as stream:
        text = stream.read()
    lines = text.splitlines(keepends=True)
    rows = [next(csv.reader([line.rstrip("\r\n")], delimiter=";"), []) for line in lines]
    header_at = next((i for i, row in enumerate(rows) if row and row[0].strip() == "Evaluate"), None)
    if header_at is None:
        raise ValueError(f"{table}: no header line starting with 'Evaluate'")
    header = [cell.strip() for cell in rows[header_at]]
    name_at, formula_at, mass_at = (header.index(column) for column in ("Compound", "Formula", "m_peak"))
    on, off = str(mode), "0" if mode != 0 else "-1"

    def is_on(row):
        try:
            return int(float(row[0])) == mode
        except ValueError:
            return False

    def mass_of(row):
        try:
            return ion_mass(row[formula_at].strip())
        except ValueError:
            try:
                return float(row[mass_at])
            except ValueError:
                return np.nan

    body = [i for i in range(header_at + 1, len(rows)) if len(rows[i]) > max(name_at, formula_at, mass_at) and any(rows[i])]
    state = {i: is_on(rows[i]) for i in body}      # as it will be; several changes may concern one row
    added, notes = [], []
    for change in changes:
        what = change.what.strip()
        if change.action == "add":
            mass = ion_mass(what)                  # ValueError if the formula cannot be read
            same = [i for i in body if abs(mass_of(rows[i]) / mass - 1.0) <= 1e-6]
            if any(state[i] for i in same) or any(abs(m / mass - 1.0) <= 1e-6 for _, _, m in added):
                fitted = next((rows[i][name_at].strip() for i in same if state[i]), what)
                notes.append(f"{change}: nothing to do, the ion is fitted already ({fitted})")
            elif same:
                state[same[0]] = True
                notes.append(f"{change}: row {rows[same[0]][name_at].strip()} of the table switched on (line {same[0] + 1})")
            else:
                taken = {rows[i][name_at].strip() for i in body} | {name for name, _, _ in added}
                name = base = f"{what.rstrip('+')}_{mass:.0f}"
                count = 1
                while name in taken:
                    count += 1
                    name = f"{base}_{count}"
                added.append((name, what, mass))
                notes.append(f"{change}: new row {name} at m/z {mass:.5f}")
        else:
            wanted = change.action == "switch on"
            named = [i for i in body if rows[i][name_at].strip() == what]
            if not named:
                raise ValueError(f"{change}: the table has no row called {what} (ions named in the settings are not rows "
                                 f"of the table and cannot be changed here)")
            concerned = [i for i in named if state[i] != wanted]
            if not concerned:
                notes.append(f"{change}: nothing to do, it is switched {'on' if wanted else 'off'} already")
                continue
            state[concerned[0]] = wanted
            notes.append(f"{change}: line {concerned[0] + 1} of the table")

    for i in body:
        if state[i] != is_on(rows[i]):
            first = lines[i].split(";", 1)
            lines[i] = (on if state[i] else off) + ";" + first[1]
    ending = "\r\n" if "\r\n" in text else "\n"
    if added and lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += ending
    for name, formula, mass in added:
        cells = [""] * len(header)
        cells[0], cells[name_at], cells[formula_at], cells[mass_at] = on, name, formula, f"{mass:.6f}"
        if "Remarks" in header:
            cells[header.index("Remarks")] = "added in a trial with fairtof"
        lines.append(";".join(cells) + ending)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="latin1", newline="") as stream:
        stream.write("".join(lines))
    return notes


def find_nearby(name, folder, sha256=None, levels=3):
    """Look for the file ``name`` in ``folder``, the folders above it and their subfolders; return its path or None.

    With ``sha256`` only a file with that checksum counts: the very file that
    was processed, not another of the same name.
    """
    folder = Path(folder).resolve()
    for base in [folder, *list(folder.parents)[:levels]]:
        places = [base]
        try:
            places += sorted(p for p in base.iterdir() if p.is_dir())
        except OSError:
            pass
        for place in places:
            candidate = place / name
            try:
                if candidate.is_file() and (sha256 is None or file_sha256(candidate) == sha256):
                    return candidate
            except OSError:
                continue
    return None


def new_trial_folder(result_path, kind="trial"):
    """Return a folder for a trial on ``result_path`` that does not exist yet: next to it, numbered.

    ``kind`` is the word in its name: ``<raw name>.trial_1``.
    """
    result_path = Path(result_path)
    stem = result_path.name.removesuffix(".nc").removesuffix(".fairtof")
    number = 1
    while (result_path.parent / f"{stem}.{kind}_{number}").exists():
        number += 1
    return result_path.parent / f"{stem}.{kind}_{number}"


def write_trial(settings, changes, folder):
    """Write the trial peak table and trial settings into ``folder``; return (path of the trial settings, notes).

    ``settings`` is the settings file the result came from. The trial settings
    are its text with the path of the peak table replaced. A list of the changes
    (`CHANGES_NAME`) is written beside them.
    """
    changes = list(changes)
    if not changes:
        raise ValueError("no changes to try")
    config = load_config(settings)
    folder = Path(folder)
    notes = apply_changes(config.peak_table, changes, folder / TABLE_NAME, config.peak_table_mode)
    start = re.search(r"^\[peak_table\]\s*$", config.text, flags=re.MULTILINE)
    following = re.search(r"^\[[^\]]+\]\s*$", config.text[start.end():], flags=re.MULTILINE) if start else None
    stop = start.end() + following.start() if following else len(config.text)
    line = re.compile(r"^[ \t]*path[ \t]*=.*$", flags=re.MULTILINE).search(config.text, start.end(), stop) if start else None
    if line is None:
        raise ValueError(f"{config.path}: no path of the peak table found in [peak_table]")
    text = (config.text[:line.start()] + f'path = "{TABLE_NAME}"   # trial copy of {config.peak_table.name}'
            + config.text[line.end():])
    # The trial settings lie in another folder: a library named relative to the settings is named in full.
    library = re.compile(r"^[ \t]*library[ \t]*=[ \t]*(\[[^\]]*\]|.*)$", flags=re.MULTILINE).search(text, start.end())
    if library is not None and config.library:
        paths = ", ".join(f'"{item.resolve().as_posix()}"' for item in config.library)
        text = text[:library.start()] + f"library = [{paths}]" + text[library.end():]
    trial_settings = folder / SETTINGS_NAME
    trial_settings.write_text(text, encoding="utf-8")
    if load_config(trial_settings).peak_table.resolve() != (folder / TABLE_NAME).resolve():
        raise ValueError(f"{config.path}: the path of the peak table could not be replaced")
    (folder / CHANGES_NAME).write_text(
        f"Trial changes to the peak table {config.peak_table.name} (sha256 {file_sha256(config.peak_table)})\n"
        f"settings: {config.path.name}\n\n" + "\n".join(
            f"{change}" + (f"   [{change.reason}]" if change.reason else "") + f"\n    -> {note.split(': ', 1)[1]}"
            for change, note in zip(changes, notes)) + "\n", encoding="utf-8")
    return trial_settings, notes


def run_trial(raw_file, trial_settings, folder=None):
    """Process ``raw_file`` with the trial settings into ``folder`` (default: that of the settings); return the result path.

    The trial is kept out of the instrument history, and no report is written.
    """
    trial_settings = Path(trial_settings)
    config = replace(load_config(trial_settings), history=False)
    return process_file(raw_file, config, folder or trial_settings.parent, report=False).result


def _not_reproduced(result):
    unit = result.unit_mass
    if not unit:
        return float("nan")
    weight = unit["signal"] * unit["listed"] * ~unit["source"]
    return float(np.sum(weight * unit["share_not_reproduced"]) / np.sum(weight)) if np.sum(weight) > 0 else float("nan")


def effect(before, after):
    """Compare a result with its trial; both are `results.Result`.

    Returns a dict: "not_reproduced" is the share of the signal at unit masses
    with listed peaks that the fit does not reproduce, as (before, after);
    "rows" has one dict for each unit mass whose fitted peaks differ, with
    "unit_mass", "signal", "before", "after" (share not reproduced there),
    "added" and "removed" (texts naming the peaks, with ions per second and, for
    added peaks, the remarks of the review) and "kept" (the peaks fitted in both,
    with ions per second before and in the trial: what a new neighbour took from
    them); "unexplained" is the number of
    places with left-over signal as (before, after).
    """
    def peaks(result, unit_mass):
        return set(result.peaks_at(unit_mass))

    def share(result, unit_mass):
        unit = result.unit_mass
        at = np.flatnonzero(unit["mass"] == unit_mass) if unit else []
        return (float(unit["signal"][at[0]]), float(unit["share_not_reproduced"][at[0]])) if len(at) else (float("nan"),) * 2

    def told(result, name):
        k = result.index(name)
        remark = f", {result.remarks[k]}" if result.remarks[k] else ""
        return f"{name} ({result.mean_cps[k]:.3g} cps{remark})"

    changed = set(before.names) ^ set(after.names)
    units = sorted({int(np.floor(result.masses[result.index(name)] + 0.3))
                    for result in (before, after) for name in changed if name in result.names})
    rows = []
    for unit_mass in units:
        signal, was = share(before, unit_mass)
        _, now = share(after, unit_mass)
        rows.append({
            "unit_mass": unit_mass, "signal": signal, "before": was, "after": now,
            "added": "; ".join(told(after, name) for name in sorted(peaks(after, unit_mass) - peaks(before, unit_mass))),
            "removed": "; ".join(told(before, name) for name in sorted(peaks(before, unit_mass) - peaks(after, unit_mass))),
            "kept": "; ".join(f"{name}: {before.mean_cps[before.index(name)]:.3g} cps before, "
                              f"{after.mean_cps[after.index(name)]:.3g} in the trial"
                              for name in sorted(peaks(before, unit_mass) & peaks(after, unit_mass))),
        })
    return {"not_reproduced": (_not_reproduced(before), _not_reproduced(after)), "rows": rows,
            "unexplained": (len(before.unexplained), len(after.unexplained))}


def settings_changed(result, settings, ignore=("extend",)):
    """Return True if the settings file ``settings`` no longer says what the settings stored in the result say.

    The sections ``ignore`` are not compared: the limits of a proposal (see
    `fairtof.extend`) have no part in processing a file and may be changed after it.
    """
    stored = str(result.attributes.get("settings", ""))

    def read(text):
        return {section: content for section, content in tomllib.loads(text).items() if section not in ignore}

    try:
        return read(stored) != read(Path(settings).read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError):
        return True
