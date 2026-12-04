"""A library of known ions: the reference that left-over signal is looked up in.

A peak list says what is fitted in a file. A library is larger: every ion that has
been identified with this kind of ionisation, in any experiment and on any
instrument. It is not fitted. Where the fit leaves signal unexplained, the ions of
the library that lie at that mass are named first, before formulas are made up
from the mass alone (see `diagnostics.unexplained_signal`).

Whether an ion of the library can be fitted in a given file is a separate question:
it depends on the resolution of the instrument and on what else lies beside it.
A library made on an instrument of higher resolution holds many ions that another
instrument cannot tell apart.

Two kinds of files are read: peak lists of Tofware (text with tabs between columns,
with the columns ``ion``, ``x0`` and ``sumFormula``) and peak evaluation tables as
`peaklist.read_peak_table` reads them (then every row counts, switched on or off).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fairtof.peaklist import ion_mass, read_peak_table


@dataclass(frozen=True)
class Library:
    """Known ions in order of m/z.

    formulas, masses : ion formula and exact m/z of each ion (computed from the formula).
    sources : for each ion, the names of the files that list it.
    files : the files that were read.
    notes : rows that were left out, and why.
    """

    formulas: tuple
    masses: np.ndarray
    sources: tuple
    files: tuple = ()
    notes: tuple = ()

    def __len__(self):
        return len(self.formulas)

    def near(self, mass, tolerance):
        """Return the ions within ``tolerance`` (in m/z) of ``mass`` as (formula, m/z, deviation in ppm), closest first."""
        first, last = np.searchsorted(self.masses, [mass - tolerance, mass + tolerance], side="left")
        found = [(self.formulas[k], float(self.masses[k]), float((self.masses[k] / mass - 1.0) * 1e6))
                 for k in range(first, last) if abs(self.masses[k] - mass) <= tolerance]
        return sorted(found, key=lambda item: abs(item[2]))

    def alternatives(self, mass, width, fitted=()):
        """Return the ions within ``width`` of ``mass`` that are not fitted, as ((formula, deviation in ppm), ...), closest first.

        ``fitted`` are the m/z of the fitted peaks, the peak at ``mass`` among them. An
        ion of the library at one of them (within 1 ppm) has a peak of its own and is
        not named. What is named cannot be told from the peak at this resolution: the
        signal of the peak is that of all of them together.
        """
        fitted = np.asarray(list(fitted) + [mass], dtype=float)
        return tuple((formula, ppm) for formula, ion, ppm in self.near(mass, width)
                     if np.min(np.abs(fitted / ion - 1.0)) > 1e-6)


def alternatives_text(found):
    """Write what `Library.alternatives` returns as text: "C6H6N+ (-137 ppm), C3H10NO2+ (+93 ppm)"."""
    return ", ".join(f"{formula} ({ppm:+.0f} ppm)" for formula, ppm in found)


def _tofware_rows(path, rows, max_ppm):
    """Yield (formula, mass) or a note (text) for each row of a Tofware peak list."""
    header = rows[0]
    ion_at, mass_at, sum_at = (header.index(column) for column in ("ion", "x0", "sumFormula"))
    charge_at = header.index("charge") if "charge" in header else None
    for number, row in enumerate(rows[1:], start=2):
        if len(row) <= max(ion_at, mass_at, sum_at) or not row[sum_at]:
            continue  # empty line, or a peak that was fitted without knowing what it is
        name = row[ion_at]
        sign = name[-1:] if name[-1:] in ("+", "-") else ""
        if not sign and charge_at is not None and len(row) > charge_at:
            sign = {"1": "+", "-1": "-"}.get(row[charge_at], "")
        if not sign:
            yield f"{path.name} line {number}: {name} left out, its charge is not given"
            continue
        formula = row[sum_at] + sign
        try:
            mass, listed = ion_mass(formula), float(row[mass_at])
        except ValueError as problem:
            yield f"{path.name} line {number}: {name} left out ({problem})"
            continue
        if abs(listed / mass - 1.0) * 1e6 > max_ppm:
            yield (f"{path.name} line {number}: {name} left out, the list says m/z {row[mass_at]} "
                   f"but {formula} is {mass:.6f}")
            continue
        yield formula, mass


def read_library(paths, max_ppm=5.0):
    """Read ion libraries from one or more files and return them as one `Library`.

    An ion that several files list (same m/z within 1 ppm) is kept once, written as
    in the first of them. The m/z of every ion is computed from its formula. A row
    is left out, with a note, if its formula cannot be read, if the m/z the file
    gives differs from that of the formula by more than ``max_ppm``, or if it has no
    formula in a peak evaluation table. Rows of a Tofware list without a sum formula
    are peaks that nobody has identified; they are skipped without a note.
    """
    paths = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(path) for path in paths]
    found, notes = [], []  # found: (mass, formula, file name)
    for path in paths:
        with open(path, encoding="latin1", newline="") as stream:
            text = stream.read()
        first = text.split("\n", 1)[0].rstrip("\r").split("\t")
        if {"ion", "x0", "sumFormula"} <= set(first):
            rows = [[cell.strip() for cell in row] for row in csv.reader(text.splitlines(), delimiter="\t")]
            for item in _tofware_rows(path, rows, max_ppm):
                if isinstance(item, str):
                    notes.append(item)
                else:
                    found.append((item[1], item[0], path.name))
        elif any(line.startswith("Evaluate") for line in text.splitlines()[:50]):
            table = read_peak_table(path, mode=1)
            for peak in table.peaks + table.unused:
                try:
                    mass = ion_mass(peak.formula)
                except ValueError as problem:
                    notes.append(f"{path.name}: {peak.name} left out ({problem})")
                    continue
                try:
                    listed = float(peak.columns["m_peak"])
                except (KeyError, ValueError):
                    listed = peak.mass
                if abs(listed / mass - 1.0) * 1e6 > max_ppm:
                    notes.append(f"{path.name}: {peak.name} left out, formula {peak.formula} and the mass of the table disagree")
                    continue
                found.append((mass, peak.formula, path.name))
        else:
            raise ValueError(f"{path}: neither a Tofware peak list (columns ion, x0, sumFormula) nor a peak evaluation table")
    found.sort(key=lambda item: item[0])  # stable: among equal masses the first file stays first
    formulas, masses, sources = [], [], []
    for mass, formula, source in found:
        if masses and abs(mass / masses[-1] - 1.0) * 1e6 <= 1.0:
            if source not in sources[-1]:
                sources[-1].append(source)
            continue
        formulas.append(formula)
        masses.append(mass)
        sources.append([source])
    return Library(tuple(formulas), np.array(masses, dtype=float), tuple(tuple(names) for names in sources),
                   tuple(paths), tuple(notes))
