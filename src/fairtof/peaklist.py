"""Peak lists and exact masses of ion formulas.

A peak list names the ions to fit. The mass of each ion is computed from its
formula; a mass typed into a table is used only where there is no usable formula,
and every such case is recorded in the list's notes.

Planned: isotope patterns per formula and automatic peak lists with formula
assignment.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field

import numpy as np

ELECTRON_MASS = 0.000548579909

# Masses in u of the most abundant isotope (plain symbol) and of named isotopes
# (written in brackets in a formula, e.g. [18O]). Source: AME2020 atomic mass evaluation.
ISOTOPE_MASS = {
    "H": 1.00782503190, "2H": 2.01410177784, "D": 2.01410177784,
    "C": 12.0, "13C": 13.00335483534,
    "N": 14.00307400425, "15N": 15.00010889827,
    "O": 15.99491461926, "17O": 16.99913175595, "18O": 17.99915961214,
    "F": 18.99840316207,
    "Si": 27.97692653442, "29Si": 28.97649466434, "30Si": 29.973770137,
    "P": 30.97376199768,
    "S": 31.97207117354, "33S": 32.97145890862, "34S": 33.967867011,
    "Cl": 34.968852682, "35Cl": 34.968852682, "37Cl": 36.965902573,
    "Fe": 55.934935537, "54Fe": 53.939608189, "56Fe": 55.934935537, "57Fe": 56.935391950, "58Fe": 57.933273575,
    "Br": 78.9183376, "79Br": 78.9183376, "81Br": 80.9162882,
    "I": 126.9044726,
}

_TOKEN = re.compile(r"\[(\d*[A-Z][a-z]?)\](\d*)|([A-Z][a-z]?)(\d*)")


def ion_mass(formula):
    """Return the exact m/z of a singly charged ion formula such as "C3H7O+" or "H3[18O]+".

    Isotopes other than the most abundant one are written in brackets. The formula
    must end in "+" or "-"; the electron mass is subtracted or added accordingly.
    """
    text = formula.strip()
    if text[-1:] not in "+-" or not text[:-1]:
        raise ValueError(f"ion formula must end in + or -: {formula!r}")
    body, charge = text[:-1], text[-1]
    total, position = 0.0, 0
    for match in _TOKEN.finditer(body):
        if match.start() != position:
            break
        symbol, count = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
        if symbol not in ISOTOPE_MASS:
            raise ValueError(f"unknown element or isotope {symbol!r} in {formula!r}")
        total += ISOTOPE_MASS[symbol] * (int(count) if count else 1)
        position = match.end()
    if position != len(body):
        raise ValueError(f"cannot read {formula!r} at {body[position:]!r}")
    return total - ELECTRON_MASS if charge == "+" else total + ELECTRON_MASS


@dataclass(frozen=True)
class Peak:
    """One entry of a peak list.

    name : label of the peak, unique within a list.
    formula : ion formula, or "" if none is known.
    mass : m/z used for fitting.
    columns : all columns of the table row the peak came from, as text (empty for
        peaks added by formula).
    """

    name: str
    formula: str
    mass: float
    columns: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PeakList:
    """Peaks to fit, in order of m/z, with notes on anything unusual met while building the list."""

    peaks: tuple
    notes: tuple = ()

    @property
    def names(self):
        return [peak.name for peak in self.peaks]

    @property
    def masses(self):
        return np.array([peak.mass for peak in self.peaks])

    def __len__(self):
        return len(self.peaks)

    def with_ions(self, formulas, same_ppm=1.0):
        """Return a list that also holds the ions in ``formulas``, named by their formula.

        An ion whose mass is already listed (within ``same_ppm``) is not added again.
        Use it for ions that must be fitted whatever the table says, such as the
        primary-ion isotopes and the mass calibrants.
        """
        peaks, notes = list(self.peaks), list(self.notes)
        for formula in formulas:
            mass = ion_mass(formula)
            twins = [p.name for p in peaks if abs(p.mass / mass - 1.0) * 1e6 <= same_ppm]
            if twins:
                notes.append(f"{formula} not added: same m/z as {twins[0]}")
            else:
                peaks.append(Peak(formula, formula, mass))
        return PeakList(tuple(sorted(peaks, key=lambda p: p.mass)), tuple(notes))


def read_peak_table(path, mode=1, tolerance_ppm=50.0):
    """Read a peak evaluation table of the IDL PTR-ToF software.

    The file is text with ";" between columns. Lines before the header are ignored;
    the header is the line whose first column is "Evaluate". Columns used:
    ``Evaluate`` (0: skip the row, otherwise the reagent-ion mode in which to use it:
    1 for H3O+, 2 for NO+), ``Compound`` (the name), ``Formula`` and ``m_peak``.
    Rows whose ``Evaluate`` equals ``mode`` are returned.

    The mass of a peak is computed from its formula. The table's ``m_peak`` is used
    instead, and a note is made, if the formula cannot be read or if the two differ
    by more than ``tolerance_ppm`` (then one of them is wrong and the row needs
    checking). Smaller differences are noted for those above 2 ppm.
    """
    with open(path, encoding="latin1", newline="") as stream:
        rows = [[cell.strip() for cell in row] for row in csv.reader(stream, delimiter=";")]
    header_at = next((i for i, row in enumerate(rows) if row and row[0] == "Evaluate"), None)
    if header_at is None:
        raise ValueError(f"{path}: no header line starting with 'Evaluate'")
    header = rows[header_at]
    missing = {"Compound", "Formula", "m_peak"} - set(header)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    peaks, notes, seen = [], [], {}
    for number, row in enumerate(rows[header_at + 1 :], start=header_at + 2):
        if not any(row):
            continue
        columns = dict(zip(header, row))
        try:
            use = int(float(columns["Evaluate"])) == mode
            table_mass = float(columns["m_peak"])
        except ValueError:
            notes.append(f"line {number} skipped: Evaluate or m_peak is not a number")
            continue
        if not use:
            continue
        name, formula = columns["Compound"], columns["Formula"]
        try:
            mass = ion_mass(formula)
        except ValueError as problem:
            mass = table_mass
            notes.append(f"{name}: table mass {table_mass} used ({problem})")
        else:
            difference = (table_mass / mass - 1.0) * 1e6
            if abs(difference) > tolerance_ppm:
                notes.append(f"{name}: formula {formula} gives {mass:.6f} but the table says {table_mass}; "
                             f"table mass used, check this row")
                mass = table_mass
            elif abs(difference) > 2.0:
                notes.append(f"{name}: table mass {table_mass} is {difference:+.1f} ppm from {formula}; "
                             f"formula mass {mass:.6f} used")
        if name in seen:
            notes.append(f"{name}: name occurs more than once (lines {seen[name]} and {number})")
        seen[name] = number
        peaks.append(Peak(name, formula, mass, columns))
    peaks.sort(key=lambda p: p.mass)
    for first, second in zip(peaks, peaks[1:]):
        if abs(second.mass / first.mass - 1.0) * 1e6 <= 1.0:
            notes.append(f"{first.name} and {second.name} have the same m/z and cannot be fitted separately")
    return PeakList(tuple(peaks), tuple(notes))
