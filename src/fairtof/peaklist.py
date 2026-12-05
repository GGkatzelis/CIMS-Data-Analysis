"""Peak lists and exact masses of ion formulas.

A peak list names the ions to fit. The mass of each ion is computed from its
formula; a mass typed into a table is used only where there is no usable formula,
and every such case is recorded in the list's notes.

Planned: isotope patterns per formula and automatic peak lists with formula
assignment.
"""

from __future__ import annotations

import csv
import itertools
import re
from dataclasses import dataclass, field

import numpy as np

ELECTRON_MASS = 0.000548579909

# Masses in u of the most abundant isotope (plain symbol) and of named isotopes
# (written in brackets in a formula, e.g. [18O]). Source: AME2020 atomic mass evaluation.
# A metal written without a mass number is its most abundant isotope (e.g. Ni is 58Ni, Mo is 98Mo).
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
    "K": 38.9637064864, "Ca": 39.962590863,
    "Al": 26.98153853, "Ti": 47.94794198, "Cr": 51.94050623, "Mn": 54.93804391,
    "Co": 58.93319429, "Ni": 57.93534241, "Cu": 62.92959772, "Zn": 63.92914201, "Mo": 97.90540482,
    "Fe": 55.934935537, "54Fe": 53.939608189, "56Fe": 55.934935537, "57Fe": 56.935391950, "58Fe": 57.933273575,
    "Br": 78.9183376, "79Br": 78.9183376, "81Br": 80.9162882,
    "I": 126.9044726,
}

# Heavier stable isotopes of each element as (name in ISOTOPE_MASS, abundance relative
# to the lightest, most abundant isotope). Source: IUPAC representative isotopic
# compositions. Elements not listed here (F, P, I) have one stable isotope; for
# others (e.g. Fe) no isotope peaks are generated.
HEAVY_ISOTOPES = {
    "H": [("2H", 0.000115 / 0.999885)],
    "C": [("13C", 0.0107 / 0.9893)],
    "N": [("15N", 0.00364 / 0.99636)],
    "O": [("17O", 0.00038 / 0.99757), ("18O", 0.00205 / 0.99757)],
    "Si": [("29Si", 0.04685 / 0.92223), ("30Si", 0.03092 / 0.92223)],
    "S": [("33S", 0.0075 / 0.9499), ("34S", 0.0425 / 0.9499)],
    "Cl": [("37Cl", 0.2424 / 0.7576)],
    "Br": [("81Br", 0.4931 / 0.5069)],
}

_TOKEN = re.compile(r"\[(\d*[A-Z][a-z]?)\](\d*)|([A-Z][a-z]?)(\d*)")


def parse_formula(formula):
    """Return ({element or isotope: number of atoms}, charge sign) of an ion formula.

    Isotopes other than the most abundant one are written in brackets, as in
    "H3[18O]+", and are returned under their own name ("18O"). The formula must end
    in "+" or "-".
    """
    text = formula.strip()
    if text[-1:] not in "+-" or not text[:-1]:
        raise ValueError(f"ion formula must end in + or -: {formula!r}")
    body, charge = text[:-1], text[-1]
    atoms, position = {}, 0
    for match in _TOKEN.finditer(body):
        if match.start() != position:
            break
        symbol, count = (match.group(1), match.group(2)) if match.group(1) else (match.group(3), match.group(4))
        if symbol not in ISOTOPE_MASS:
            raise ValueError(f"unknown element or isotope {symbol!r} in {formula!r}")
        atoms[symbol] = atoms.get(symbol, 0) + (int(count) if count else 1)
        position = match.end()
    if position != len(body):
        raise ValueError(f"cannot read {formula!r} at {body[position:]!r}")
    return atoms, (1 if charge == "+" else -1)


def ion_mass(formula):
    """Return the exact m/z of a singly charged ion formula such as "C3H7O+" or "H3[18O]+".

    The electron mass is subtracted for "+" and added for "-".
    """
    atoms, charge = parse_formula(formula)
    return sum(ISOTOPE_MASS[symbol] * count for symbol, count in atoms.items()) - charge * ELECTRON_MASS


def _element_of(symbol):
    """Return (element, index among its heavier isotopes or None for the lightest) of an atom name."""
    element = "H" if symbol == "D" else symbol.lstrip("0123456789")
    for index, (name, _) in enumerate(HEAVY_ISOTOPES.get(element, [])):
        if ISOTOPE_MASS[name] == ISOTOPE_MASS[symbol] and symbol != element:
            return element, index
    return element, None


def _composition(formula):
    """Return ({element: atoms}, {element: [atoms of each heavier isotope]}, charge) of an ion formula."""
    atoms, charge = parse_formula(formula)
    totals, heavy = {}, {}
    for symbol, count in atoms.items():
        element, index = _element_of(symbol)
        totals[element] = totals.get(element, 0) + count
        heavy.setdefault(element, [0] * len(HEAVY_ISOTOPES.get(element, [])))
        if index is not None:
            heavy[element][index] += count
    return totals, heavy, charge


def _abundance(totals, heavy):
    """Abundance of one isotope combination relative to the all-light one."""
    weight = 1.0
    for element, counts in heavy.items():
        light = totals[element]
        for (_, ratio), k in zip(HEAVY_ISOTOPES.get(element, []), counts):
            for i in range(k):
                weight *= ratio * (light - i) / (i + 1)
            light -= k
    return weight


def isotope_peaks(formula, threshold=1e-4):
    """Return the heavier isotope peaks of an ion as a list of (m/z, ratio to the given ion).

    Every combination of isotopes of the same elements that is heavier than the ion
    as written and at least ``threshold`` times as abundant is returned, in order of
    m/z. For "C6H4Cl3+" these are the peaks with 13C, 2H and 37Cl; for an ion
    written with isotopes in brackets, such as "H3[18O]+", only what is heavier
    still. Elements whose isotope abundances are not tabulated contribute nothing.
    """
    totals, heavy, charge = _composition(formula)
    own_mass, own_weight = ion_mass(formula), _abundance(totals, heavy)
    floor = threshold * own_weight
    light_mass = sum(ISOTOPE_MASS[element] * count for element, count in totals.items()) - charge * ELECTRON_MASS
    combined = [(0.0, 1.0)]  # (mass above the all-light ion, abundance relative to it)
    for element, count in totals.items():
        options = [(ISOTOPE_MASS[name] - ISOTOPE_MASS[element], ratio) for name, ratio in HEAVY_ISOTOPES.get(element, [])]
        states = [(0.0, 1.0, count)]  # (extra mass, abundance, atoms still light)
        for extra, ratio in options:
            grown = []
            for mass, weight, light in states:
                k, term = 0, weight
                while k <= light and (term >= floor or k == 0):
                    grown.append((mass + k * extra, term, light - k))
                    term *= ratio * (light - k) / (k + 1)  # one more atom of this isotope
                    k += 1
            states = grown
        combined = [(m1 + m2, w1 * w2) for m1, w1 in combined for m2, w2, _ in states if w1 * w2 >= floor]
    return sorted((light_mass + extra, weight / own_weight) for extra, weight in combined
                  if light_mass + extra > own_mass + 1e-6)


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
    """Peaks to fit, in order of m/z, with notes on anything unusual met while building the list.

    ``unused`` holds entries that exist in the source table but are switched off;
    they are not fitted and serve as suggestions when signal is left unexplained.
    """

    peaks: tuple
    notes: tuple = ()
    unused: tuple = ()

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
        return PeakList(tuple(sorted(peaks, key=lambda p: p.mass)), tuple(notes), self.unused)

    def _families(self, same_ppm=1.0):
        """Group the peaks that are the same ion with different isotopes.

        Returns a dict from (composition, charge) to a list of (index, abundance,
        isotopes) in order of mass; ``isotopes`` names the tabulated heavy isotopes. Peaks without a readable formula, or whose mass is not that
        of their formula (see `read_peak_table`), belong to no family.
        """
        families = {}
        for index in np.argsort(self.masses, kind="stable"):  # in order of mass, also if the list is not
            index, peak = int(index), self.peaks[index]
            try:
                if abs(ion_mass(peak.formula) / peak.mass - 1.0) * 1e6 > same_ppm:
                    continue
                totals, heavy, charge = _composition(peak.formula)
            except ValueError:
                continue
            isotopes = tuple(sorted((element, tuple(counts)) for element, counts in heavy.items()))
            families.setdefault((tuple(sorted(totals.items())), charge), []).append((index, _abundance(totals, heavy), isotopes))
        return families

    def tied_isotopes(self, keep_free=(), same_ppm=1.0):
        """Say which listed peaks are isotope peaks of another listed peak and should be tied to it.

        Returns one entry per peak: None for a peak that is fitted freely, or
        (index of the main peak, ratio to it) for an isotope peak. The main peak is
        the lightest listed peak of the same ion. A peak is left free if it is more
        abundant than that main peak (the ratio would exceed 1), if it differs from
        it in isotopes whose abundance is not tabulated (e.g. of iron), or if its m/z is
        among ``keep_free`` (within ``same_ppm``): use that for ions which are
        measured on purpose through an isotope, such as H3[18O]+ for a saturated
        H3O+ signal, and for calibration ions.
        """
        keep_free = np.asarray(list(keep_free), dtype=float)
        tied = [None] * len(self.peaks)
        for members in self._families(same_ppm).values():
            main, main_abundance, main_isotopes = members[0]
            for index, abundance, isotopes in members[1:]:
                kept = np.any(np.abs(keep_free / self.peaks[index].mass - 1.0) * 1e6 <= same_ppm)
                if abundance <= main_abundance and isotopes != main_isotopes and not kept:
                    tied[index] = (main, abundance / main_abundance)
        return tied

    def isotope_peaks(self, threshold=1e-4, same_ppm=1.0, tied=None):
        """Return, for each peak, its isotope peaks as a list of (m/z, ratio to the peak).

        Where several listed peaks are the same ion with different isotopes (e.g.
        C6H4Cl3+ and C6H4Cl2[37Cl]+), the lightest carries the isotope peaks of all
        and the others get none, so that nothing is counted twice. An isotope peak
        that is itself in the list (within ``same_ppm``) is left out, because it is
        fitted there on its own - unless ``tied`` (from `tied_isotopes`) says that
        the listed peak is tied: then it is not fitted on its own and stays in.
        Peaks without a readable formula, or whose mass is not that of their
        formula (see `read_peak_table`), get none.
        """
        free = np.array([entry is None for entry in (tied or [None] * len(self.peaks))], dtype=bool)
        listed = self.masses[free]
        result = [[] for _ in self.peaks]
        for members in self._families(same_ppm).values():
            index = members[0][0]
            result[index] = [(mass, ratio) for mass, ratio in isotope_peaks(self.peaks[index].formula, threshold)
                             if not np.any(np.abs(listed / mass - 1.0) * 1e6 <= same_ppm)]
        return result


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

    peaks, unused, notes, seen = [], [], [], {}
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
        name, formula = columns["Compound"], columns["Formula"]
        if not use:
            try:
                unused.append(Peak(name, formula, ion_mass(formula), columns))
            except ValueError:
                unused.append(Peak(name, formula, table_mass, columns))
            continue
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
    return PeakList(tuple(peaks), tuple(notes), tuple(sorted(unused, key=lambda p: p.mass)))


# The most bonds an atom of each element forms in a molecule; `formula_problem` rests on them.
# Elements not listed (the metals) form bonds in too many ways for such a count.
MOST_BONDS = {"H": 1, "C": 4, "N": 3, "O": 2, "Si": 4, "P": 5, "S": 6, "F": 1, "Cl": 1, "Br": 1, "I": 1}


def formula_problem(formula, max_attached=None, radical_ions=True):
    """Return why an ion formula cannot exist as written, or "" if nothing speaks against it.

    The test is a count of bonds. Atoms that form one bond (hydrogen and the halogens) need
    partners: one molecule of the other atoms can hold at most 2 C + N + 2 of them (with 2 more
    per Si, 3 per P, 4 per S), an ion one more (cation) or one less (anion). Every molecule
    attached to the ion, such as water or ammonia in a cluster, allows 2 more. At the very most
    each atom other than carbon and hydrogen is a molecule of its own, with the carbon atoms as
    one more; a formula with more hydrogen than that cannot exist. H9O4+ (three water molecules
    on H3O+) passes, H13O4+ does not.

    ``max_attached`` lowers the number of attached molecules allowed to what the instrument can
    give (None: no limit but the one above). ``radical_ions=False`` also refuses ions with an odd
    number of electrons, such as O2+ or C6H6+: right where ions form only by attachment of the
    reagent ion, wrong where charge transfer takes place.

    A formula with an element outside `MOST_BONDS` is not tested and returns "". The test says
    nothing on whether a formula that can exist is the ion in the spectrum.
    """
    totals, _, charge = _composition(formula)
    if set(totals) - set(MOST_BONDS):
        return ""
    single = sum(count for element, count in totals.items() if MOST_BONDS[element] == 1)
    one_molecule = sum((MOST_BONDS[element] - 2) * count for element, count in totals.items() if MOST_BONDS[element] > 1) + 2 + charge
    needed = max(0, -(-(single - one_molecule) // 2))  # attached molecules needed to hold all one-bond atoms
    own = sum(count for element, count in totals.items() if element not in ("C", "H"))  # each can be a molecule of its own
    room = max(0, own + (1 if "C" in totals else 0) - 1)
    if needed > room:
        return (f"cannot exist: {single} atoms with one bond, but the other atoms hold at most {one_molecule + 2 * room}, "
                f"even with each of them but carbon as a molecule of its own")
    if max_attached is not None and needed > max_attached:
        return (f"needs {needed} molecules attached to the ion to hold its {single} atoms with one bond; "
                f"the settings allow {max_attached}")
    if not radical_ions and sum(MOST_BONDS[element] * count for element, count in totals.items()) % 2 == 0:
        return "radical ion (odd number of electrons); the settings allow none"
    return ""


# Elements that `candidate_formulas` can add to C, H, N, O: how many hydrogen atoms each atom adds to
# the most a formula can hold (its bonds less two), and whether it counts like H or N in the rule
# that tells closed-shell ions from radicals (an odd number of bonds).
EXTRA_ELEMENTS = {"S": (0, False), "Si": (2, False), "P": (1, True), "F": (-1, True), "Cl": (-1, True), "Br": (-1, True),
                  "I": (-1, True)}


def candidate_formulas(mass, tolerance_ppm, max_n=2, max_o=8, radicals=False, extra=None, attached=0):
    """Return ion formulas CcHhNnOo+ whose m/z lies within ``tolerance_ppm`` of ``mass``.

    The result is a list of (formula, m/z, deviation in ppm), closest first. Only
    cations are generated. By default they are closed-shell ions (such as protonated
    molecules); ``radicals=True`` also returns radical cations such as C6H6+. The
    number of hydrogen atoms is limited to what the other atoms can bind.

    ``extra`` adds other elements: a dict from element (see `EXTRA_ELEMENTS`) to the
    largest number of its atoms, e.g. ``{"S": 1, "Si": 3}``. Which elements can occur
    depends on the ionisation and on what is sampled; every element added makes the
    list longer and the right formula harder to tell, so add only what is expected.

    ``attached`` is the largest number of molecules attached to the ion in a cluster, each of
    which lets the formula hold two more hydrogen atoms (see `formula_problem`): with 1,
    H6NO2+ (hydrogen peroxide on NH4+) is found, with 0 it is not.

    At the mass accuracy of an unexplained shoulder several formulas usually fit;
    the list narrows the choice, it does not make it.
    """
    extra = dict(extra or {})
    unknown = sorted(set(extra) - set(EXTRA_ELEMENTS))
    if unknown:
        raise ValueError(f"elements {unknown} cannot be added to formula suggestions; possible: {sorted(EXTRA_ELEMENTS)}")
    h_mass, c_mass, n_mass, o_mass = (ISOTOPE_MASS[s] for s in "HCNO")
    target = mass + ELECTRON_MASS
    window = mass * tolerance_ppm * 1e-6
    found = []
    elements = sorted(extra)
    for counts in itertools.product(*(range(int(extra[e]) + 1) for e in elements)):
        others = [(e, k) for e, k in zip(elements, counts) if k]
        other_mass = sum(ISOTOPE_MASS[e] * k for e, k in others)
        more_h = sum(EXTRA_ELEMENTS[e][0] * k for e, k in others)
        odd = sum(k for e, k in others if EXTRA_ELEMENTS[e][1])
        if other_mass > target + window:
            continue
        for n in range(max_n + 1):
            for o in range(max_o + 1):
                rest = target - other_mass - n * n_mass - o * o_mass
                if rest < -window:
                    break
                for c in range(int((rest + window) / c_mass) + 1):
                    h = round((rest - c * c_mass) / h_mass)
                    if h < 0 or h > 2 * c + n + 3 + more_h + 2 * attached:
                        continue
                    if not radicals and (h + n + odd) % 2 == 0:
                        continue
                    exact = c * c_mass + h * h_mass + n * n_mass + o * o_mass + other_mass - ELECTRON_MASS
                    if abs(exact - mass) <= window and c + h + n + o > 0:
                        parts = [(s, k) for s, k in [("C", c), ("H", h), ("N", n), ("O", o)] + others if k]
                        formula = "".join(s if k == 1 else f"{s}{k}" for s, k in parts) + "+"
                        if attached and formula_problem(formula, attached):
                            continue  # more hydrogen than its atoms can hold even as a cluster
                        found.append((formula, exact, (exact / mass - 1.0) * 1e6))
    return sorted(found, key=lambda item: abs(item[2]))
