"""Peak tables, exact masses of ion formulas, and isotope patterns.

Implemented: exact m/z of an ion formula.

Planned: reading peak tables, isotope patterns per formula, and automatic peak lists
with formula assignment.
"""

import re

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
