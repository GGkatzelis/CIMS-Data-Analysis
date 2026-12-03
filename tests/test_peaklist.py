import pytest

from fairtof.peaklist import ion_mass


@pytest.mark.parametrize("formula, expected", [
    ("H3O+", 19.017841), ("H3[18O]+", 21.022086), ("NO+", 29.997440), ("O2+", 31.989281),
    ("H5O2+", 37.028406), ("C3H7O+", 59.049141), ("C[13C]H3O+", 44.021196),
    ("C6H4Cl3+", 180.937310), ("C6H4Cl2[37Cl]+", 182.934360), ("I-", 126.905021),
])
def test_ion_mass(formula, expected):
    assert ion_mass(formula) == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("formula", ["C3H7O", "Xx2+", "C3h7O+", "+"])
def test_ion_mass_rejects_bad_formulas(formula):
    with pytest.raises(ValueError):
        ion_mass(formula)
