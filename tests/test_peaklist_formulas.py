"""Can an ion formula exist as written? (`peaklist.formula_problem` and what a run does with the answer)"""
import pytest

from fairtof.evaluation import formula_check
from fairtof.peaklist import formula_problem

EXIST = ["H+", "H3O+", "H9O4+", "H11O5+", "NH4+", "H7N2+", "H6NO+", "H10NO3+", "C3H7O+", "C10H22N+", "C10H26N+", "C6H4Cl3+",
         "NO+", "NO2+", "O2+", "C6H6+", "C4H13O2+", "CH5+", "I-", "HI2-", "I3-", "NO3-", "HN2O6-", "C6H10O5I-", "C2HO4-",
         "H2SO4NO3-", "HSO4-", "SF6-", "H3PO4H+", "C8F15O2-", "C3H9SiO+", "C60+", "CO2H+", "C2H6[18O]H+", "[13C]CH5O+", "CH5Cl2+", "C2H7O-", "C3H9O2+"]


@pytest.mark.parametrize("formula", EXIST)
def test_ions_that_exist_pass(formula):
    assert formula_problem(formula) == ""


@pytest.mark.parametrize("formula, held", [("H13O4+", 9), ("H5O+", 3), ("NH5+", 4), ("CH6+", 5), ("C10H34NO3+", 32),
                                           ("C2H8+", 7), ("C6H16+", 15), ("C2H9O-", 7), ("H2I-", 1)])
def test_more_one_bond_atoms_than_the_rest_can_hold_cannot_exist(formula, held):
    problem = formula_problem(formula)
    assert problem.startswith("cannot exist") and f"at most {held}," in problem


def test_one_hydrogen_decides():
    # decane with NH4+ attached holds 26 H; methane, ammonia and two water molecules with a proton hold 12
    assert formula_problem("C10H26N+") == "" and formula_problem("C10H28N+").startswith("cannot exist")
    assert formula_problem("CH12NO2+") == "" and formula_problem("CH14NO2+").startswith("cannot exist")


def test_the_limit_on_attached_molecules_is_a_setting():
    assert formula_problem("H7O3+", max_attached=2) == ""
    assert formula_problem("H9O4+", max_attached=2) == "needs 3 molecules attached to the ion to hold its 9 atoms with one bond; the settings allow 2"
    assert formula_problem("C3H7O+", max_attached=0) == "" and formula_problem("C3H11O2+", max_attached=0).startswith("needs 1")
    assert formula_problem("H13O4+", max_attached=2).startswith("cannot exist")       # the stronger statement comes first


@pytest.mark.parametrize("formula, radical", [("O2+", True), ("C6H6+", True), ("H2O+", True), ("NH3+", True), ("C10H15NO5+", True),
                                              ("O2-", True), ("NO2-", False), ("NO+", False), ("NH4+", False), ("C6H7+", False),
                                              ("H3PO4H+", False), ("HSO4-", False), ("I-", False)])
def test_radical_ions_are_refused_only_on_demand(formula, radical):
    assert formula_problem(formula) == ""
    assert (formula_problem(formula, radical_ions=False) != "") == radical


def test_metals_are_not_tested_and_what_cannot_be_read_is_an_error():
    assert formula_problem("[56Fe]H40O4+", max_attached=0, radical_ions=False) == ""
    with pytest.raises(ValueError):
        formula_problem("unknown")


def test_the_check_names_the_largest_and_never_stands_against_delivery():
    names = ["a", "b", "c", "d"]
    fine = formula_check(names, ["", "", "", ""], [1.0, 2.0, 3.0, 4.0])
    assert fine.passed is True and fine.result == "yes"
    check = formula_check(names, ["", "cannot exist: x", "", "radical"], [80.0, 5.0, float("nan"), 15.0], named=1)
    assert check.passed is True and check.step == "Formulas"
    assert check.result == "2 cannot and are not reported (20 % of the signal): d (15 cps) and 1 more"


def test_suggested_formulas_include_clusters_only_as_far_as_asked():
    from fairtof.peaklist import candidate_formulas, ion_mass

    mass = ion_mass("H6NO2+")                                          # hydrogen peroxide on NH4+
    assert candidate_formulas(mass, 20.0) == []
    assert [item[0] for item in candidate_formulas(mass, 20.0, attached=1)] == ["H6NO2+"]
    water = ion_mass("H9O4+")
    assert [item[0] for item in candidate_formulas(water, 5.0, attached=3)] == ["H9O4+"]
    assert candidate_formulas(water, 5.0, attached=2) == []
    # more hydrogen than even a cluster of that size can hold is never suggested
    assert candidate_formulas(ion_mass("H13O4+"), 5.0, attached=9) == []
    plain, more = candidate_formulas(250.18, 10.0), candidate_formulas(250.18, 10.0, attached=4)
    assert set(plain) <= set(more)
