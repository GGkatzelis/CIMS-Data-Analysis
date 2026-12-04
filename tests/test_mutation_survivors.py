"""Tests written because a mutation run showed that nothing checked these lines.

tests/mutation/run_mutations.py changes the code in small ways and lists the changes no test
noticed. Each test here closes one such gap; the comment names the change it catches.
"""
import numpy as np
import pytest

from fairtof.masscal import Calibration, _settle, select_calibrants
from fairtof.peaklist import HEAVY_ISOTOPES, ISOTOPE_MASS, ion_mass, isotope_peaks
from fairtof.synthetic import synthetic_spectrum

# Atomic masses in u as printed in tables of the 2020 atomic mass evaluation, to six decimals.
# Typed in here a second time on purpose: a slip in the table of the code shows as a difference.
LITERATURE = {
    "H": 1.007825, "2H": 2.014102, "D": 2.014102, "C": 12.0, "13C": 13.003355, "N": 14.003074, "15N": 15.000109,
    "O": 15.994915, "17O": 16.999132, "18O": 17.999160, "F": 18.998403, "Si": 27.976927, "29Si": 28.976495,
    "30Si": 29.973770, "P": 30.973762, "S": 31.972071, "33S": 32.971459, "34S": 33.967867, "Cl": 34.968853,
    "35Cl": 34.968853, "37Cl": 36.965903, "Fe": 55.934936, "54Fe": 53.939608, "56Fe": 55.934936, "57Fe": 56.935392,
    "58Fe": 57.933274, "Br": 78.918338, "79Br": 78.918338, "81Br": 80.916288, "I": 126.904473,
    "K": 38.963706, "Ca": 39.962591, "Al": 26.981539, "Ti": 47.947942, "Cr": 51.940506, "Mn": 54.938044,
    "Co": 58.933194, "Ni": 57.935342, "Cu": 62.929598, "Zn": 63.929142, "Mo": 97.905405,
}
# Heavier isotope over lightest, from the natural abundances in percent
RATIOS = {"2H": 0.0115 / 99.9885, "13C": 1.07 / 98.93, "15N": 0.364 / 99.636, "17O": 0.038 / 99.757, "18O": 0.205 / 99.757,
          "29Si": 4.685 / 92.223, "30Si": 3.092 / 92.223, "33S": 0.75 / 94.99, "34S": 4.25 / 94.99, "37Cl": 24.24 / 75.76,
          "81Br": 49.31 / 50.69}


def test_the_table_of_isotope_masses_is_that_of_the_literature():
    # catches: any mass in ISOTOPE_MASS changed (15N and 57Fe doubled went unnoticed)
    assert set(ISOTOPE_MASS) == set(LITERATURE)
    wrong = {name: (mass, LITERATURE[name]) for name, mass in ISOTOPE_MASS.items() if abs(mass - LITERATURE[name]) > 1e-6}
    assert not wrong


def test_the_table_of_isotope_abundances_is_that_of_the_literature():
    # catches: 0.4931 / 0.5069 for bromine turned into a product
    listed = {name: ratio for isotopes in HEAVY_ISOTOPES.values() for name, ratio in isotopes}
    assert set(listed) == set(RATIOS)
    assert all(listed[name] == pytest.approx(RATIOS[name], rel=1e-9) for name in RATIOS)
    for name in listed:                                                # and each names a heavier isotope of its own element
        element = next(e for e, isotopes in HEAVY_ISOTOPES.items() if name in dict(isotopes))
        assert name.endswith(element) and ISOTOPE_MASS[name] > ISOTOPE_MASS[element]


def test_isotope_peaks_of_ions_with_one_atom_of_an_element_show_its_natural_ratio():
    # catches the same slips where they act: in the isotope peaks that the fit ties to a main peak
    for formula, isotope, light in [("CH4Br+", "81Br", "Br"), ("CH4Cl+", "37Cl", "Cl"), ("CH5S+", "34S", "S"),
                                    ("CH5OSi+", "30Si", "Si"), ("CH4N+", "15N", "N")]:
        step = ISOTOPE_MASS[isotope] - ISOTOPE_MASS[light]
        ratio = [r for mass, r in isotope_peaks(formula, 1e-5) if abs(mass - ion_mass(formula) - step) < 1e-6]
        assert ratio == [pytest.approx(RATIOS[isotope], rel=1e-9)], formula


def test_the_ions_of_a_calibration_candidate_are_counted_above_the_baseline():
    # catches: (signal - floor) turned into (signal + floor) where the ions of a candidate are counted
    N, cal = 120_000, Calibration(16854.0, 2935.0)
    masses = [21.022086, 29.997441, 39.032651, 45.033491]

    class Raw:
        n_samples, units_per_ion, n_spectra = N, 1.0, 20

        def __init__(self, baseline):
            self._expected = synthetic_spectrum(N, cal.p1, cal.p2, [(m, 2e4) for m in masses], 2200.0, baseline=baseline)

        def instrument_calibration(self):
            return cal.p1, cal.p2

        def spectra(self, start, stop):
            return np.array([self._expected] * (stop - start))        # no noise: the number is exact

    low = select_calibrants(Raw(0.0), masses, model="sqrt", n_blocks=2)
    high = select_calibrants(Raw(20.0), masses, model="sqrt", n_blocks=2)   # 20 ions per bin under every peak
    assert low.ions == pytest.approx(10 * 2e4 * 0.981, rel=0.01)
    assert high.ions == pytest.approx(low.ions, rel=0.01)


def test_settling_ends_when_the_set_is_stable_and_when_it_goes_round_in_a_circle():
    def members(*flags):
        return np.array(flags, dtype=bool)

    # each round drops the last member, down to two: the set is given back as it settled, with the last numbers
    rounds = []

    def shrinking(who):
        rounds.append(int(who.sum()))
        again = who.copy()
        if who.sum() > 2:
            again[np.flatnonzero(who)[-1]] = False
        return f"judged with {int(who.sum())}", again

    numbers, settled = _settle(members(1, 1, 1, 1, 0), shrinking)
    assert settled.tolist() == [True, True, False, False, False] and numbers == "judged with 2" and rounds == [4, 3, 2]

    # a member that was left out may come back
    def returning(who):
        return None, members(1, 1, 1, 0) if who.sum() == 2 else who

    assert _settle(members(1, 1, 0, 0), returning)[1].tolist() == [True, True, True, False]

    # the third is in when judged without it and out when judged with it: it ends up out
    calls = []

    def circle(who):
        calls.append(who.tolist())
        return len(calls), members(1, 1, not who[2], 0)

    numbers, settled = _settle(members(1, 1, 0, 0), circle)
    assert settled.tolist() == [True, True, False, False] and len(calls) == 3 and numbers == 3


def test_an_ion_is_the_same_as_a_listed_peak_within_one_ppm_and_not_beyond():
    # catches: the factor 1e6 that turns the relative distance into ppm, changed
    from fairtof.peaklist import Peak, PeakList

    mass = ion_mass("C3H7O+")
    for ppm, same in [(0.7, True), (-0.7, True), (1.5, False), (-1.5, False)]:
        listed = PeakList((Peak("Acetone_59", "C3H7O+", mass * (1 + ppm * 1e-6)),))
        extended = listed.with_ions(["C3H7O+"])
        assert len(extended) == (1 if same else 2), ppm
        assert any("not added: same m/z as Acetone_59" in note for note in extended.notes) == same
    assert len(listed.with_ions(["C3H7O+"], same_ppm=2.0)) == 1          # the limit is the caller's to set
