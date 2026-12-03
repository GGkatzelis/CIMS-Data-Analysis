"""Properties that must hold for every input, checked on inputs that Hypothesis generates.

A known-answer test checks one case worked out by hand. These check a rule (a mass axis read
backwards gives the bin again, a fit of twice the spectrum gives twice the areas, a formula
written in another order has the same mass) on many generated cases, and Hypothesis shrinks any
failing case to the smallest one it can find.

    python -m pytest tests/test_properties.py                      # the usual run, well under a minute
    FAIRTOF_PROPERTY_SCALE=10 python -m pytest tests/test_properties.py      # ten times the cases

The cases are drawn the same way on every run (derandomize), so a failure in the automatic run
repeats on any machine.
"""
import os

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from fairtof.baseline import measure_baseline  # noqa: E402
from fairtof.fit import PeakFitter  # noqa: E402
from fairtof.masscal import (Calibration, bin_to_mass, calibrate_spectrum, fit_calibration, mass_to_bin,  # noqa: E402
                             peak_position, residuals_ppm, select_calibrants)
from fairtof.peaklist import (ELECTRON_MASS, ISOTOPE_MASS, Peak, PeakList, candidate_formulas, ion_mass,  # noqa: E402
                              isotope_peaks, parse_formula)
from fairtof.peakshape import DEFAULT_GRID, PeakShape, PeakShapeModel  # noqa: E402
from fairtof.synthetic import synthetic_spectrum  # noqa: E402

SCALE = max(1, int(os.environ.get("FAIRTOF_PROPERTY_SCALE", "1")))
_BASE = dict(deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
CHEAP = settings(max_examples=200 * SCALE, **_BASE)
MEDIUM = settings(max_examples=40 * SCALE, **_BASE)
COSTLY = settings(max_examples=8 * SCALE, **_BASE)          # each example makes spectra of a whole mass range

N = 60_000                                                   # bins, reaching m/z 78 with the calibration below
CAL = Calibration(6700.0, 800.0)
GAUSSIAN = PeakShape(DEFAULT_GRID, np.exp(-4.0 * np.log(2.0) * DEFAULT_GRID**2), np.zeros_like(DEFAULT_GRID), 1)
SHAPE = PeakShapeModel([50.0], [GAUSSIAN], [2000.0])

# ── Inputs ───────────────────────────────────────────────────────────────────

calibrations = st.builds(Calibration, st.floats(5000.0, 30000.0), st.floats(-3000.0, 5000.0), st.floats(0.49, 0.51))
masses_lists = st.lists(st.floats(15.0, 400.0), min_size=5, max_size=12, unique_by=lambda m: round(m / 2.0))
ELEMENTS = ["C", "H", "N", "O", "S", "Si", "Cl"]


@st.composite
def formulas(draw):
    """An ion formula as (text, {element: atoms}); carbon and hydrogen always present."""
    atoms = {"C": draw(st.integers(1, 12)), "H": draw(st.integers(1, 26))}
    for element in draw(st.lists(st.sampled_from(ELEMENTS[2:]), unique=True, max_size=3)):
        atoms[element] = draw(st.integers(1, 4))
    order = draw(st.permutations(list(atoms)))
    return "".join(f"{e}{atoms[e] if atoms[e] > 1 else ''}" for e in order) + "+", atoms


@st.composite
def separate_masses(draw, low=20.0, high=75.0, at_least=5.0, min_size=2, max_size=6):
    """Masses at least ``at_least`` peak widths apart and away from the ends of the spectrum."""
    values = sorted(draw(st.lists(st.floats(low, high), min_size=min_size, max_size=max_size)))
    assume(all(b - a > at_least * b / 2000.0 for a, b in zip(values, values[1:])))
    return values


# ── Mass axis ────────────────────────────────────────────────────────────────

@CHEAP
@given(calibrations, st.lists(st.floats(1.0, 1000.0), min_size=1, max_size=20))
def test_mass_to_bin_and_back_is_the_mass(cal, masses):
    assert cal.mass(cal.bin(masses)) == pytest.approx(masses, rel=1e-9)
    assert bin_to_mass(mass_to_bin(masses, cal.p1, cal.p2, cal.p3), cal.p1, cal.p2, cal.p3) == pytest.approx(masses, rel=1e-9)


@CHEAP
@given(calibrations, st.lists(st.floats(1.0, 1000.0), min_size=2, max_size=20, unique=True))
def test_a_heavier_ion_arrives_later(cal, masses):
    masses = np.sort(masses)
    assert np.all(np.diff(cal.bin(masses)) > 0)


@MEDIUM
@given(calibrations, masses_lists, st.sampled_from(["sqrt", "power"]))
def test_exact_positions_give_the_calibration_back(cal, masses, model):
    true = cal if model == "power" else Calibration(cal.p1, cal.p2)
    masses = np.array(masses)
    fitted = fit_calibration(true.bin(masses), masses, model)
    assert np.max(np.abs(residuals_ppm(fitted, true.bin(masses), masses))) < 1e-3
    between = (masses[:-1] + masses[1:]) / 2.0               # right between the calibrants too, not only at them
    assert fitted.mass(true.bin(between)) == pytest.approx(between, rel=1e-8)


@MEDIUM
@given(st.floats(300.0, 3700.0), st.floats(3.0, 40.0), st.floats(50.0, 1e6), st.floats(0.0, 20.0), st.floats(-0.6, 0.6))
def test_a_gaussian_peak_is_located_at_its_centre_whatever_its_height_and_floor(centre, fwhm, height, floor, miss):
    x = np.arange(4000)
    spectrum = floor + height * np.exp(-4.0 * np.log(2.0) * ((x - centre) / fwhm) ** 2)
    position, width = peak_position(spectrum, centre + miss * fwhm, fwhm)
    assert position == pytest.approx(centre, abs=0.02 * fwhm)
    assert width == pytest.approx(fwhm, rel=0.03)
    shifted, _ = peak_position(np.roll(spectrum, 7), centre + 7 + miss * fwhm, fwhm)   # the same peak 7 bins later
    assert shifted - position == pytest.approx(7.0, abs=1e-6)


@COSTLY
@given(separate_masses(min_size=4, at_least=20.0), st.floats(-150.0, 150.0), st.sampled_from(["sqrt", "power"]))
def test_calibration_of_a_spectrum_finds_its_peaks_from_a_first_guess_that_is_off(masses, off_ppm, model):
    assume(len(masses) >= 5 or model == "sqrt")
    spectrum = synthetic_spectrum(N, CAL.p1, CAL.p2, [(m, 1e5) for m in masses], 2000.0)
    guess = Calibration(CAL.p1 * (1 + 0.5e-6 * off_ppm), CAL.p2)         # all masses off by off_ppm
    result = calibrate_spectrum(spectrum, masses, guess, model)
    assert np.all(np.isfinite(result.bins))
    assert result.bins == pytest.approx(CAL.bin(masses), abs=0.05)
    assert np.max(np.abs(result.residual_ppm)) < 1.0


# ── Formulas and isotopes ────────────────────────────────────────────────────

@CHEAP
@given(formulas())
def test_the_mass_of_an_ion_is_the_sum_of_its_atoms_less_one_electron_in_any_order(formula):
    text, atoms = formula
    assert parse_formula(text) == (atoms, 1)
    expected = sum(ISOTOPE_MASS[e] * n for e, n in atoms.items()) - ELECTRON_MASS
    assert ion_mass(text) == pytest.approx(expected, rel=1e-12)
    assert ion_mass(text[:-1] + "-") == pytest.approx(expected + 2 * ELECTRON_MASS, rel=1e-12)


@CHEAP
@given(formulas(), st.sampled_from([1e-2, 1e-3, 1e-4]))
def test_isotope_peaks_are_heavier_ordered_and_above_the_threshold(formula, threshold):
    text, atoms = formula
    peaks = isotope_peaks(text, threshold)
    own = ion_mass(text)
    assert all(mass > own and ratio >= threshold for mass, ratio in peaks)
    assert [mass for mass, _ in peaks] == sorted(mass for mass, _ in peaks)
    assert set(peaks) >= set(isotope_peaks(text, threshold * 10))        # a lower threshold only adds peaks
    one_13c = [ratio for mass, ratio in peaks if abs(mass - own - 1.0033548) < 1e-5]
    if atoms["C"] * 0.0108 >= threshold:                                 # the 13C peak: atoms times the natural ratio
        assert len(one_13c) == 1 and one_13c[0] == pytest.approx(atoms["C"] * 0.0108157, rel=1e-3)


@CHEAP
@given(st.floats(20.0, 300.0), st.floats(1.0, 60.0), st.booleans())
def test_suggested_formulas_lie_within_the_tolerance_closest_first(mass, tolerance, radicals):
    found = candidate_formulas(mass, tolerance, radicals=radicals)
    for formula, formula_mass, deviation in found:
        assert formula_mass == pytest.approx(ion_mass(formula), rel=1e-12)
        assert deviation == pytest.approx((formula_mass - mass) / mass * 1e6, abs=1e-6) and abs(deviation) <= tolerance + 1e-9
    assert [abs(d) for *_, d in found] == sorted(abs(d) for *_, d in found)
    assert len({f for f, *_ in found}) == len(found)
    if not radicals:
        assert {f for f, *_ in found} <= {f for f, *_ in candidate_formulas(mass, tolerance, radicals=True)}


@MEDIUM
@given(formulas(), st.floats(2.0, 30.0))
def test_an_ion_is_among_the_suggestions_for_its_own_mass_if_its_elements_are_allowed(formula, tolerance):
    text, atoms = formula
    extra = {e: n for e, n in atoms.items() if e not in "CHNO"}
    assume(atoms.get("N", 0) <= 2 and atoms.get("O", 0) <= 8)
    most_h = 2 * atoms["C"] + atoms.get("N", 0) + 3 + 2 * atoms.get("Si", 0) - atoms.get("Cl", 0)
    assume(atoms["H"] <= most_h)                                         # no more hydrogen than the atoms can bind
    mass = ion_mass(text)
    found = candidate_formulas(mass, tolerance, radicals=True, extra=extra)
    same = [f for f, m, d in found if abs(m - mass) < 1e-9]
    assert len(same) == 1 and parse_formula(same[0]) == (atoms, 1)
    for f, m, d in found:                                                # nothing but the allowed elements, within their numbers
        parsed, _ = parse_formula(f)
        assert set(parsed) <= set("CHNO") | set(extra) and all(parsed.get(e, 0) <= n for e, n in extra.items())
        assert m == pytest.approx(ion_mass(f), rel=1e-12) and abs(d) <= tolerance + 1e-9
    closed = {f for f, *_ in candidate_formulas(mass, tolerance, extra=extra)}
    assert closed <= {f for f, *_ in found}
    odd = atoms["H"] + atoms.get("N", 0) + atoms.get("Cl", 0)            # an odd number of odd-valent atoms: closed shell
    assert (same[0] in closed) == (odd % 2 == 1)
    if extra:                                                            # and without the extra elements it is not suggested
        assert same[0] not in {f for f, *_ in candidate_formulas(mass, tolerance, radicals=True)}


def test_unknown_elements_for_suggestions_are_refused():
    with pytest.raises(ValueError, match="cannot be added"):
        candidate_formulas(100.0, 10.0, extra={"Xe": 1})


@CHEAP
@given(formulas(), st.integers(0, 2), st.booleans())
def test_a_listed_isotope_peak_is_tied_to_the_lighter_peak_at_no_more_than_its_height(formula, n_13c, keep_free):
    text, atoms = formula
    assume(atoms["C"] > n_13c)
    carbons = atoms["C"] - n_13c
    rest = "".join(f"{e}{n if n > 1 else ''}" for e, n in atoms.items() if e != "C")
    heavy = (f"[13C]{n_13c if n_13c > 1 else ''}" if n_13c else "") + f"C{carbons if carbons > 1 else ''}" + rest + "+"
    main = f"C{atoms['C'] if atoms['C'] > 1 else ''}" + rest + "+"
    peak_list = PeakList([Peak("heavy", heavy, ion_mass(heavy)), Peak("main", main, ion_mass(main))])
    tied = peak_list.tied_isotopes([ion_mass(heavy)] if keep_free else [])
    assert tied[1] is None                                               # the lightest peak of an ion is never tied
    if n_13c == 0 or keep_free:
        assert tied[0] is None
    else:
        index, ratio = tied[0]
        assert index == 1 and 0.0 < ratio <= 1.0
        expected = dict(isotope_peaks(main, 0.0))
        nearest = min(expected, key=lambda m: abs(m - ion_mass(heavy)))
        assert ratio == pytest.approx(expected[nearest], rel=1e-9)


# ── Spectra, baseline and fit ────────────────────────────────────────────────

@MEDIUM
@given(separate_masses(), st.lists(st.floats(0.0, 1e5), min_size=6, max_size=6), st.floats(0.0, 2.0))
def test_a_synthetic_spectrum_holds_the_ions_put_in(masses, areas, baseline):
    peaks = list(zip(masses, areas))
    spectrum = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2000.0, baseline=baseline)
    assert spectrum.sum() == pytest.approx(sum(a for _, a in peaks) + baseline * N, rel=1e-9, abs=1e-6)
    assert np.all(spectrum >= baseline - 1e-12)


@COSTLY
@given(st.floats(0.0, 50.0), st.floats(0.1, 10.0), st.integers(2, 12))
def test_a_flat_spectrum_has_a_flat_baseline_and_the_baseline_scales_with_the_signal(level, factor, parts):
    rng = np.random.default_rng(int(level * 1000) + parts)
    spectrum = level + rng.random(N)
    flat = measure_baseline(np.full(N, level), CAL, parts=parts)
    assert flat.values == pytest.approx(level, rel=1e-9, abs=1e-12) and np.all(np.diff(flat.bins) > 0)
    once, scaled = measure_baseline(spectrum, CAL, parts=parts), measure_baseline(factor * spectrum, CAL, parts=parts)
    assert scaled.values == pytest.approx(factor * once.values, rel=1e-9)
    assert np.all((once.values >= level) & (once.values <= level + 1.0))
    assert flat.masses == pytest.approx(CAL.mass(flat.bins), rel=1e-9)


@COSTLY
@given(separate_masses(at_least=0.8), st.lists(st.floats(0.0, 1e5), min_size=6, max_size=6),
       st.lists(st.floats(0.0, 1e5), min_size=6, max_size=6), st.floats(-3.0, 3.0), st.floats(0.0, 5.0))
def test_the_fit_returns_the_areas_put_in_and_is_linear_in_the_spectrum(masses, first, second, factor, baseline):
    n = len(masses)
    fitter = PeakFitter(masses, CAL, SHAPE, N)
    one = synthetic_spectrum(N, CAL.p1, CAL.p2, list(zip(masses, first)), 2000.0)
    two = synthetic_spectrum(N, CAL.p1, CAL.p2, list(zip(masses, second)), 2000.0)
    areas_one, sigma = fitter.fit(one)
    areas_two, _ = fitter.fit(two)
    scale = max(first[:n]) + 1.0
    assert areas_one[0] == pytest.approx(first[:n], rel=5e-3, abs=5e-3 * scale)       # what was put in
    both, _ = fitter.fit(one + factor * two)
    assert both[0] == pytest.approx(areas_one[0] + factor * areas_two[0], rel=1e-7, abs=1e-7 * (scale + max(second[:n])))
    lifted, _ = fitter.fit(one + baseline, baseline=np.full(N, baseline))             # a known baseline is taken off
    assert lifted[0] == pytest.approx(areas_one[0], rel=1e-7, abs=1e-7 * scale)
    assert np.all(np.isfinite(sigma)) and np.all(sigma >= 0)
    stacked, _ = fitter.fit(np.array([one, two]))                                     # spectra are fitted one by one
    assert stacked[0] == pytest.approx(areas_one[0], rel=1e-12, abs=1e-9) and stacked[1] == pytest.approx(areas_two[0], rel=1e-12, abs=1e-9)
    assert fitter.model(areas_one[0]).sum() == pytest.approx(areas_one[0].sum(), rel=1e-3, abs=1e-3 * scale)


# ── Choice of calibration ions ───────────────────────────────────────────────

class _Raw:
    n_samples, units_per_ion, n_spectra = N, 1.0, 20

    def __init__(self, peaks):
        self._expected = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2000.0, baseline=0.02)

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._expected).astype(float) for i in range(start, stop)])


GOOD = [21.022, 29.997, 39.033, 45.033, 59.049, 69.070]
RAW = _Raw([(m, 3e4) for m in GOOD] + [(33.034 * (1 + 40e-6), 3e4), (55.039, 200.0)])
OFFERED = GOOD + [33.034, 55.039, 73.065]                    # also one displaced, one weak, one absent


@COSTLY
@given(st.permutations(range(len(OFFERED))))
def test_the_choice_of_calibration_ions_does_not_depend_on_the_order_they_are_offered_in(order):
    straight = select_calibrants(RAW, OFFERED, model="sqrt", n_blocks=2)
    mixed = select_calibrants(RAW, [OFFERED[k] for k in order], model="sqrt", n_blocks=2)
    assert straight.used.tolist() == [True] * 6 + [False] * 3
    assert mixed.used.tolist() == [bool(straight.used[k]) for k in order]
    assert [r.split(":")[0] for r in mixed.remark] == [straight.remark[k].split(":")[0] for k in order]
    assert mixed.offset_ppm == pytest.approx(straight.offset_ppm[list(order)], abs=1e-6, nan_ok=True)
    assert mixed.ions == pytest.approx(straight.ions[list(order)], rel=1e-12, nan_ok=True)
