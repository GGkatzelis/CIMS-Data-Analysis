"""The echo of strong peaks: a small peak the same number of bins after each of them, found in the left-over signal and named."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.diagnostics import Unexplained, echo_check, find_echo
from fairtof.masscal import Calibration
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result
from fairtof.trial import proposals

CAL = Calibration(16854.0, 2935.0)
STRONG = [45.0, 59.0, 73.0, 93.0, 121.0, 181.0]
NAMES = [f"P{mass:.0f}" for mass in STRONG]
DELAY = 160.0                                                              # bins: 6.2 peak widths at m/z 45, 3.1 at m/z 181


def after(mass, bins=DELAY):
    """The m/z that lies ``bins`` after ``mass`` in the spectrum."""
    return float(CAL.mass(CAL.bin(mass) + bins))


def toy(masses, cps, tied=None):
    cps = np.atleast_2d(np.asarray(cps, dtype=float))
    return SimpleNamespace(masses=np.asarray(masses, dtype=float), cps=cps, calibration=CAL, tied_to=np.full(cps.shape[1], -1) if tied is None else tied,
                           peak_shape=SimpleNamespace(model=SimpleNamespace(resolution=lambda mass: np.full_like(np.asarray(mass, dtype=float), 2200.0))))


def left(mass, cps):
    return Unexplained(mass, cps, 0.1, "", 3.0, (), (), ())


def test_left_over_signal_at_one_delay_after_the_strong_peaks_is_an_echo():
    fit = toy(STRONG, [1000.0] * 6)
    places = [left(after(mass, DELAY + shift), share * 1000.0) for mass, shift, share in zip(STRONG, (-4, 3, 0, -2, 5, 1), (0.03, 0.01, 0.05, 0.02, 0.04, 0.03))]
    (echo,) = find_echo(fit, places, NAMES)
    assert echo.delay == pytest.approx(DELAY + 0.5) and echo.listed == ()
    assert [name for name, _, _ in echo.places] == NAMES and [share for _, _, share in echo.places] == pytest.approx([0.03, 0.01, 0.05, 0.02, 0.04, 0.03])
    assert echo.places[0][1] == pytest.approx(after(45.0, DELAY - 4))
    told = echo_check((echo,))
    assert told.passed is None and told.step == "Echo" and told.limit == "for information"
    assert told.result.startswith("yes: 160 bins after 6 strong peaks, 1 to 5 % of them (left over at m/z 45.") and "listed" not in told.result
    assert echo_check(()).result == "none found in the left-over signal" and echo_check(()).passed is None


def test_a_constant_difference_in_mass_is_no_echo_nor_are_too_few_places():
    fit = toy(STRONG, [1000.0] * 6)
    same_mass = [left(mass + 0.1, 30.0) for mass in STRONG]              # as ions of one family lie: 251 bins at m/z 45, 125 at m/z 181
    assert find_echo(fit, same_mass, NAMES) == ()
    three = [left(after(mass), 30.0) for mass in STRONG[:3]]
    assert find_echo(fit, three, NAMES) == () and len(find_echo(fit, three, NAMES, min_places=3)) == 1
    assert find_echo(fit, [], NAMES) == ()


def test_only_clear_left_over_signal_that_is_small_beside_the_peak_before_it_counts():
    fit = toy(STRONG, [1000.0] * 6)
    places = [left(after(mass), 30.0) for mass in STRONG]
    assert len(find_echo(fit, places, NAMES)[0].places) == 6
    weak = [left(after(mass), 4.0) for mass in STRONG[:3]] + places[3:]   # below what counts as a strong peak
    assert find_echo(fit, weak, NAMES) == () and len(find_echo(fit, weak, NAMES, min_cps=4.0)[0].places) == 6
    large = [left(after(mass), 101.0) for mass in STRONG[:3]] + places[3:]   # more than a tenth of the peak: a peak of its own
    assert find_echo(fit, large, NAMES) == () and len(find_echo(fit, large, NAMES, max_share=0.11)[0].places) == 6
    before = [left(after(mass, -DELAY), 30.0) for mass in STRONG]
    assert find_echo(fit, before, NAMES) == ()
    far = [left(after(mass, 9.0 * 26.0 * np.sqrt(mass / 45.0)), 30.0) for mass in STRONG]   # nine peak widths: no peak within reach
    assert find_echo(fit, far, NAMES) == ()


def test_the_echo_belongs_to_the_largest_peak_near_it():
    masses = STRONG + [after(mass, -40.0) for mass in STRONG]             # a larger peak 40 bins before each: the echo is its echo
    fit = toy(masses, [1000.0] * 6 + [5000.0] * 6)
    places = [left(after(mass), 30.0) for mass in STRONG]
    (echo,) = find_echo(fit, places, NAMES + [f"L{mass:.0f}" for mass in STRONG])
    assert echo.delay == pytest.approx(DELAY + 40.0) and [name for name, _, _ in echo.places] == [f"L{mass:.0f}" for mass in STRONG]
    assert [share for _, _, share in echo.places] == pytest.approx([0.006] * 6)


def test_places_spread_over_all_delays_gather_nowhere():
    masses = np.linspace(40.0, 300.0, 40)
    fit = toy(masses, [1000.0] * 40)
    width = [float(CAL.bin(mass * (1 + 0.5 / 2200.0)) - CAL.bin(mass * (1 - 0.5 / 2200.0))) for mass in masses]
    spread = [left(after(mass, (1.5 + 6.4 * (n % 20) / 20.0) * w), 30.0) for n, (mass, w) in enumerate(zip(masses, width))]
    assert find_echo(fit, spread, [str(n) for n in range(40)]) == ()
    assert find_echo(fit, spread, [str(n) for n in range(40)], min_places=2, chance=0.1) != ()   # two share each delay: not more than chance gives


def test_a_listed_peak_at_the_echo_that_follows_the_strong_peak_in_time_is_named():
    rng = np.random.default_rng(1)
    course = 1000.0 * (1.0 + np.sin(np.linspace(0.0, 20.0, 400)) ** 2)
    width = 93.0 / 2200.0
    listed = [after(93.0) + 1.0 * width, after(121.0), after(181.0) + 1.0 * width, after(45.0) + 2.0 * width]
    series = [course] * 6 + [0.02 * course + rng.normal(0.0, 1.0, 400),   # one peak width beside the left-over signal, follows the peak
                             0.02 * course + rng.normal(0.0, 1.0, 400),   # at the delay itself (nothing is left over there), follows
                             rng.normal(30.0, 1.0, 400),                  # beside the left-over signal, but with a course of its own
                             0.02 * course]                               # follows, but two peak widths away
    fit = toy(STRONG + listed, np.array(series).T)
    names = NAMES + ["Beside", "At", "Own", "Far"]
    places = [left(after(mass), 30.0) for mass in STRONG if mass != 121.0]
    (echo,) = find_echo(fit, places, names)
    assert [(name, strong) for name, strong, _ in echo.listed] == [("Beside", "P93"), ("At", "P121")]
    assert all(together > 0.95 for _, _, together in echo.listed)
    assert "listed peaks at such a place that follow the strong peak in time and may be no ions of their own: Beside (after P93), At (after P121)" in echo_check((echo,)).result
    assert find_echo(fit, places, names, min_correlation=1.01)[0].listed == ()
    tied = toy(STRONG + listed, np.array(series).T, tied=np.array([-1] * 6 + [3, -1, -1, -1]))   # an isotope peak tied to its ion is not judged
    assert [name for name, _, _ in find_echo(tied, places, names)[0].listed] == ["At"]


# ── In a processed file ───────────────────────────────────────────────────────

HEAD = "Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks\n"
IONS = ["H3[18O]+", "C2H5O+", "C3H7O+", "C4H9O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
SETTINGS = ('[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\nselect = false\n'
            'ions = ["H3[18O]+", "C2H5O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]\n[output]\nhistory = false\n{more}')


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("echo")
    (folder / "table.csv").write_text(HEAD + "".join(f"1;{ion};{ion};{ion_mass(ion):.6f};0;0;1;M;N;1;1;none\n" for ion in IONS), encoding="latin1")
    peaks = [(ion_mass(ion), 40000.0) for ion in IONS]
    write_raw_file(folder / "echo.h5", peaks + [(after(ion_mass(ion)), 1200.0) for ion in IONS[1:]], writes=6)
    write_raw_file(folder / "plain.h5", peaks, writes=6)
    return folder


def run(folder, raw, out, more=""):
    (folder / "settings.toml").write_text(SETTINGS.format(more=more), encoding="utf-8")
    done = process_file(folder / raw, load_config(folder / "settings.toml"), folder / out)
    return done, Result.open(done.result)


def test_the_echo_is_told_in_the_checks_and_at_the_left_over_signal(folder):
    done, result = run(folder, "echo.h5", "out")
    check = next(c for c in done.checks if c.question.startswith("Does a small peak follow the strong peaks at a fixed delay"))
    assert check.passed is None and "3 to 3 % of them (left over at m/z 45.1" in check.result
    assert "Echo" not in done.delivery   # told for information: it decides nothing
    echoes = [place for place in result.unexplained if place["suggestions"].startswith("echo of ")]
    assert len(echoes) >= 4 and check.result.startswith(f"yes: 160 bins after {len(echoes)} strong peaks")
    assert echoes[0]["suggestions"].startswith("echo of C") and "the same delay in flight time" in echoes[0]["suggestions"]
    expected = [after(ion_mass(ion)) for ion in IONS[1:]]
    assert all(min(abs(place["mass"] - mass) for mass in expected) < 0.25 * place["mass"] / 2200.0 for place in echoes)   # a quarter of a peak width
    assert all(proposals(place["suggestions"], "x") == [] for place in echoes)   # nothing is proposed for an echo
    with open(done.result.with_name(done.result.name.replace(".nc", ".unexplained.csv")), newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    named = [row["echo_of"] for row in rows if row["echo_of"]]
    assert len(named) == len(echoes) and set(IONS[1:5]) <= set(named) <= set(IONS[1:])


def test_without_an_echo_none_is_told_and_the_settings_decide_what_counts(folder):
    done, result = run(folder, "plain.h5", "plain")
    check = next(c for c in done.checks if c.question.startswith("Does a small peak follow"))
    assert check.result == "none found in the left-over signal" and not any("echo of" in place["suggestions"] for place in result.unexplained)
    strict, _ = run(folder, "echo.h5", "strict", "[review]\necho_places = 7\n")
    assert next(c for c in strict.checks if c.question.startswith("Does a small peak follow")).result.startswith("none found")
    small, _ = run(folder, "echo.h5", "small", "[review]\necho_share = 0.01\n")
    assert next(c for c in small.checks if c.question.startswith("Does a small peak follow")).result.startswith("none found")
    same, _ = run(folder, "echo.h5", "same")
    assert np.array_equal(Result.open(same.result).cps, Result.open(strict.result).cps, equal_nan=True)   # the search changes no value


def test_an_echo_is_no_candidate_for_a_new_peak():
    assert proposals("echo of X_59 (the same delay in flight time as after the other strong peaks); C3H9O+ (+3 ppm, library)", "30 cps") == []
    assert proposals("C3H9O+ (+3 ppm, library)", "30 cps") != []
