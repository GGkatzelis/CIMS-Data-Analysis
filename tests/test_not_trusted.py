"""A peak that a check speaks against is marked as not to be trusted; the file stands while such peaks hold little of the signal."""
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.evaluation import compound_signal, off_their_mass
from fairtof.identity import Identity, Verdict, isotope_check
from fairtof.process import process_file
from fairtof.results import Result
from test_identity import LIBRARY, SETTINGS, TABLE, C13
from fairtof.peaklist import ion_mass


def item(name, verdict):
    return Identity(name, isotope_step=1, isotope_ratio=0.04, isotope_sigma=0.001, verdicts=(Verdict("X+", 0.0, "", 1.0, verdict, 0.05),))


def test_the_isotope_check_stands_while_the_peaks_that_fall_short_hold_little_signal():
    items = [item("Small", "does not fit"), item("Large", "fits"), item("Source", "does not fit")]
    apart = [False, False, True]
    little = isotope_check(items, apart=apart, signal=[4.0, 96.0, 1e6])
    assert little.passed is True and "1 too little, marked as not to be trusted (4 % of the signal of the compounds): Small (-20 %)" in little.result
    assert little.limit == "those below by more than 5 % or 3 uncertainties hold at most 5 % of the signal of the compounds"
    much = isotope_check(items, apart=apart, signal=[6.0, 94.0, 1e6])
    assert much.passed is False and "(6 % of the signal of the compounds)" in much.result
    assert isotope_check(items, apart=apart, signal=[6.0, 94.0, 1e6], most=0.06).passed is True
    assert isotope_check(items, apart=apart, signal=[6.0, np.nan, -5.0]).passed is False       # no other signal: all of it falls short
    assert isotope_check(items, apart=apart).passed is False and "marked" not in isotope_check(items, apart=apart).result   # without the signal
    fine = isotope_check(items[1:2], signal=[96.0])
    assert fine.passed is True and "too little" not in fine.result


def test_the_signal_of_the_compounds_and_the_peaks_off_their_mass():
    def peak(cps, independent=False, error=np.nan):
        return SimpleNamespace(mean_cps=cps, independent=independent, mass_error_ppm=error)

    ev = SimpleNamespace(peaks=[peak(1e6), peak(50.0, True, -15.0), peak(30.0, True, 4.0), peak(-2.0), peak(np.nan), peak(20.0, False, 40.0)],
                         source_related=np.array([True, False, False, False, False, False]), beside_source=np.array([False] * 5 + [True]))
    assert compound_signal(ev) == 80.0                                    # without the source ion, the peak beside it, and what is not positive
    assert list(off_their_mass(ev)) == [False, True, False, False, False, False] and not off_their_mass(ev, 20.0).any()
    ev.source_related = None
    assert compound_signal(ev) == 1e6 + 80.0


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("trust")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "known.txt").write_text(LIBRARY, encoding="latin1")
    ions = [(ion_mass(ion), 40000.0) for ion in ("H3[18O]+", "C2H5O+", "C3H7O+", "C4H9O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+")]
    ions += [(ion_mass("C7H9+"), 40000.0), (ion_mass("[13C]C6H9+"), 40000.0 * 7 * C13),
             (ion_mass("C7H9O+"), 40000.0), (ion_mass("[13C]C6H9O+"), 40000.0 * 7 * C13)]
    ions += [(ion_mass(ion), 40000.0) for ion in ("C4H5O2+", "C5H9O+", "C6H9O+", "C7H13+")]
    write_raw_file(folder / "raw.h5", ions, writes=6)
    return folder


def run(folder, out, more=""):
    (folder / "settings.toml").write_text(SETTINGS + more, encoding="utf-8")
    done = process_file(folder / "raw.h5", load_config(folder / "settings.toml"), folder / out)
    return done, Result.open(done.result)


def test_a_peak_without_its_isotope_peak_is_marked_and_the_limit_on_its_share_decides_on_the_file(folder):
    strict, result = run(folder, "strict")
    k = result.index("Butanone_73")                                       # the raw file holds no isotope peak of it
    assert result.not_trusted[k] and "not to be trusted: its isotope peak holds -" in result.remarks[k]
    assert "of the signal its formula needs" in result.remarks[k] and not result.not_trusted[result.index("Toluene_93")]
    check = next(c for c in strict.checks if c.step == "Isotopes" and "stands free" in c.question)
    assert check.passed is False and "Isotopes" in strict.delivery       # most ions of this file lack their isotope peak: far more than 5 % of the signal
    lenient, same = run(folder, "lenient", "[checks]\ndoubtful_share = 0.9\n")
    check = next(c for c in lenient.checks if c.step == "Isotopes" and "stands free" in c.question)
    assert check.passed is True and "Butanone_73 (-" in check.result and "hold at most 90 % of the signal" in check.limit
    assert "Isotopes" not in lenient.delivery and same.not_trusted[k]    # the mark stays, the file stands
    assert np.array_equal(result.cps, same.cps, equal_nan=True)          # and no value changes
    with netCDF4.Dataset(result.path) as data:
        assert list(np.flatnonzero(np.asarray(data["peak_not_trusted"][:]) > 0.5)) == list(np.flatnonzero(result.not_trusted))
        assert "not to be trusted" in data["peak_not_trusted"].long_name


def test_a_peak_off_the_mass_of_its_formula_is_marked_and_the_limit_on_its_share_decides(folder):
    strict, result = run(folder, "strict2")
    check = next(c for c in strict.checks if c.step == "Mass assignment" and "sit at the mass" in c.question)
    off = [name for name, remark in zip(result.names, result.remarks) if "ppm from the mass of its formula" in remark]
    assert off and check.passed is False and all(name in check.result for name in off)
    assert "outside and marked as not to be trusted (" in check.result and all(result.not_trusted[result.index(name)] for name in off)
    assert check.limit == "those outside hold at most 5 % of the signal of the compounds"
    lenient, _ = run(folder, "lenient2", "[checks]\ndoubtful_share = 0.9\n")
    check = next(c for c in lenient.checks if c.step == "Mass assignment" and "sit at the mass" in c.question)
    assert check.passed is True and all(name in check.result for name in off) and "at most 90 %" in check.limit
