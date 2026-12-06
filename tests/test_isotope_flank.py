"""The isotope ratio of a peak whose isotope peak lies under the flank of a larger peak: measured only as well as flanks are reproduced."""
from types import SimpleNamespace

import numpy as np
import pytest

import fairtof.identity as identity
import fairtof.process as process
from fairtof.config import load_config
from fairtof.diagnostics import LeftOver
from fairtof.identity import flank_misfit, identify
from fairtof.peaklist import ion_mass

HEAD = "Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks\n"
SETTINGS = ('[peak_table]\npath = "table.csv"\n[calibration]\nmodel = "sqrt"\nblock = 5\nselect = false\n'
            'ions = ["H3[18O]+", "C2H5O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]\n[output]\nhistory = false\n')
C13 = 0.0108157
HEAVY = ion_mass("[13C]C6H9+")
BESIDE = HEAVY + 2.0 * HEAVY / 2200.0                                     # two peak widths above the isotope peak of toluene


class Flanks:
    """Stands in for `diagnostics.LeftOver`: at each place the left-over is a given share of the fitted signal."""

    def __init__(self, shares, noise=1e-4, outside=()):
        self.shares, self.noise, self.outside, self.asked = list(shares), noise, outside, []

    def at(self, mass):
        self.asked.append(mass)
        if any(low <= mass <= high for low, high in self.outside):
            return None
        share = self.shares[(len(self.asked) - 1) % len(self.shares)]
        return mass, share * 1000.0, self.noise * 1000.0, 1000.0, mass / 2000.0, self.noise * 1000.0


def toy(shares, n=4, **more):
    fit = SimpleNamespace(peak_shape=SimpleNamespace(model=SimpleNamespace(resolution=lambda mass: 2000.0)))
    masses, flanks = 100.0 + 10.0 * np.arange(n), Flanks(shares, **more)
    return fit, flanks, masses


def test_the_misfit_of_the_flanks_is_what_68_percent_of_the_places_beside_the_peaks_stay_below():
    shares = [0.001, -0.002, 0.003, -0.004, 0.005, -0.006, 0.007, -0.008]
    fit, flanks, masses = toy(shares)
    assert flank_misfit(fit, flanks, masses, None, np.ones(4, dtype=bool)) == pytest.approx(np.percentile(np.abs(shares), 68.0))
    assert flanks.asked[:2] == pytest.approx([100.0 - 1.5 * 0.05, 100.0 + 1.5 * 0.05])    # one and a half peak widths to either side
    free = np.array([True, False, True, True])                           # only beside peaks that are fitted freely
    fit, flanks, masses = toy(shares)
    flank_misfit(fit, flanks, masses, None, free)
    assert len(flanks.asked) == 6 and not any(105.0 < mass < 115.0 for mass in flanks.asked)


def test_too_few_places_or_too_few_counts_say_nothing_about_the_flanks():
    fit, flanks, masses = toy([0.01], n=2)                               # four places: fewer than five
    assert flank_misfit(fit, flanks, masses, None, np.ones(2, dtype=bool)) == 0.0
    fit, flanks, masses = toy([0.01], n=3)
    assert flank_misfit(fit, flanks, masses, None, np.ones(3, dtype=bool)) == pytest.approx(0.01)
    fit, flanks, masses = toy([0.01], noise=2e-3)                        # counting scatter above a tenth of a percent of the signal
    assert flank_misfit(fit, flanks, masses, None, np.ones(4, dtype=bool)) == 0.0
    fit, flanks, masses = toy([0.01], n=3, outside=[(99.0, 101.0)])      # places outside the recorded range are left out
    assert flank_misfit(fit, flanks, masses, None, np.ones(3, dtype=bool)) == 0.0


@pytest.fixture(scope="module")
def given(tmp_path_factory, write_raw_file):
    """What `identify` is given for a file with toluene, its 13C peak, and a strong peak two peak widths beside that."""
    folder = tmp_path_factory.mktemp("flank")
    rows = [("Water_21", "H3[18O]+", None), ("Acetaldehyde_45", "C2H5O+", None), ("Acetone_59", "C3H7O+", None), ("Butanone_73", "C4H9O+", None),
            ("Toluene_93", "C7H9+", None), ("Beside_94", "", BESIDE), ("Standard_181", "C6H4Cl3+", None), ("Standard_183", "C6H4Cl2[37Cl]+", None)]
    table = HEAD + "".join(f"1;{name};{formula};{ion_mass(formula) if mass is None else mass:.6f};0;0;1;M;N;1;1;none\n" for name, formula, mass in rows)
    (folder / "table.csv").write_text(table, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    ions = [(ion_mass(formula) if mass is None else mass, 40000.0) for _, formula, mass in rows]
    ions += [(HEAVY, 40000.0 * 7 * C13), (ion_mass("[13C]C3H9O+"), 40000.0 * 4 * C13)]
    write_raw_file(folder / "raw.h5", ions, writes=6)
    kept, original = {}, process.identify

    def keep(*args, **kwargs):
        kept["args"], kept["kwargs"] = args, kwargs
        return original(*args, **kwargs)

    patch = pytest.MonkeyPatch()
    patch.setattr(process, "identify", keep)
    try:
        process.process_file(folder / "raw.h5", load_config(folder / "settings.toml"), folder / "out")
    finally:
        patch.undo()
    return kept


def named(given, name, min_significance=None):
    args = list(given["args"])
    if min_significance is not None:
        args[6] = min_significance
    return next(item for item in identify(*args, **given["kwargs"]) if item.name == name)


def test_under_the_flank_of_a_larger_peak_the_isotope_ratio_is_not_measured(given, monkeypatch):
    exact = named(given, "Toluene_93", 60.0)                              # the synthetic peaks have the measured shape: flanks are reproduced
    assert exact.isotope_step == 1 and exact.listed.isotope == "fits" and exact.isotope_note == ""
    monkeypatch.setattr(identity, "flank_misfit", lambda *args, **kwargs: 0.02)
    under, free = named(given, "Toluene_93", 60.0), named(given, "Butanone_73", 60.0)
    assert under.isotope_step == 0 and np.isnan(under.isotope_ratio) and under.listed.isotope == ""
    assert under.isotope_note == ("its isotope peak lies under larger peaks, which the fit reproduces to 2 % at their flanks: "
                                  "too small beside that")
    assert free.isotope_step == 1 and free.listed.isotope == "fits"       # nothing else lies under the isotope peak of butanone
    assert named(given, "Toluene_93").isotope_step == 2                   # of two isotope peaks, the one known best is taken


def test_a_small_misfit_of_the_flanks_widens_the_uncertainty_of_the_ratio(given, monkeypatch):
    monkeypatch.setattr(identity, "flank_misfit", lambda *args, **kwargs: 0.0)
    exact, alone = named(given, "Toluene_93"), named(given, "Butanone_73")
    monkeypatch.setattr(identity, "flank_misfit", lambda *args, **kwargs: 0.002)
    wider, free = named(given, "Toluene_93"), named(given, "Butanone_73")
    assert wider.isotope_step == 1 and wider.isotope_ratio == exact.isotope_ratio
    under = (wider.isotope_sigma**2 - exact.isotope_sigma**2) ** 0.5 / 0.002   # the signal of the neighbour under the isotope peak, per signal of toluene
    assert 0.05 < under < 0.3
    assert free.isotope_sigma == pytest.approx(alone.isotope_sigma, rel=1e-3)


def test_all_signal_above_the_baseline_at_a_place_is_the_most_a_peak_there_can_be(given):
    fit = given["args"][0]
    everything = LeftOver(fit)
    mean = np.nanmean(fit.cps, axis=0)
    k = int(np.argmin(np.abs(np.asarray(fit.masses) - ion_mass("C4H9O+"))))
    assert everything.all_at(ion_mass("C4H9O+")) * fit.counts_to_cps == pytest.approx(mean[k], rel=0.02)   # a peak alone: all of it
    assert abs(everything.all_at(ion_mass("C4H9O+") + 0.5)) * fit.counts_to_cps < 0.002 * mean[k]          # nothing between the peaks
    assert everything.all_at(1e6) is None                                                                  # outside the recorded range


def test_too_little_left_over_is_not_held_against_a_formula_while_the_signal_at_the_place_is_enough(given, monkeypatch):
    fit = given["args"][0]
    taken = 0.5 * 7 * C13 * float(np.nanmean(fit.cps, axis=0)[list(fit.masses).index(ion_mass("C7H9+"))]) / fit.counts_to_cps

    class Overfitted(LeftOver):
        """As if the peaks fitted around the isotope peak of toluene had taken half of it."""

        def at(self, mass):
            probe = super().at(mass)
            return probe if probe is None or abs(mass - HEAVY) > 1e-3 else (probe[0], probe[1] - taken) + probe[2:]

    monkeypatch.setattr(identity, "LeftOver", Overfitted)
    toluene, butanone = named(given, "Toluene_93", 60.0), named(given, "Butanone_73", 60.0)
    assert toluene.isotope_step == 0 and toluene.listed.isotope == ""
    assert toluene.isotope_note == ("the fit leaves too little at its isotope peak, but the signal there is enough for it: "
                                    "the peaks fitted around it took it")
    assert butanone.isotope_step == 1 and butanone.listed.isotope == "fits"


def test_an_isotope_peak_that_is_not_in_the_spectrum_still_speaks_against_the_formula(given, monkeypatch):
    fit = given["args"][0]
    place = ion_mass("[13C]C3H9O+")
    k = int(np.argmin(np.abs(np.asarray(fit.masses) - ion_mass("C4H9O+"))))
    gone = 4 * C13 * float(np.nanmean(fit.cps, axis=0)[k]) / fit.counts_to_cps

    class Missing(LeftOver):
        """As if the spectrum held nothing at the isotope peak of butanone."""

        def at(self, mass):
            probe = super().at(mass)
            return probe if probe is None or abs(mass - place) > 1e-3 else (probe[0], probe[1] - gone) + probe[2:]

        def all_at(self, mass):
            return super().all_at(mass) - (gone if abs(mass - place) < 1e-3 else 0.0)

    monkeypatch.setattr(identity, "LeftOver", Missing)
    butanone = named(given, "Butanone_73", 60.0)
    assert butanone.isotope_step == 1 and butanone.listed.isotope == "does not fit" and abs(butanone.isotope_ratio) < 0.003
