"""A peak cannot hold fewer than no ions: one fitted clearly below zero is held at zero and the others are fitted without it."""
import netCDF4
import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.fit import PeakFitter, drop_negative, fit_file
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from test_fit import CAL, FWHM_100, N, SHAPE, FakeRaw
from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE
from test_speed_same_values import ISOTOPES, MASSES, model

CALIBRANTS = [m for m, _ in FakeRaw.CALIBRANTS]
AREAS = np.array([5e5, 300.0, 200.0, 100.0, 4000.0, 50.0, 20.0])


def test_a_fitter_without_a_peak_is_the_fitter_that_never_had_it():
    whole = PeakFitter(MASSES, CAL, model(), N, isotope_peaks=ISOTOPES)
    data = whole.model(np.append(AREAS, 0.0)) + 0.3
    before = whole.fit(data, np.full(N, 0.3), 0.5)
    for gone in ([2], [1, 4], [0]):                                      # one of two neighbours, peaks of two groups, the ion with its own shape
        kept = [k for k in range(len(MASSES)) if k not in gone]
        less = whole.without(gone)
        never = PeakFitter(MASSES[kept], CAL, model(), N, isotope_peaks=[ISOTOPES[k] for k in kept])
        areas, sigma = less.fit(data, np.full(N, 0.3), 0.5)
        expected, expected_sigma = never.fit(data, np.full(N, 0.3), 0.5)
        assert areas[0, kept] == pytest.approx(expected[0], rel=1e-10, nan_ok=True) and sigma[0, kept] == pytest.approx(expected_sigma[0], rel=1e-10, nan_ok=True)
        assert np.all(areas[0, gone] == 0.0) and np.all(sigma[0, gone] == 0.0) and list(np.flatnonzero(less.absent)) == gone
        assert less.model(areas[0]) == pytest.approx(never.model(expected[0]), abs=1e-9)        # its isotope peaks are gone with it
        assert less.inflation[kept] == pytest.approx(never.inflation, nan_ok=True)
    again = whole.fit(data, np.full(N, 0.3), 0.5)                         # the fitter itself is as it was
    assert not whole.absent.any() and np.array_equal(again[0], before[0], equal_nan=True) and np.array_equal(again[1], before[1], equal_nan=True)
    twice = whole.without([1]).without([2])                                # both peaks of a group: nothing is left to fit there
    areas, _ = twice.fit(data, np.full(N, 0.3), 0.5)
    assert list(np.flatnonzero(twice.absent)) == [1, 2] and areas[0, 0] == pytest.approx(before[0][0, 0], rel=1e-6)
    assert sorted(int(k) for members in whole.groups() for k in members) == list(np.flatnonzero(whole.inside))   # every fitted peak is in one group


def test_the_clearly_negative_peak_of_each_group_goes_first_and_noise_stays():
    width = FWHM_100
    real = PeakFitter(np.array([60.0, 100.0, 150.0]), CAL, SHAPE, N)
    base = np.full(N, 1.0)
    data = real.model(np.array([400.0, 3000.0, 0.0])) + 1.0               # one peak at m/z 100 and nothing at 150

    def listed(*offsets):                                                 # the list has m/z 100 too high, with neighbours that are not there
        return PeakFitter(np.array([60.0] + [100.0 + offset * width for offset in offsets] + [150.0]), CAL, SHAPE, N)

    plain = listed(0.4, 1.3, 2.3)
    areas, sigma = plain.fit(data, base, 1.0)
    assert areas[0, 2] / sigma[0, 2] < -20.0 and areas[0, 3] / sigma[0, 3] > 5.0 and areas[0, 1] + areas[0, 2] + areas[0, 3] < 2200.0
    kept = drop_negative(plain, data, base, 1.0, 3.0)
    assert list(np.flatnonzero(kept.absent)) == [2] and not plain.absent.any()
    after, after_sigma = kept.fit(data, base, 1.0)
    assert after[0, 3] < 0.0 and after[0, 3] / after_sigma[0, 3] > -3.0   # below zero within its uncertainty: left as fitted
    assert after[0, [1, 3]] == pytest.approx(listed(0.4, 2.3).fit(data, base, 1.0)[0][0, [1, 2]], rel=1e-10)
    assert after[0, 0] == pytest.approx(400.0, rel=1e-6) and after[0, 4] == pytest.approx(0.0, abs=1e-6)   # the other groups are as they were
    # Taking one out changes the others: here the third peak is positive at first and clearly negative once the second is gone.
    chain = listed(0.4, 1.2, 2.0)
    first, first_sigma = chain.fit(data, base, 1.0)
    assert first[0, 3] / first_sigma[0, 3] > 10.0
    assert list(np.flatnonzero(drop_negative(chain, data, base, 1.0, 3.0).absent)) == [2, 3]
    assert list(np.flatnonzero(drop_negative(chain, data, base, 1.0, 40.0).absent)) == []      # the limit is the caller's
    assert drop_negative(chain, data, base, 1.0, np.inf) is chain and drop_negative(real, data, base, 1.0, 3.0) is real
    assert drop_negative(real, np.zeros(N), None, 1.0, 3.0) is real      # no signal at all: no uncertainty, nothing to judge


class WrongList(FakeRaw):
    """One peak at m/z 100; the list has it 0.4 peak widths too high and a second peak beside it, which the fit makes negative."""

    PEAKS = [(45.0335, 800.0), (100.0, 3000.0), (137.1325, 40.0)]


LISTED = [45.0335, 100.0 + 0.4 * FWHM_100, 100.0 + 1.3 * FWHM_100, 137.1325, 137.1325 + 3.0 * FWHM_100]


def test_a_file_holds_the_negative_peak_at_zero_and_fits_the_rest_as_without_it():
    plain = fit_file(WrongList(), LISTED, CALIBRANTS, model="sqrt")
    held = fit_file(WrongList(), LISTED, CALIBRANTS, model="sqrt", negative_sigmas=3.0)
    never = fit_file(WrongList(), [LISTED[k] for k in (0, 1, 3, 4)], CALIBRANTS, model="sqrt")
    assert plain.set_to_zero is None and plain.cps[:, 2].mean() * 30.0 < -400.0     # as fitted: far below zero, its neighbour too large by as much
    assert list(held.set_to_zero) == [0.0, 0.0, 1.0, 0.0, 0.0] and np.all(held.cps[:, 2] == 0.0)
    assert held.cps[:, [0, 1, 3, 4]] == pytest.approx(never.cps, rel=1e-9, abs=1e-9) and held.sigma[:, [0, 1, 3, 4]] == pytest.approx(never.sigma, rel=1e-9)
    assert np.array_equal(held.sigma[:, 2], plain.sigma[:, 2]) and np.all(held.sigma[:, 2] > 0)    # what could have been told of it
    assert held.cps[:, 1].mean() < plain.cps[:, 1].mean() and held.mean_model == pytest.approx(never.mean_model, abs=1e-9)
    # The peak where nothing is scatters around zero and is left alone: held at zero when below, its average would be too large.
    assert np.array_equal(held.cps[:, 4], plain.cps[:, 4]) and (held.cps[:, 4] < 0).any() and (held.cps[:, 4] > 0).any()
    assert np.array_equal(fit_file(WrongList(), LISTED, CALIBRANTS, model="sqrt", negative_sigmas=1e9).cps, plain.cps)
    tied = fit_file(WrongList(), LISTED + [101.0 + 1.3 * FWHM_100], CALIBRANTS, model="sqrt", negative_sigmas=3.0,
                    isotope_peaks=[[], [], [(101.0 + 1.3 * FWHM_100, 0.05)], [], [], []], tied=[None, None, None, None, None, (2, 0.05)])
    assert tied.set_to_zero[5] == 1.0 and np.all(tied.cps[:, 5] == 0.0)    # a listed isotope peak follows its ion, also to zero


def test_a_processed_file_says_which_peaks_were_held_at_zero(tmp_path, write_raw_file):
    acetone = ion_mass("C3H7O+")
    width = acetone / 2200.0
    table = RESULT_TABLE + f"1;Shifted_59;C2H3O2+;{acetone + 1.3 * width:.6f};0;0;1;M;N;1;1;none\n"
    table = table.replace("C3H7O+;59.049141", f"C3H7O+;{acetone + 0.4 * width:.6f}")          # the list has acetone too high
    (tmp_path / "table.csv").write_text(table, encoding="latin1")
    write_raw_file(tmp_path / "raw.h5", [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()])
    settings = RESULT_SETTINGS
    (tmp_path / "settings.toml").write_text(settings, encoding="utf-8")
    done = process_file(tmp_path / "raw.h5", load_config(tmp_path / "settings.toml"), tmp_path / "out")
    with netCDF4.Dataset(done.result) as data:
        names = [str(name) for name in data.variables["peak_name"][:]]
        share = np.asarray(data.variables["peak_set_to_zero"][:], dtype=float)
        cps = np.asarray(data.variables["cps"][:], dtype=float)
        assert "held at zero" in data.variables["peak_set_to_zero"].comment and "negative_sigmas" in data.variables["peak_set_to_zero"].comment
    k = names.index("Shifted_59")
    assert share[k] == 1.0 and np.all(cps[:, k] == 0.0) and share.sum() == 1.0
    checks = (tmp_path / "out" / "raw.fairtof.peak_checks.csv").read_text(encoding="utf-8")
    line = next(row for row in checks.splitlines() if row.startswith("Shifted_59"))
    assert "held at zero in 100 % of the file" in line and "negative" not in line.replace("fitted clearly below zero", "")
    (tmp_path / "as_fitted.toml").write_text(settings + "\n[fit]\nnegative_sigmas = inf\n", encoding="utf-8")
    plain = process_file(tmp_path / "raw.h5", load_config(tmp_path / "as_fitted.toml"), tmp_path / "plain")
    with netCDF4.Dataset(plain.result) as data:
        assert "peak_set_to_zero" not in data.variables and np.asarray(data.variables["cps"][:], dtype=float)[:, k].mean() < 0.0


@pytest.mark.parametrize("ions, held", [(10.0, True), (6.0, False)], ids=["clear in the whole file only", "within the uncertainty also there"])
def test_the_average_of_the_whole_file_shows_what_no_single_block_does(ions, held):
    class Weak(FakeRaw):
        PEAKS = [(45.0335, 800.0), (100.0, ions), (137.1325, 40.0)]

    listed = [45.0335, 100.0 + 0.4 * FWHM_100, 100.0 + 1.3 * FWHM_100, 137.1325]
    plain = fit_file(Weak(40), listed, CALIBRANTS, model="sqrt", block=5)
    blocks = plain.cps[:, 2].reshape(8, 5).mean(axis=1) / (np.sqrt((plain.sigma[:, 2] ** 2).reshape(8, 5).sum(axis=1)) / 5.0)
    whole = plain.cps[:, 2].mean() / (np.sqrt((plain.sigma[:, 2] ** 2).sum()) / 40.0)
    assert np.all(blocks > -3.0) and (whole < -3.0) == held               # no block alone says it
    kept = fit_file(Weak(40), listed, CALIBRANTS, model="sqrt", block=5, negative_sigmas=3.0)
    if held:
        never = fit_file(Weak(40), [listed[k] for k in (0, 1, 3)], CALIBRANTS, model="sqrt", block=5)
        assert list(kept.set_to_zero) == [0.0, 0.0, 1.0, 0.0] and kept.cps[:, [0, 1, 3]] == pytest.approx(never.cps, rel=1e-9, abs=1e-9)
        assert np.array_equal(kept.calibration_parameters, plain.calibration_parameters) and np.array_equal(kept.baseline_nodes, plain.baseline_nodes)
    else:                                                                 # left as fitted: the same values to the last digit
        assert not kept.set_to_zero.any() and np.array_equal(kept.cps, plain.cps) and np.array_equal(kept.sigma, plain.sigma)
        assert np.array_equal(kept.mean_spectrum, plain.mean_spectrum) and np.array_equal(kept.mean_model, plain.mean_model)
