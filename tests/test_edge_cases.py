"""Inputs at the edge of what the code is made for: wrong settings, ions outside the recorded
range, files shorter than one block, too few usable calibration ions, raw files the reader does
not support. Each case must end in a clear message or a sensible result, never in a crash from
deep inside or in a silently wrong number.
"""
import warnings

import netCDF4
import numpy as np
import pytest

from fairtof.baseline import measure_baseline
from fairtof.config import load_config
from fairtof.io import TofDaqFile
from fairtof.masscal import (Calibration, coarse_calibration, _robust_calibration, calibrate_file, calibrate_spectrum, fit_calibration,
                             leave_one_out_ppm, peak_position, select_calibrants)
from fairtof.peaklist import ion_mass
from fairtof.process import calibration_candidates, load_peak_list, process_file, tied_peaks
from fairtof.synthetic import synthetic_spectrum

N = 240_000  # bins, reaching m/z 198
CAL = Calibration(16854.0, 2935.0)
STRONG = ["H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Water_21;H3[18O]+;21.022086;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Standard_181;C6H4Cl3+;180.937310;0;0;1;M;N;1;1;none
1;Standard_183;C6H4Cl2[37Cl]+;182.934360;0;0;1;M;N;1;1;none
1;No_formula_150;unknown;150.1;0;0;1;M;N;1;1;none
1;Wrong_mass_110;C7H9O+;110.1;0;0;1;M;N;1;1;none
"""
BASE = """
[peak_table]
path = "table.csv"
[calibration]
model = "sqrt"
block = 5
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("edge")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    write_raw_file(folder / "strong.h5", [(ion_mass(ion), 40000.0) for ion in STRONG])
    return folder


def settings(folder, text, name="settings.toml"):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


# ── Settings ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, message", [
    ("[peak_table\npath = 1", "settings.toml"),                                             # not valid TOML
    ("[calibration]\nmodel = \"sqrt\"\n", "missing setting 'path'"),
    (BASE + 'ions = "H3[18O]+"\n', "must be a list of ion formulas"),
    (BASE + "ions = [21.02, 59.05, 93.07]\n", "must be a list of ion formulas"),
    (BASE + 'select = false\nuse_peak_list = true\nions = ["H3[18O]+", "C3H7O+", "C7H9+"]\n', "needs 'select = true'"),
    (BASE + 'select = false\nions = ["H3[18O]+", "C3H7O+"]\n', "at least three ions"),
    (BASE + "select = false\n", "missing setting 'ions'"),
    (BASE + 'ions = ["H3[18O]+", "C3H7O+", "C3H7O+", "C7H9+"]\n', "names an ion twice"),
    (BASE.replace("sqrt", "cubic"), "must be \"power\" or \"sqrt\""),
    (BASE.replace("block = 5", "block = 0"), "whole number of spectra"),
    (BASE.replace("block = 5", "block = 2.5"), "whole number of spectra"),
    (BASE + 'ions = ["H3[18O]+", "C3H7O+", "C7H9+"]\n[peak_shape]\nions = []\n', "must be one or more of the"),
    (BASE + "[instrument]\nblanked = [18.5, 19.5]\n", "must be a list of m/z ranges"),
    (BASE + "[instrument]\nblanked = [[19.5, 18.5]]\n", "must be a list of m/z ranges"),
    (BASE + "[instrument]\nblanked = [[18.5, 19.5, 20.0]]\n", "must be a list of m/z ranges"),
    (BASE + 'ions = ["H3O+", "C3H7O+", "C7H9+"]\n[instrument]\nblanked = [[18.5, 19.5]]\n', "lie in a mass range"),
    (BASE.replace("[calibration]", 'extra_ions = ["H5O2+"]\n[calibration]') + "[instrument]\nblanked = [[36.5, 37.5]]\n", "lie in a mass range"),
    (BASE.replace("[calibration]", "suggest_elements = [\"S\"]\n[calibration]"), "largest number of atoms per element"),
    (BASE.replace("[calibration]", "suggest_elements = { S = 0 }\n[calibration]"), "largest number of atoms per element"),
    (BASE.replace("[calibration]", "suggest_elements = { Xe = 1 }\n[calibration]"), "cannot be added"),
    (BASE + "[instrument]\nchanged = \"last autumn\"\n", "must be a date"),
    (BASE + "[instrument]\nchanged = 3\n", "must be a date"),
])
def test_wrong_settings_are_reported_with_the_file_name(folder, text, message):
    with pytest.raises(ValueError) as problem:
        load_config(settings(folder, text))
    assert message in str(problem.value) and "settings.toml" in str(problem.value)


def test_defaults_and_relative_paths_of_the_settings(folder):
    config = load_config(settings(folder, BASE + '[output]\ndirectory = "results"\n'))
    assert config.select_calibrants and config.use_peak_list and config.calibration_ions == ()
    assert config.min_ions == 5000.0 and config.max_offset_ppm == 5.0 and config.search_ppm == 300.0
    assert config.tie_listed_isotopes and config.review and not config.report and not config.shape_ions_given
    assert config.output_directory == folder / "results" and config.peak_table == folder / "table.csv"
    absolute = load_config(settings(folder, BASE.replace("table.csv", (folder / "table.csv").as_posix())
                                    + f'[output]\ndirectory = "{(folder / "abs").as_posix()}"\n'))
    assert absolute.output_directory == folder / "abs" and absolute.peak_table == folder / "table.csv"
    off = load_config(settings(folder, BASE + 'select = false\nions = ["H3[18O]+", "C3H7O+", "C7H9+"]\n'))
    assert not off.select_calibrants and not off.use_peak_list  # the peak list is only used when ions are tested
    assert config.history and config.changed is None
    dated = load_config(settings(folder, BASE + "[instrument]\nchanged = 2023-09-01\n[output]\nhistory = false\n"))
    assert dated.changed == "2023-09-01" and not dated.history       # a date as TOML writes it, or as text
    assert load_config(settings(folder, BASE + '[instrument]\nchanged = "2023-09-01"\n')).changed == "2023-09-01"


# ── Calibration candidates from the peak list ────────────────────────────────

def test_candidates_are_the_rows_whose_mass_is_that_of_their_formula(folder):
    config = load_config(settings(folder, BASE + 'ions = ["C7H9+"]\n'))
    peak_list = load_peak_list(config)
    names = [peak_list.names[k] for k in calibration_candidates(config, peak_list)]
    assert names[0] == "Toluene_93"                                    # the ion named in the settings comes first
    assert "No_formula_150" not in names and "Wrong_mass_110" not in names
    assert len(names) == len(set(names)) == 6 and "Standard_183" in names
    tied = tied_peaks(config, peak_list)                               # the 37Cl peak follows Standard_181 in the fit
    assert [peak_list.names[k] for k in calibration_candidates(config, peak_list, tied)] == [n for n in names if n != "Standard_183"]


def test_a_file_is_processed_without_any_ion_named_in_the_settings(folder, tmp_path):
    done = process_file(folder / "strong.h5", load_config(settings(folder, BASE)), tmp_path)
    # Standard_183 is the 37Cl peak of Standard_181 and follows it in the fit: it is not offered
    assert done.n_calibration_ions == 5 and done.n_calibration_candidates == 5
    with netCDF4.Dataset(done.result) as data:
        mean = dict(zip(data["peak_name"][:], np.asarray(data["cps"][:]).mean(axis=0)))
        assert mean["Toluene_93"] == pytest.approx(40000.0 / 30.0, rel=0.01)
        assert mean["Standard_181"] == pytest.approx(40000.0 / 30.0, rel=0.01)
        assert abs(mean["No_formula_150"]) < 1.0
        assert data.peak_shape_ions.count(",") == 4                    # all ions used serve for the peak shape
        assert np.nanmax(np.abs(data["calibration_residual"][:])) < 5.0


def test_without_selection_the_named_ions_are_used_as_they_are(folder, tmp_path):
    text = BASE + 'select = false\nions = ["H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n'
    done = process_file(folder / "strong.h5", load_config(settings(folder, text)), tmp_path)
    assert done.n_calibration_ions == done.n_calibration_candidates == 4
    with netCDF4.Dataset(done.result) as data:
        assert "calibration_candidate_used" not in data.variables
        assert data.calibration_ions == "Water_21, Acetone_59, Toluene_93, Standard_181"


def test_shape_ions_that_are_not_sound_in_the_file_are_an_error(folder, tmp_path):
    # C8H11+ (m/z 107) is not in the file: named for the peak shape, it cannot serve
    text = BASE + 'ions = ["H3[18O]+", "C3H7O+", "C7H9+", "C8H11+"]\n[peak_shape]\nions = ["C8H11+"]\n'
    with pytest.raises(ValueError, match="none of the peak-shape ions"):
        process_file(folder / "strong.h5", load_config(settings(folder, text)), tmp_path)


def test_too_few_usable_ions_in_a_file_is_reported_not_guessed(folder, tmp_path, write_raw_file):
    write_raw_file(folder / "empty.h5", [(ion_mass("C3H7O+"), 40000.0)])
    with pytest.raises(ValueError, match="only 1 calibration ions are present"):
        process_file(folder / "empty.h5", load_config(settings(folder, BASE)), tmp_path)


def test_blanked_ranges_are_not_fitted_not_checked_and_not_searched(folder, tmp_path, write_raw_file):
    # what an instrument leaves of a blanked reagent ion: the peak at m/z 59 stands in for it here
    plain = load_config(settings(folder, BASE))
    blanked = load_config(settings(folder, BASE + "[instrument]\nblanked = [[58.5, 59.5]]\n", "blanked.toml"))
    assert blanked.blanked == ((58.5, 59.5),) and plain.blanked == ()
    peak_list = load_peak_list(blanked)
    assert "Acetone_59" in load_peak_list(plain).names and "Acetone_59" not in peak_list.names
    assert any("Acetone_59 not fitted" in note and "blanked" in note for note in peak_list.notes)
    done = process_file(folder / "strong.h5", blanked, tmp_path)
    with netCDF4.Dataset(done.result) as data:
        assert 59 not in np.asarray(data["unit_mass"][:]) and 45 in np.asarray(data["unit_mass"][:])
        assert not np.any(np.abs(np.asarray(data["unexplained_mass"][:]) - 59.049) < 0.5)   # 40000 ions there, and no word
    # without the setting the same signal, now unlisted, is reported
    (folder / "short.csv").write_text("\n".join(line for line in TABLE.splitlines() if "Acetone" not in line), encoding="latin1")
    open_ = load_config(settings(folder, BASE.replace("table.csv", "short.csv"), "open.toml"))
    with netCDF4.Dataset(process_file(folder / "strong.h5", open_, tmp_path / "open").result) as data:
        assert np.any(np.abs(np.asarray(data["unexplained_mass"][:]) - 59.049) < 0.01)
        assert 59 in np.asarray(data["unit_mass"][:])


def test_elements_named_in_the_settings_appear_in_the_suggestions(folder, tmp_path, write_raw_file):
    dms = ion_mass("C2H7S+")                                           # dimethyl sulfide, protonated: m/z 63.026
    write_raw_file(folder / "sulfur.h5", [(ion_mass(ion), 40000.0) for ion in STRONG] + [(dms, 5000.0)])
    for text, expected in ((BASE, False), (BASE.replace("[calibration]", "suggest_elements = { S = 1 }\n[calibration]"), True)):
        config = load_config(settings(folder, text, "sulfur.toml"))
        assert config.suggest_elements == ({"S": 1} if expected else {})
        with netCDF4.Dataset(process_file(folder / "sulfur.h5", config, tmp_path / str(expected)).result) as data:
            at = int(np.argmin(np.abs(np.asarray(data["unexplained_mass"][:]) - dms)))
            assert abs(data["unexplained_mass"][at] - dms) < 0.003
            assert ("C2H7S+" in data["unexplained_suggestions"][at]) == expected


# ── Locating peaks and fitting the mass axis ─────────────────────────────────

def test_peak_position_outside_the_recorded_range_or_without_room_is_nan():
    spectrum = synthetic_spectrum(4000, 400.0, 0.0, [(25.0, 1e4)], 800.0)
    inside = peak_position(spectrum, 2000.0, 8.0)
    assert inside[0] == pytest.approx(2000.0, abs=0.05) and inside[1] > 0
    for guess in (-5.0, 3999.5, 4000.0, 1e9, np.nan, np.inf):
        assert np.all(np.isnan(peak_position(spectrum, guess, 8.0)))
    assert np.all(np.isnan(peak_position(spectrum, 2000.0, np.nan)))
    assert np.all(np.isnan(peak_position(spectrum, 1.0, 1.0)))        # at the edge: no room to search
    assert np.all(np.isnan(peak_position(np.zeros(4000), 2000.0, 8.0)))  # nothing there


def test_calibration_fit_refuses_what_it_cannot_do():
    masses = np.array([21.022, 59.049, 93.070])
    bins = CAL.bin(masses)
    with pytest.raises(ValueError, match="unknown model"):
        fit_calibration(bins, masses, "cubic")
    with pytest.raises(ValueError, match="needs at least 3"):
        fit_calibration(bins[:2], masses[:2], "power")
    assert np.all(np.isnan(leave_one_out_ppm(bins[:2], masses[:2], "sqrt")))   # nothing is left to fit without one
    assert np.allclose(leave_one_out_ppm(bins, masses, "sqrt"), 0.0, atol=1e-6)
    few = _robust_calibration(bins, masses, "sqrt")                    # too few ions to tell a misplaced one
    assert (few.p1, few.p2) == pytest.approx((CAL.p1, CAL.p2), rel=1e-9)


def test_the_robust_fit_is_not_pulled_by_a_misplaced_peak():
    masses = np.array([21.022, 33.034, 45.033, 59.049, 79.054, 93.070, 121.065, 180.937])
    for model, true in (("sqrt", CAL), ("power", Calibration(16854.0, 2935.0, 0.4999))):
        bins = true.bin(masses)
        bins[3] = true.bin(masses[3] * (1 + 60e-6))                    # 60 ppm off
        plain, robust = fit_calibration(bins, masses, model), _robust_calibration(bins, masses, model)
        others = np.arange(len(masses)) != 3
        assert np.max(np.abs(robust.mass(bins[others]) / masses[others] - 1)) < 0.5e-6
        assert np.max(np.abs(plain.mass(bins[others]) / masses[others] - 1)) > 5e-6


def test_calibrate_spectrum_keeps_enough_ions_for_the_model_when_rejecting():
    masses = np.array([21.022, 45.033, 59.049, 93.070, 180.937])
    peaks = [(m * (1 + 100e-6 * (k == 2)), 1e5) for k, m in enumerate(masses)]  # the one in the middle is 100 ppm off
    spectrum = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0)
    strict = calibrate_spectrum(spectrum, masses, CAL, "sqrt", reject_ppm=5.0)
    assert np.isnan(strict.residual_ppm[2]) and np.nanmax(np.abs(strict.residual_ppm)) < 1.0
    assert np.isfinite(strict.bins[2])                                 # located, only not used
    # three ions: one more than the model has parameters; none may be left out, however bad
    three = calibrate_spectrum(spectrum, masses[1:4], CAL, "sqrt", reject_ppm=5.0)
    assert np.all(np.isfinite(three.residual_ppm)) and np.nanmax(np.abs(three.residual_ppm)) > 5.0
    with pytest.raises(ValueError, match="needs at least 2"):
        calibrate_spectrum(np.zeros(N), masses, CAL, "sqrt")           # no peak at all


def test_calibrate_file_follows_the_blocks_of_a_raw_file(folder):
    masses = [ion_mass(ion) for ion in STRONG]
    with TofDaqFile(folder / "strong.h5") as raw:
        times, results = calibrate_file(raw, masses, block=4, model="sqrt")
        assert len(times) == len(results) == 3                         # 10 spectra: 4 + 4 + 2
        assert times[0] == raw.time[0] + (raw.time[3] - raw.time[0]) / 2 and times[2] == raw.time[8] + (raw.time[9] - raw.time[8]) / 2
        assert all(np.max(np.abs(r.residual_ppm)) < 5.0 for r in results)
        assert all(r.calibration.p1 == pytest.approx(CAL.p1, rel=2e-5) for r in results)


# ── Choosing the calibration ions ────────────────────────────────────────────

GOOD = [21.022086, 39.032651, 59.049141, 93.069877, 180.937310, 182.934360]


class Raw:
    """Spectra made on demand from peaks that may differ from spectrum to spectrum."""
    n_samples, units_per_ion = N, 1.0

    def __init__(self, peaks, n_spectra=40):
        self.n_spectra, self._peaks, self._made = n_spectra, peaks, {}

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        out = []
        for i in range(start, stop):
            peaks = tuple(self._peaks(i) if callable(self._peaks) else self._peaks)
            if peaks not in self._made:
                self._made[peaks] = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0, baseline=0.02)
            out.append(np.random.default_rng(i).poisson(self._made[peaks]).astype(float))
        return np.array(out)


def test_ions_outside_the_recorded_mass_range_are_left_out_without_a_crash_or_warning():
    beyond = [198.5, 371.101, 1200.0]                                  # the last bin is at m/z 198.0
    assert CAL.mass(N - 1) < beyond[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chosen = select_calibrants(Raw([(m, 2e4) for m in GOOD]), GOOD + beyond, model="sqrt", n_blocks=3)
    assert chosen.used.tolist() == [True] * 6 + [False] * 3
    assert all(remark == "no peak found in 100 % of the blocks" for remark in chosen.remark[6:])
    assert np.all(chosen.found[6:] == 0.0) and np.all(np.isnan(chosen.offset_ppm[6:])) and not chosen.sound[6:].any()


def test_a_file_shorter_than_one_block_is_judged_on_what_it_has():
    chosen = select_calibrants(Raw([(m, 2e4) for m in GOOD], n_spectra=3), GOOD, block=10, model="sqrt")
    assert chosen.used.all() and np.all(chosen.found == 1.0)
    assert chosen.ions == pytest.approx(3 * 2e4, rel=0.05)             # ions in the block: three spectra


def test_ions_that_do_not_agree_on_one_mass_axis_are_an_error():
    peaks = [(21.022086 * (1 + 150e-6), 2e4), (59.049141, 2e4), (93.069877 * (1 - 150e-6), 2e4)]
    with pytest.raises(ValueError, match="agree on one mass axis"):
        select_calibrants(Raw(peaks), [21.022086, 59.049141, 93.069877], model="sqrt", n_blocks=3)


def test_an_ion_whose_position_jumps_from_block_to_block_is_left_out():
    jumping = 107.049141

    def peaks(i):  # 20 ppm above its mass in every other block of 10 spectra, 20 ppm below in the others
        return [(m, 2e4) for m in GOOD] + [(jumping * (1 + (20e-6 if (i // 10) % 2 else -20e-6)), 2e4)]

    chosen = select_calibrants(Raw(peaks), GOOD + [jumping], model="sqrt", n_blocks=4)
    assert chosen.used.tolist() == [True] * 6 + [False]
    assert chosen.remark[6].startswith("position unsteady") and chosen.sound[6]
    assert chosen.offset_scatter_ppm[6] == pytest.approx(1.4826 * 20.0, rel=0.15)


def test_the_number_of_ions_and_the_resolution_of_a_candidate_are_measured():
    chosen = select_calibrants(Raw([(m, 2e4) for m in GOOD]), GOOD, model="sqrt", n_blocks=3)
    assert chosen.ions == pytest.approx(10 * 2e4 * 0.981, rel=0.02)    # within +-1 FWHM: 98.1 % of a Gaussian
    assert chosen.resolution == pytest.approx(2200.0, rel=0.03)
    assert np.all(np.abs(chosen.offset_ppm) < 1.5) and np.all(chosen.offset_scatter_ppm < 2.0)


# ── Baseline ─────────────────────────────────────────────────────────────────

def test_baseline_refuses_windows_it_cannot_fill():
    with pytest.raises(ValueError, match="must lie within 0 to 1"):
        measure_baseline(np.ones(N), CAL, window=(0.8, 0.4))
    with pytest.raises(ValueError, match="covers no complete baseline window"):
        measure_baseline(np.ones(3000), CAL)                           # ends below m/z 1
    with pytest.raises(ValueError, match="narrower than one bin"):
        measure_baseline(np.ones(N), CAL, parts=400)


# ── Raw files ────────────────────────────────────────────────────────────────

def test_raw_files_the_reader_does_not_support_are_refused_by_name(folder, write_raw_file):
    with pytest.raises(NotImplementedError, match="segments.h5: 2 segments"):
        TofDaqFile(write_raw_file(folder / "segments.h5", [(59.049, 1e3)], n_bins=20_000, segments=2))
    with TofDaqFile(write_raw_file(folder / "mode.h5", [(59.049, 1e3)], n_bins=20_000, calibration_mode=2)) as raw:
        with pytest.raises(NotImplementedError, match="mode.h5: recorder calibration mode 2"):
            raw.instrument_calibration()


def test_spectra_are_read_across_writes_and_a_wrong_range_is_refused(folder):
    with TofDaqFile(folder / "strong.h5") as raw:
        assert raw.n_spectra == 10 and raw.units_per_ion == pytest.approx(1.0, rel=1e-6)
        everything = raw.spectra()
        assert everything.shape == (10, N)
        assert np.array_equal(raw.spectra(3, 8), everything[3:8])      # from the middle of one write into the next
        assert np.array_equal(raw.spectra(8, 99), everything[8:])      # the end is clipped to the file
        assert raw.mean_spectrum(2, 9, chunk=3) == pytest.approx(everything[2:9].mean(axis=0, dtype=float), rel=1e-9, abs=1e-12)
        for start, stop in ((-1, 3), (5, 5), (7, 3), (10, 12)):
            with pytest.raises(IndexError):
                raw.spectra(start, stop)
        assert list(raw.traces()) == ["PTR-Misc"]                      # the group without data is passed over
        assert raw.counts_to_cps == pytest.approx(1.0 / (857252 * 35000e-9), rel=1e-6)


def test_flank_of_a_neighbouring_peak_is_not_a_peak():
    """Found on real data: a candidate ion without a peak of its own took the flank of a strong
    neighbour, whose top lay outside the range searched, for its peak."""
    bins = np.arange(1000.0)
    spectrum = 5.0 + 1e4 * np.exp(-0.5 * ((bins - 500.0) / 6.0) ** 2)
    position, _ = peak_position(spectrum, 497.0, 10.0)
    assert abs(position - 500.0) < 0.05
    assert np.isnan(peak_position(spectrum, 470.0, 20.0)[0])  # only the flank lies within 450..490
    assert np.isnan(peak_position(spectrum, 530.0, 20.0)[0])


# ── A first mass axis where the recorder's calibration is far off ──────────────


class OffRaw(Raw):
    """The recorder's calibration is wrong by several hundred ppm."""

    def instrument_calibration(self):
        return CAL.p1 * 1.0003, CAL.p2 + 6.0


def test_coarse_calibration_finds_the_mass_axis_and_leaves_out_an_ion_that_is_not_the_highest_peak():
    # Found on real data (resolution 9000, recorder's calibration 200 to 1300 ppm off): the usual search
    # range of 300 ppm then holds other peaks. 59.0491 is weak here and has a strong neighbour 800 ppm away.
    peaks = [(m, 2e4) for m in GOOD if m != 59.049141] + [(59.049141, 200.0), (59.049141 * (1 + 800e-6), 5e4)]
    raw = OffRaw(peaks)
    recorder = Calibration(*raw.instrument_calibration())
    assert max(abs(recorder.mass(CAL.bin(m)) / m - 1) * 1e6 for m in GOOD) > 300   # further off than the usual search
    axis, used, offset = coarse_calibration(raw, GOOD, 2000.0, n_blocks=3)
    assert used.tolist() == [True, True, False, True, True, True]
    assert max(abs(axis.mass(CAL.bin(m)) / m - 1) * 1e6 for m in GOOD) < 20        # a rough axis: near enough for the search
    assert offset[0] == pytest.approx((recorder.mass(CAL.bin(GOOD[0])) / GOOD[0] - 1) * 1e6, abs=5)
    with pytest.raises(ValueError, match="calibration ions are present"):
        select_calibrants(raw, GOOD, model="sqrt", n_blocks=3)                     # without it the file fails


def test_coarse_calibration_needs_three_ions_that_agree():
    peaks = [(21.022086 * (1 + 600e-6), 2e4), (59.049141, 2e4), (93.069877 * (1 - 600e-6), 2e4)]
    with pytest.raises(ValueError, match="coarse calibration: only 2 of 3"):
        coarse_calibration(Raw(peaks), [21.022086, 59.049141, 93.069877], 2000.0, n_blocks=3)
    with pytest.raises(ValueError, match="coarse calibration: only 0 of 2"):
        coarse_calibration(Raw([(59.049141, 2e4)]), [300.0, 400.0], 2000.0, n_blocks=3)    # beyond the recorded range


def test_settings_coarse_search_gives_the_reader_its_first_mass_axis(folder):
    from fairtof.process import open_raw
    ions = 'ions = ["H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\n'
    plain = load_config(settings(folder, BASE + ions, "plain.toml"))
    assert plain.coarse_search_ppm == 0.0
    with open_raw(folder / "strong.h5", plain) as raw:
        recorder = raw.instrument_calibration()                        # nothing asked for: the recorder's own
    coarse = load_config(settings(folder, BASE + ions + "coarse_search_ppm = 1500\n", "coarse.toml"))
    with open_raw(folder / "strong.h5", coarse) as raw:
        p1, p2 = raw.instrument_calibration()
        assert (p1, p2) == raw.first_guess and (p1, p2) != recorder
        masses = np.array([ion_mass(ion) for ion in STRONG])
        assert np.max(np.abs((Calibration(p1, p2).bin(masses) - Calibration(*recorder).bin(masses)))) < 1.0   # the same axis, found anew
    done = process_file(folder / "strong.h5", coarse, folder / "coarse")
    assert done.n_calibration_ions >= 4
    absent = load_config(settings(folder, BASE + 'ions = ["C10H17+", "C9H13O+", "C8H11O2+"]\ncoarse_search_ppm = 1500\n', "absent.toml"))
    with pytest.raises(ValueError, match="coarse calibration"):
        open_raw(folder / "strong.h5", absent)
