"""Reading a result file back (`fairtof.results.Result`): what was written is what is read, and what is
rebuilt from it (the part each peak has in the signal) agrees with what was put into the spectra."""
import netCDF4
import numpy as np
import pytest
import h5py
from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE

from fairtof.config import load_config

from fairtof.peaklist import ion_mass, isotope_peaks
from fairtof.process import process_file
from fairtof.results import Result

SPECTRUM_SECONDS = 857252 * 35000e-9


@pytest.fixture(scope="module")
def result(result_file):
    return Result.open(result_file)


def test_what_was_written_is_what_is_read(result, result_file):
    with netCDF4.Dataset(result_file) as data:
        assert result.names == list(data["peak_name"][:]) and result.formulas == list(data["peak_formula"][:])
        assert np.array_equal(result.cps, np.asarray(data["cps"][:])) and result.cps.shape == (15, len(result.names))
        assert np.array_equal(result.masses, np.asarray(data["peak_mass"][:]))
        assert result.attributes["raw_file"] == "2024.01.01-00h00m00s.h5" and "[calibration]" in result.attributes["settings"]
        assert result.calibration.shape == (3, 3) and np.array_equal(result.calibration[:, 0], np.asarray(data["calibration_p1"][:]))
        assert len(result.checks) == len(data["check_question"][:]) >= 10
    assert result.time[0] == np.datetime64("2023-07-09T23:43:43.301") and np.all(np.diff(result.time) == np.timedelta64(30, "s"))
    assert len(result.block_time) == 3 and result.block_time[1] == result.time[5]
    assert {check["passed"] for check in result.checks} <= {True, False, None}
    assert all(check["step"] and check["question"] for check in result.checks)
    assert result.mean_cps[result.index("Acetone_59")] == pytest.approx(RESULT_IONS["C3H7O+"] / SPECTRUM_SECONDS, rel=0.02)
    assert list(result.instrument) == ["PTR-Misc: DO3_Set[]"] and len(result.instrument["PTR-Misc: DO3_Set[]"]) == 15


def test_calibration_candidates_baseline_unit_masses_and_leftover_signal(result):
    by_name = {c["name"]: c for c in result.candidates}
    assert by_name["H3[18O]+"]["used"] and by_name["H3[18O]+"]["remark"] == ""
    assert not by_name["Absent_121"]["used"] and "no peak found" in by_name["Absent_121"]["remark"]
    assert not by_name["Cresol_109"]["used"] and "too wide" in by_name["Cresol_109"]["remark"]      # C8H13+ sits next to it
    assert [c["name"] for c in result.candidates if c["used"]] == result.calibration_ions
    assert result.calibration_residual.shape == result.calibration_leave_one_out.shape == (3, len(result.calibration_ions))
    assert result.calibration_ion_masses == pytest.approx([by_name[n]["mass"] for n in result.calibration_ions])
    assert np.nanmedian(result.baseline) == pytest.approx(0.05, rel=0.1) and result.baseline.shape == (3, len(result.baseline_mass))
    unit = result.unit_mass
    assert not unit["listed"][list(unit["mass"]).index(73)] and unit["listed"][list(unit["mass"]).index(59)]
    assert len(result.unexplained) == 1 and result.unexplained[0]["mass"] == pytest.approx(ion_mass("C4H9O+"), abs=0.003)
    assert "Butanone_73" in result.unexplained[0]["suggestions"]
    # 22000 ions in all: the uncertainty of the leftover is that of counting them, about 0.7 %
    assert result.unexplained[0]["uncertainty"] / result.unexplained[0]["cps"] == pytest.approx(1 / np.sqrt(15 * 1500), rel=0.15)
    axis = result.mass_axis(0)                                         # the mass axis of the first block: bin = p1 sqrt(m) + p2
    assert axis.p3 == 0.5 and axis.mass(axis.bin(59.049)) == pytest.approx(59.049)


def test_one_ion_is_described_in_full(result):
    lines = dict(result.describe("Toluene_13C_94"))
    assert lines["Formula"] == "[13C]C6H9+" and lines["Fitted"] == "tied to Toluene_93 at the natural isotope ratio"
    assert lines["m/z used in the fit"] == "94.07323"
    free = dict(result.describe("Acetone_59"))
    assert free["Fitted"] == "freely" and free["As calibration ion"] == "used"
    assert free["Remarks"].startswith("not to be trusted: its isotope peak holds -")   # the raw file holds no isotope peak of it
    assert free["Mean"].endswith("ions per second") and float(free["Mean"].split()[0]) == pytest.approx(20000 / SPECTRUM_SECONDS, rel=0.02)
    assert float(free["Resolution used in the fit"]) == pytest.approx(2200, rel=0.05)
    assert free["Measured position"] == "not measured"                 # a calibration ion is no independent test of the mass axis
    assert dict(result.describe("Absent_121"))["Remarks"] == "not detected"
    assert "too wide" in dict(result.describe("Cresol_109"))["As calibration ion"]
    assert [what for what, _ in result.describe("NO+")][:3] == ["Name", "Formula", "m/z used in the fit"]
    with pytest.raises(KeyError, match="no peak called 'Nothing'"):
        result.describe("Nothing")


def test_peaks_of_a_unit_mass_and_the_width_used(result):
    assert result.peaks_at(109) == ["Cresol_109", "C8H13_109"] and result.peaks_at(94) == ["Toluene_13C_94"]
    assert result.peaks_at(181) == ["C6H4Cl3+"] and result.peaks_at(50) == []       # 180.937 belongs to 181
    assert result.fwhm(100.0) == pytest.approx(100.0 / 2200.0, rel=0.05)


def test_the_window_of_a_unit_mass_holds_the_signal_and_the_part_of_each_peak(result):
    window = result.window(108.7, 109.6)
    assert list(window.parts) == ["Cresol_109", "C8H13_109"]
    assert np.all(np.diff(window.mass) > 0) and window.mass[0] <= 108.7 <= window.mass[1] and window.mass[-2] <= 109.6 <= window.mass[-1]
    # each part holds the ions per second of its peak, and the parts add up to the fit and to the signal
    for name, formula in (("Cresol_109", "C7H9O+"), ("C8H13_109", "C8H13+")):
        assert window.parts[name].sum() == pytest.approx(result.mean_cps[result.index(name)], rel=1e-3)
        assert window.parts[name].sum() == pytest.approx(RESULT_IONS[formula] / SPECTRUM_SECONDS, rel=0.05)
        assert window.mass[np.argmax(window.parts[name])] == pytest.approx(ion_mass(formula), abs=0.002)
    together = sum(window.parts.values())
    assert together.sum() == pytest.approx(window.fit.sum(), rel=2e-3)
    assert np.abs(together - window.fit).max() < 0.02 * window.fit.max()
    assert window.signal.sum() == pytest.approx(window.fit.sum(), rel=0.02)
    assert window.baseline.mean() == pytest.approx(0.05 / SPECTRUM_SECONDS, rel=0.1)


def test_isotope_peaks_belong_to_the_part_of_their_ion_unless_listed_themselves(result):
    # m/z 34: nothing is listed; the signal there is the 13C peak of methanol, part of Methanol_33
    window = result.window(33.9, 34.2)
    assert list(window.parts) == ["Methanol_33"]
    ratio = sum(r for m, r in isotope_peaks("CH5O+", 1e-4) if 33.9 < m < 34.2)       # 13C, 2H and 17O: 1.18 %
    assert ratio == pytest.approx(0.0108157 + 5 * 0.000115 + 0.00038, rel=0.01)
    assert window.parts["Methanol_33"].sum() == pytest.approx(result.mean_cps[result.index("Methanol_33")] * ratio, rel=1e-3)
    # m/z 94: the 13C peak of toluene is listed (and tied): it has its own part, and toluene's part holds none of it
    window = result.window(93.9, 94.3)
    assert "Toluene_13C_94" in window.parts
    assert window.parts["Toluene_13C_94"].sum() == pytest.approx(result.mean_cps[result.index("Toluene_93")] * 7 * 0.0108157, rel=1e-3)
    assert window.parts.get("Toluene_93", np.zeros(1)).sum() < 0.02 * window.parts["Toluene_13C_94"].sum()
    assert result.window(93.9, 94.3, parts=False).parts == {}


def test_what_cannot_be_read_is_refused_with_a_reason(result, tmp_path):
    with pytest.raises(ValueError, match="outside the recorded range"):
        result.window(900.0, 901.0)
    other = tmp_path / "other.nc"
    with netCDF4.Dataset(other, "w") as data:
        data.software = "something else"
    with pytest.raises(ValueError, match="other.nc is not a fairtof result file"):
        Result.open(other)


def test_a_file_without_the_later_additions_is_still_read(result_file, tmp_path):
    """Result files written before the mass axis, averages and quality numbers were stored."""
    old = tmp_path / "old.nc"
    later = ("calibration_p", "calibration_ion_mass", "calibration_ion_bin", "calibration_leave", "baseline", "average_", "check_",
             "unit_mass", "unexplained_", "peak_mass_error", "peak_resolution", "peak_share", "peak_baseline", "peak_scatter",
             "peak_position", "calibration_candidate", "peak_remarks", "peak_tied_to")
    with netCDF4.Dataset(result_file) as source, netCDF4.Dataset(old, "w") as target:
        target.setncatts({name: source.getncattr(name) for name in source.ncattrs() if not name.startswith(("average_", "counts_to"))})
        for name, dimension in source.dimensions.items():
            target.createDimension(name, len(dimension))
        for name, variable in source.variables.items():
            if not name.startswith(later):
                copy = target.createVariable(name, variable.dtype, variable.dimensions)
                copy[:] = variable[:]
    result = Result.open(old)
    assert result.cps.shape[0] == 15 and result.checks == [] and result.candidates == [] and result.unexplained == []
    assert result.calibration is None and not result.has_averages and result.unit_mass == {}
    assert np.all(np.isnan(result.peak["share_not_reproduced"])) and result.tied_to == [""] * len(result.names)
    assert dict(result.describe("Acetone_59"))["Signal not reproduced by the fit"] == "not measured"
    with pytest.raises(ValueError, match="holds no file averages"):
        result.window(58.5, 59.5)
    with pytest.raises(ValueError, match="does not hold the mass axis"):
        result.mass_axis(0)


def test_the_averages_are_in_ions_per_second_whatever_the_recorder_stores_for_one_ion(tmp_path, write_raw_file, result):
    """The same spectra recorded with four units per ion give the same averages (the test files have one unit per ion)."""
    (tmp_path / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    (tmp_path / "settings.toml").write_text(RESULT_SETTINGS, encoding="utf-8")
    raw = write_raw_file(tmp_path / "2024.01.01-00h00m00s.h5", [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()], writes=3, seed=5)
    with h5py.File(raw, "r+") as h5:
        h5["FullSpectra/TofData"][...] = h5["FullSpectra/TofData"][...] * 4.0
        h5["FullSpectra"].attrs["Single Ion Signal"] = np.array([0.4], dtype="f4")
    other = Result.open(process_file(raw, load_config(tmp_path / "settings.toml"), tmp_path / "out").result)
    assert other.mean_cps == pytest.approx(result.mean_cps, rel=1e-5, abs=1e-6, nan_ok=True)
    here, there = other.window(108.7, 109.6), result.window(108.7, 109.6)
    for name in ("Cresol_109", "C8H13_109"):
        assert here.parts[name].sum() == pytest.approx(other.mean_cps[other.index(name)], rel=1e-3)
    assert here.fit.sum() == pytest.approx(sum(here.parts.values()).sum(), rel=2e-3)      # was 16 times too small
    assert here.fit == pytest.approx(there.fit, rel=1e-4, abs=1e-6) and here.signal == pytest.approx(there.signal, rel=1e-4, abs=1e-6)
    assert here.baseline.mean() == pytest.approx(0.05 / SPECTRUM_SECONDS, rel=0.1)
