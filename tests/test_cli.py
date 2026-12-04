import h5py
import netCDF4
import numpy as np
import pytest

from fairtof.cli import main
from fairtof.config import load_config
from fairtof.masscal import Calibration
from fairtof.peaklist import ion_mass
from fairtof.synthetic import synthetic_spectrum

N = 240_000  # bins, reaching m/z 198
CAL = Calibration(16854.0, 2935.0)
CALIBRANTS = ["H3[18O]+", "H5[18O]O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """legend;;;;;;;;;;;
Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Absent_120;C8H8O+;120.057;0;0;1;M;N;1;1;none
0;Butanone_73;C4H9O+;73.064791;0;0;1;M;N;1;1;none
"""
SETTINGS = """
[instrument]
name = "test instrument"
reagent_ion = "H3O+"
[peak_table]
path = "table.csv"
[calibration]
ions = ["H3[18O]+", "H5[18O]O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
model = "sqrt"
block = 5
[peak_shape]
ions = ["H3[18O]+", "C3H7O+", "C6H4Cl3+"]
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A folder with a peak table, a settings file and a raw file of 10 spectra of 30 s."""
    folder = tmp_path_factory.mktemp("run")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    peaks = [(ion_mass(ion), 60000.0) for ion in CALIBRANTS]
    peaks += [(ion_mass("C2H5O+"), 3000.0), (ion_mass("C7H9+"), 900.0), (ion_mass("C4H9O+"), 1500.0)]
    expected = synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0, baseline=0.05)
    rng = np.random.default_rng(0)
    data = rng.poisson(expected, size=(2, 5, 1, N)).astype("f4")
    with h5py.File(folder / "2023.01.01-00h00m00s.h5", "w") as h5:
        h5.attrs["NbrWaveforms"] = np.array([857252], dtype="i4")
        full = h5.create_group("FullSpectra")
        full.create_dataset("TofData", data=data, compression="gzip", compression_opts=1)
        full.attrs["Single Ion Signal"] = np.array([0.1], dtype="f4")
        full.attrs["SampleInterval"] = np.array([1e-10], dtype="f4")
        full.attrs["MassCalibMode"] = np.array([0], dtype="i4")
        full.attrs["MassCalibration p1"] = np.array([CAL.p1])
        full.attrs["MassCalibration p2"] = np.array([CAL.p2])
        timing = h5.create_group("TimingData")
        timing.create_dataset("BufTimes", data=np.arange(10, dtype="f8").reshape(2, 5) * 30.0)
        timing.attrs["TofPeriod"] = np.array([35000])
        timing.attrs["AcquisitionTimeZero"] = np.array([133334198233010000], dtype="u8")
        valves = h5.create_group("AddTraces/PTR-Misc")
        valves.create_dataset("TwInfo", data=np.array([b"DO3_Set[]  "], dtype="S256"))
        valves.create_dataset("TwData", data=np.ones((2, 5, 1)))
    return folder


def test_process_writes_result_and_review(folder, capsys):
    assert main(["process", str(folder / "settings.toml"), str(folder / "*.h5")]) == 0
    out = capsys.readouterr().out
    assert "10 spectra of 30 s, 8 peaks" in out and "6 of 8 calibration ions used" in out
    with netCDF4.Dataset(folder / "2023.01.01-00h00m00s.fairtof.nc") as data:
        names = list(data["peak_name"][:])
        cps = np.asarray(data["cps"][:])
        assert cps.shape == (10, 8) and data["cps"].units == "s-1"
        mean = dict(zip(names, cps.mean(axis=0)))
        assert mean["Acetaldehyde_45"] == pytest.approx(3000.0 / 30.0, rel=0.03)
        assert mean["Toluene_93"] == pytest.approx(900.0 / 30.0, rel=0.05)
        assert abs(mean["Absent_120"]) < 0.5
        assert list(data["peak_remarks"][:])[names.index("Absent_120")] == "not detected"
        assert np.asarray(data["cps_uncertainty"][:]).shape == (10, 8)
        assert data["time"].units.startswith("seconds since 1970") and np.allclose(np.diff(data["time"][:]), 30.0)
        assert data["shape"].shape[0] == 3
        # The five ions of the settings, then the peak-list rows with a formula: all are tested.
        candidates = dict(zip(data["calibration_candidate_name"][:], zip(data["calibration_candidate_used"][:],
                                                                          data["calibration_candidate_remark"][:])))
        assert list(candidates)[:5] == ["H3[18O]+", "H5[18O]O+", "C3H7O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
        assert all(candidates[name] == (1, "") for name in list(candidates)[:5] + ["Acetaldehyde_45"])
        assert candidates["Absent_120"][0] == 0 and candidates["Toluene_93"][1].startswith("too weak")
        assert data.calibration_ions.count(",") == 5 and data["calibration_residual"].shape == (2, 6)
        assert data.peak_shape_ions == "H3[18O]+, C3H7O+, C6H4Cl3+"
        assert data.software.startswith("fairtof ") and len(data.raw_file_sha256) == 64
        assert "[calibration]" in data.settings and data.peak_table == "table.csv"
        assert np.all(data["instrument"]["PTR_Misc_DO3_Set"][:] == 1.0)
    unexplained = (folder / "2023.01.01-00h00m00s.fairtof.unexplained.csv").read_text(encoding="utf-8")
    assert "Butanone_73" in unexplained and "C4H9O+" in unexplained  # the peak switched off in the table
    assert len(unexplained.strip().splitlines()) == 2  # the header and that one place
    assert "not detected" in (folder / "2023.01.01-00h00m00s.fairtof.peak_checks.csv").read_text(encoding="utf-8")


def test_the_result_file_holds_what_is_needed_to_look_at_the_fit_again(folder):
    """Mass axis, baseline, file averages, quality numbers and left-over signal: nothing needs the raw file again."""
    with netCDF4.Dataset(folder / "2023.01.01-00h00m00s.fairtof.nc") as data:
        # the mass axis of each block gives the calibration ions their mass, where they were located
        p1, p2, p3 = (np.asarray(data[f"calibration_p{k}"][:]) for k in (1, 2, 3))
        assert data.calibration_model == "sqrt" and np.all(p3 == 0.5) and p1 == pytest.approx(CAL.p1, rel=1e-5)
        located, masses = np.asarray(data["calibration_ion_bin"][:]), np.asarray(data["calibration_ion_mass"][:])
        again = ((located - p2[:, None]) / p1[:, None]) ** (1 / p3[:, None])
        assert (again / masses - 1) * 1e6 == pytest.approx(np.asarray(data["calibration_residual"][:]), abs=1e-6)
        assert np.abs(np.asarray(data["calibration_leave_one_out"][:])).max() < 10.0
        # the baseline put in: 0.05 ions per bin and spectrum
        assert np.median(np.asarray(data["baseline"][:])) == pytest.approx(0.05, rel=0.1) and data["baseline"].shape[0] == 2
        assert data["baseline_mass"].shape[0] == data["baseline"].shape[1] > 100
        # file averages on one bin axis: the acetaldehyde peak holds its 3000 ions, and the fit matches the signal
        axis = ((np.arange(N) - data.average_p2) / data.average_p1) ** (1 / data.average_p3)
        near = np.abs(axis - ion_mass("C2H5O+")) < 0.1
        signal, baseline, fitted = (np.asarray(data[f"average_{name}"][:]) for name in ("spectrum", "baseline", "fit"))
        assert (signal - baseline)[near].sum() == pytest.approx(3000.0, rel=0.03)
        assert fitted[near].sum() == pytest.approx(3000.0, rel=0.03)
        assert (signal - baseline)[near].sum() * data.counts_to_cps == pytest.approx(3000.0 / 30.0, rel=0.03)
        # quality numbers per peak, the checks, the unit masses and the signal left over
        names = list(data["peak_name"][:])
        assert data["peak_share_not_reproduced"][names.index("Acetaldehyde_45")] < 0.05
        assert np.asarray(data["peak_resolution_assumed"][:]) == pytest.approx(2200.0, rel=0.05)
        assert len(data["check_question"][:]) == len(data["check_passed"][:]) >= 10
        assert "Mass calibration" in list(data["check_step"][:]) and "ppm" in data["check_result"][0]
        at = list(np.asarray(data["unit_mass"][:])).index(73)
        assert data["unit_mass_listed"][at] == 0 and data["unit_mass_signal"][at] == pytest.approx(1500.0 / 30.0, rel=0.1)
        assert np.asarray(data["unexplained_mass"][:]) == pytest.approx([ion_mass("C4H9O+")], abs=0.003)
        assert data["unexplained_cps"][0] == pytest.approx(1500.0 / 30.0, rel=0.1)
        assert "Butanone_73" in data["unexplained_suggestions"][0] and "C4H9O+" in data["unexplained_suggestions"][0]
        for name, variable in data.variables.items():                  # every variable says what it is, and in which unit
            assert variable.long_name and (variable.dtype is str or hasattr(variable, "units")), name


def test_report_and_evaluation_files(folder, tmp_path):
    pytest.importorskip("matplotlib")
    assert main(["process", str(folder / "settings.toml"), str(folder / "*.h5"), "-o", str(tmp_path), "--report"]) == 0
    report = (tmp_path / "2023.01.01-00h00m00s.fairtof.report.html").read_text(encoding="utf-8")
    assert report.count("data:image/png;base64,") >= 9 and "Mass calibration" in report and "Baseline" in report
    rows = (tmp_path / "2023.01.01-00h00m00s.fairtof.evaluation.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 9 and rows[0].startswith("name,mass,mean_cps")


def test_skip_existing_output_folder_and_failures(folder, tmp_path, capsys):
    assert main(["process", str(folder / "settings.toml"), str(folder / "*.h5"), "--skip-existing"]) == 0
    assert "skipped" in capsys.readouterr().out
    broken = tmp_path / "broken.h5"
    broken.write_bytes(b"not a raw file")
    assert main(["process", str(folder / "settings.toml"), str(broken), "-o", str(tmp_path / "out")]) == 1
    assert "FAILED" in capsys.readouterr().err
    assert main(["process", str(folder / "settings.toml"), str(tmp_path / "none*.h5")]) == 2


def test_peaks_command_and_settings_errors(folder, tmp_path, capsys):
    assert main(["peaks", str(folder / "settings.toml"), "--list"]) == 0
    out = capsys.readouterr().out
    assert "8 peaks" in out and "1 table rows switched off" in out and "Toluene_93" in out
    config = load_config(folder / "settings.toml")
    assert config.block == 5 and config.shape_ions == ("H3[18O]+", "C3H7O+", "C6H4Cl3+") and config.review and not config.report and config.select_calibrants and config.use_peak_list
    for wrong, message in [
        (SETTINGS.replace("block = 5", "blok = 5"), "unknown setting"),
        (SETTINGS.replace('"H3[18O]+", "C3H7O+", "C6H4Cl3+"]', '"C7H9+"]'), "must be one or more of the"),
        (SETTINGS.replace('path = "table.csv"', 'path = "missing.csv"'), "peak table not found"),
        (SETTINGS.replace('"C6H4Cl3+", "C6H4Cl2[37Cl]+"]', '"C6H4Cl3"]'), "must end in"),
        (SETTINGS + "[extra]\nx = 1\n", "unknown section"),
    ]:
        path = folder / "wrong.toml"
        path.write_text(wrong, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_config(path)
        assert main(["peaks", str(path)]) == 2
    capsys.readouterr()

