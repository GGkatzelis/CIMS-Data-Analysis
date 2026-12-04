"""What several test files share: a small raw file in the recorder's format, written from known peaks."""
import h5py
import numpy as np
import pytest

from fairtof.masscal import Calibration
from fairtof.synthetic import synthetic_spectrum

TEST_CALIBRATION = Calibration(16854.0, 2935.0)


@pytest.fixture(scope="session")
def write_raw_file():
    """Return a function that writes a raw file of synthetic spectra of 30 s and returns its path.

    ``peaks`` is a list of (m/z, ions per spectrum). The spectra are stored as the recorder does
    it: ``bufs`` spectra per write, 0.1 mV ns per ion at 0.1 ns per bin, so one ion is one unit.
    """

    def write(path, peaks, n_bins=240_000, writes=2, bufs=5, seed=0, baseline=0.05, resolution=2200.0,
              segments=1, calibration_mode=0, traces=True, start_day=0):
        cal = TEST_CALIBRATION
        expected = synthetic_spectrum(n_bins, cal.p1, cal.p2, peaks, resolution, baseline=baseline)
        data = np.random.default_rng(seed).poisson(expected, size=(writes, bufs, segments, n_bins)).astype("f4")
        with h5py.File(path, "w") as h5:
            h5.attrs["NbrWaveforms"] = np.array([857252], dtype="i4")
            full = h5.create_group("FullSpectra")
            full.create_dataset("TofData", data=data, compression="gzip", compression_opts=1)
            full.attrs["Single Ion Signal"] = np.array([0.1], dtype="f4")
            full.attrs["SampleInterval"] = np.array([1e-10], dtype="f4")
            full.attrs["MassCalibMode"] = np.array([calibration_mode], dtype="i4")
            full.attrs["MassCalibration p1"] = np.array([cal.p1])
            full.attrs["MassCalibration p2"] = np.array([cal.p2])
            timing = h5.create_group("TimingData")
            timing.create_dataset("BufTimes", data=np.arange(writes * bufs, dtype="f8").reshape(writes, bufs) * 30.0)
            timing.attrs["TofPeriod"] = np.array([35000])
            timing.attrs["AcquisitionTimeZero"] = np.array([133334198233010000 + start_day * 864000000000], dtype="u8")
            if traces:
                valves = h5.create_group("AddTraces/PTR-Misc")
                valves.create_dataset("TwInfo", data=np.array([b"DO3_Set[]  "], dtype="S256"))
                valves.create_dataset("TwData", data=np.ones((writes, bufs, 1)))
                h5.create_group("AddTraces/Empty")  # a group without data, as some recorder versions write
        return path

    return write


RESULT_TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Methanol_33;CH5O+;33.033491;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Benzene_79;C6H7+;79.054227;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Toluene_13C_94;[13C]C6H9+;94.073232;0;0;1;M;N;1;1;none
1;Cresol_109;C7H9O+;109.064791;0;0;1;M;N;1;1;none
1;C8H13_109;C8H13+;109.101177;0;0;1;M;N;1;1;none
1;Absent_121;C8H9O+;121.064791;0;0;1;M;N;1;1;none
0;Butanone_73;C4H9O+;73.064791;0;0;1;M;N;1;1;none
"""
RESULT_SETTINGS = """
[instrument]
name = "test instrument"
[peak_table]
path = "table.csv"
extra_ions = ["NO+"]
[calibration]
ions = ["H3[18O]+", "H5[18O]O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
model = "sqrt"
block = 5
"""
RESULT_IONS = {  # formula: ions per spectrum
    "H3[18O]+": 60000, "NO+": 30000, "CH5O+": 8000, "H5[18O]O+": 40000, "C2H5O+": 5000, "C3H7O+": 20000,
    "C4H9O+": 1500, "C6H7+": 3000, "C7H9+": 12000, "[13C]C6H9+": 12000 * 7 * 0.0108157, "C7H9O+": 2500,
    "C8H13+": 900, "C6H4Cl3+": 30000, "C6H4Cl2[37Cl]+": 28700,
}


@pytest.fixture(scope="session")
def result_file(tmp_path_factory, write_raw_file):
    """A processed file of 15 synthetic spectra: the path of its result file (see RESULT_IONS for what is in it)."""
    from fairtof.config import load_config
    from fairtof.peaklist import ion_mass
    from fairtof.process import process_file

    folder = tmp_path_factory.mktemp("result")
    (folder / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    (folder / "settings.toml").write_text(RESULT_SETTINGS, encoding="utf-8")
    raw = write_raw_file(folder / "2024.01.01-00h00m00s.h5", [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()],
                         writes=3, seed=5)
    return process_file(raw, load_config(folder / "settings.toml"), folder / "out").result


@pytest.fixture(autouse=True, scope="session")
def viewer_memory_in_a_test_folder(tmp_path_factory):
    """What the viewer remembers between runs (the folder of the last file) goes to a test folder, not to the user's own."""
    try:
        from PyQt6.QtCore import QSettings
    except ImportError:
        return
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path_factory.mktemp("viewer_memory")))
