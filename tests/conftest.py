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
              segments=1, calibration_mode=0, traces=True):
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
            timing.attrs["AcquisitionTimeZero"] = np.array([133334198233010000], dtype="u8")
            if traces:
                valves = h5.create_group("AddTraces/PTR-Misc")
                valves.create_dataset("TwInfo", data=np.array([b"DO3_Set[]  "], dtype="S256"))
                valves.create_dataset("TwData", data=np.ones((writes, bufs, 1)))
                h5.create_group("AddTraces/Empty")  # a group without data, as some recorder versions write
        return path

    return write
