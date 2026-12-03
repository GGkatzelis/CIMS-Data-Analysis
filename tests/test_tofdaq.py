import h5py
import numpy as np
import pytest

from fairtof.io import TofDaqFile

N_WRITES, N_BUFS, N_SAMPLES = 3, 4, 50


@pytest.fixture
def raw_file(tmp_path):
    """A minimal file in the TofDaq layout whose last write was aborted after 2 bufs."""
    path = tmp_path / "raw.h5"
    data = np.arange(N_WRITES * N_BUFS * N_SAMPLES, dtype="f4").reshape(N_WRITES, N_BUFS, 1, N_SAMPLES)
    times = np.arange(N_WRITES * N_BUFS, dtype="f8").reshape(N_WRITES, N_BUFS) * 30.0
    times[2, 2:] = 0.0
    with h5py.File(path, "w") as h5:
        h5.attrs["NbrWaveforms"] = np.array([1000], dtype="i4")
        h5.attrs["IC_SoftwareVersion"] = np.bytes_(b"PTR-Manager 3.5.0")
        full = h5.create_group("FullSpectra")
        full.create_dataset("TofData", data=data)
        full.attrs["Single Ion Signal"] = np.array([0.1], dtype="f4")
        full.attrs["SampleInterval"] = np.array([1e-10], dtype="f4")
        full.attrs["MassCalibMode"] = np.array([0], dtype="i4")
        full.attrs["MassCalibration p1"] = np.array([16854.0])
        full.attrs["MassCalibration p2"] = np.array([2935.0])
        timing = h5.create_group("TimingData")
        timing.create_dataset("BufTimes", data=times)
        timing.attrs["TofPeriod"] = np.array([35000])
        # 2023-07-09 23:43:43.301 UTC as 100 ns ticks since 1601
        timing.attrs["AcquisitionTimeZero"] = np.array([133334198233010000], dtype="u8")
        valves = h5.create_group("AddTraces/PTR-Misc")
        valves.create_dataset("TwInfo", data=np.array([b"DO3_Set[]  ", b"DO4_Set[]"], dtype="S256"))
        valves.create_dataset("TwData", data=np.arange(N_WRITES * N_BUFS * 2, dtype="f8").reshape(N_WRITES, N_BUFS, 2))
    return path, data.reshape(-1, N_SAMPLES)


def test_counts_spectra_and_times(raw_file):
    path, flat = raw_file
    with TofDaqFile(path) as raw:
        assert (raw.n_spectra, raw.n_samples) == (10, N_SAMPLES)
        assert raw.time[0] == np.datetime64("2023-07-09T23:43:43.301")
        assert raw.time[-1] - raw.time[0] == np.timedelta64(270, "s")
        assert np.array_equal(raw.spectra(), flat[:10])
        assert np.array_equal(raw.spectra(3, 9), flat[3:9])
        assert np.allclose(raw.mean_spectrum(2, 9, chunk=3), flat[2:9].mean(axis=0))
        with pytest.raises(IndexError):
            raw.spectra(10, 12)


def test_conversion_calibration_and_traces(raw_file):
    path, _ = raw_file
    with TofDaqFile(path) as raw:
        # 1000 extractions of 35 us = 0.035 s per spectrum; one raw unit is one ion.
        assert np.isclose(raw.counts_to_cps, 1 / 0.035, rtol=1e-5)
        assert raw.instrument_calibration() == (16854.0, 2935.0)
        assert raw.software == "PTR-Manager 3.5.0"
        traces = raw.traces()["PTR-Misc"]
        assert list(traces) == ["DO3_Set[]", "DO4_Set[]"]
        assert np.array_equal(traces["DO4_Set[]"], np.arange(1, 20, 2, dtype=float))
        assert len(raw.sha256()) == 64
