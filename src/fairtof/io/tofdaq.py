"""Reader for HDF5 files written by Tofwerk's TofDaq recorder.

Ionicon PTR-ToF instruments (PTR-Manager) and Tofwerk instruments both write this
layout. Spectra are stored as ``FullSpectra/TofData[write, buf, segment, sample]``;
this reader presents them as one flat series of spectra in time order and reads
them from disk only on request.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

# AcquisitionTimeZero counts 100 ns ticks since 1601-01-01 UTC (Windows FILETIME);
# this is the number of such ticks between then and 1970-01-01.
_TICKS_1601_TO_1970 = 116_444_736_000_000_000


def _scalar(attrs, name):
    value = np.asarray(attrs[name]).ravel()[0]
    return value.decode("latin1") if isinstance(value, bytes) else value


class TofDaqFile:
    """One raw file, opened read-only. Use as a context manager.

    Attributes
    ----------
    n_spectra : number of recorded spectra (an aborted last write is cut off).
    n_samples : number of time-of-flight bins per spectrum.
    time : acquisition start of each spectrum, ``datetime64[ns]`` in UTC.
    counts_to_cps : factor that turns a sum of raw spectrum values into ions per second.
    units_per_ion : raw spectrum value recorded for one ion.
    extractions_per_spectrum : how many extractions of the mass spectrometer were added up for one spectrum.
    software : acquisition software version string, or "" if not recorded.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._h5 = h5py.File(self.path, "r")
        self._tofdata = self._h5["FullSpectra/TofData"]
        n_writes, n_bufs, n_segments, self.n_samples = self._tofdata.shape
        if n_segments != 1:
            raise NotImplementedError(f"{self.path.name}: {n_segments} segments per buf are not supported yet")
        self._n_bufs = n_bufs

        seconds = self._h5["TimingData/BufTimes"][:].ravel()
        # Unwritten bufs have time 0; the very first spectrum legitimately starts at 0.
        self.n_spectra = int(np.flatnonzero(seconds > 0)[-1]) + 1 if np.any(seconds > 0) else 1
        ticks = int(_scalar(self._h5["TimingData"].attrs, "AcquisitionTimeZero"))
        start = np.datetime64((ticks - _TICKS_1601_TO_1970) * 100, "ns")
        self.time = start + (seconds[: self.n_spectra] * 1e9).astype("timedelta64[ns]")

        root, full = self._h5.attrs, self._h5["FullSpectra"].attrs
        single_ion_signal = float(_scalar(full, "Single Ion Signal")) * 1e-9  # mV ns -> mV s
        sample_interval = float(_scalar(full, "SampleInterval"))  # s
        tof_period = float(_scalar(self._h5["TimingData"].attrs, "TofPeriod")) * 1e-9  # ns -> s
        n_waveforms = float(_scalar(root, "NbrWaveforms"))
        self.units_per_ion = single_ion_signal / sample_interval
        self.extractions_per_spectrum = n_waveforms
        self.counts_to_cps = sample_interval / single_ion_signal / (n_waveforms * tof_period)
        self.software = str(_scalar(root, "IC_SoftwareVersion")) if "IC_SoftwareVersion" in root else ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._h5.close()

    def instrument_calibration(self):
        """Return (p1, p2) of the recorder's own calibration, bin = p1 * sqrt(m/z) + p2.

        If ``first_guess`` was set (see `masscal.coarse_calibration`), that is returned instead.
        """
        if getattr(self, "first_guess", None) is not None:
            return self.first_guess
        full = self._h5["FullSpectra"].attrs
        mode = int(_scalar(full, "MassCalibMode")) if "MassCalibMode" in full else 0
        if mode != 0:
            raise NotImplementedError(f"{self.path.name}: recorder calibration mode {mode} is not supported yet")
        return float(_scalar(full, "MassCalibration p1")), float(_scalar(full, "MassCalibration p2"))

    def spectra(self, start=0, stop=None):
        """Return raw spectra ``start`` to ``stop`` (exclusive) as an array (n, n_samples)."""
        stop = self.n_spectra if stop is None else min(stop, self.n_spectra)
        if not 0 <= start < stop:
            raise IndexError(f"spectra {start}:{stop} outside 0:{self.n_spectra}")
        first_write, last_write = start // self._n_bufs, (stop - 1) // self._n_bufs
        block = self._tofdata[first_write : last_write + 1, :, 0, :].reshape(-1, self.n_samples)
        offset = first_write * self._n_bufs
        return block[start - offset : stop - offset]

    def mean_spectrum(self, start=0, stop=None, chunk=60):
        """Return the mean of spectra ``start`` to ``stop`` without loading them all at once."""
        stop = self.n_spectra if stop is None else min(stop, self.n_spectra)
        total = np.zeros(self.n_samples)
        for first in range(start, stop, chunk):
            total += self.spectra(first, min(first + chunk, stop)).sum(axis=0, dtype=float)
        return total / (stop - start)

    def traces(self):
        """Return the recorded instrument channels as {group: {channel name: values per spectrum}}.

        Groups are e.g. "PTR-Instrument", "PTR-Misc" (valve outputs) and "LCU".
        """
        result = {}
        for group_name, group in self._h5.get("AddTraces", {}).items():
            if "TwData" not in group or "TwInfo" not in group:
                continue
            names = [n.decode("latin1").strip() for n in group["TwInfo"][:]]
            data = group["TwData"][:]
            data = data.reshape(-1, data.shape[-1])[: self.n_spectra]
            result[group_name] = {name: data[:, i] for i, name in enumerate(names)}
        return result

    def sha256(self):
        """Return the SHA-256 checksum of the file, for provenance records."""
        digest = hashlib.sha256()
        with open(self.path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
