"""One raw file from start to finish, as set out in a settings file."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fairtof.diagnostics import peak_checks, unexplained_signal
from fairtof.export import write_peak_checks, write_result, write_unexplained
from fairtof.fit import fit_file
from fairtof.io import TofDaqFile
from fairtof.peaklist import ion_mass, read_peak_table


@dataclass(frozen=True)
class Processed:
    """What `process_file` produced: the files written and a few numbers for a log line."""

    result: Path
    review_files: tuple
    n_spectra: int
    n_peaks: int
    seconds: float
    worst_calibration_ppm: float
    n_doubtful: int
    n_unexplained: int


def load_peak_list(config):
    """Return the `peaklist.PeakList` of a run: the table plus extra ions and calibration ions."""
    table = read_peak_table(config.peak_table, config.peak_table_mode)
    return table.with_ions(list(config.extra_ions) + list(config.calibration_ions))


def result_path(raw_path, config, output_directory=None):
    """Return where the result of ``raw_path`` is written."""
    raw_path = Path(raw_path)
    directory = output_directory or config.output_directory or raw_path.parent
    return Path(directory) / f"{raw_path.stem}.fairtof.nc"


def process_file(raw_path, config, output_directory=None):
    """Process one raw file and write its result (and review) files; return a `Processed`."""
    started = time.perf_counter()
    peak_list = load_peak_list(config)
    target = result_path(raw_path, config, output_directory)
    with TofDaqFile(raw_path) as raw:
        fit = fit_file(
            raw, peak_list.masses, [ion_mass(ion) for ion in config.calibration_ions],
            shape_masses=[ion_mass(ion) for ion in config.shape_ions],
            isotope_peaks=peak_list.isotope_peaks(config.isotope_threshold),
            block=config.block, model=config.calibration_model, search_ppm=config.search_ppm,
            half_window=config.half_window)
        checks = peak_checks(fit, peak_list.names)
        write_result(target, raw, fit, peak_list, config, checks)
        review_files, n_unexplained = (), 0
        if config.review:
            unexplained = unexplained_signal(fit, peak_list)
            n_unexplained = len(unexplained)
            stem = target.with_suffix("")
            review_files = (write_unexplained(f"{stem}.unexplained.csv", unexplained),
                            write_peak_checks(f"{stem}.peak_checks.csv", checks))
        residual = fit.calibration_residual_ppm
        worst = float(np.nanmax(np.abs(residual))) if np.any(np.isfinite(residual)) else float("nan")
        return Processed(target, review_files, raw.n_spectra, len(peak_list), time.perf_counter() - started, worst,
                         sum(1 for check in checks if check.remarks), n_unexplained)
