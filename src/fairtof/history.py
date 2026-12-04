"""Instrument history: is this file like the files before it?

The checks of `evaluation` judge a file against fixed limits. An instrument also has
its own normal: its resolution, its baseline, the calibration ions that are always
there. A file within every limit can still be unusual for its instrument, and that
is often the first sign of a change (a detector getting old, a leak, a voltage that
was touched).

For each processed file a line of numbers (`summary`) is kept in a history file, one
per instrument, next to the results. A new file is compared (`compare`) with the
files measured before it - the last `N_FILES` of them - and what lies outside their
usual range is reported as a check. Nothing is learned beyond the median and the
scatter of those files, and nothing here changes a result.

The history file is a CSV table and can be read and corrected with any editor.
After a change to the instrument the earlier files are no longer its normal: give
the date in the settings (``[instrument] changed``) and only later files are used.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np

from fairtof.evaluation import Check

N_FILES = 20   # earlier files that define "normal"
MIN_FILES = 5  # fewer than this say too little
N_SIGMA = 4.0  # outside the usual range: this many times the scatter of the earlier files ...
# ... and at least this relative difference from their median (a very steady number must not flag a trifle)
QUANTITIES = {
    "resolution": ("resolution (m/z over peak width, median of the shape ions)", 0.05, ".0f"),
    "baseline": ("baseline (ions per bin and spectrum, median along the mass axis)", 0.5, ".3g"),
    "calibration_p95_ppm": ("calibration residuals (95 % within, ppm)", 0.5, ".1f"),
    "leave_one_out_p95_ppm": ("calibration ions left out of the fit (95 % within, ppm)", 0.5, ".1f"),
    "calibration_ions_used": ("number of calibration ions used", 0.3, ".0f"),
    "not_reproduced": ("share of the signal the fit does not reproduce", 0.3, ".3f"),
    "scatter_over_uncertainty": ("scatter of the time series over counting uncertainty", 0.15, ".2f"),
    "mass_axis_p1": ("mass axis (factor p1 of the first block)", 1e-4, ".2f"),
}
COLUMNS = ["raw_file", "start", "processed", "software", *QUANTITIES, "calibration_ions"]


def history_path(directory, instrument):
    """Return the history file of ``instrument`` in ``directory``."""
    name = re.sub(r"[^A-Za-z0-9]+", "_", instrument).strip("_") or "instrument"
    return Path(directory) / f"fairtof_history_{name}.csv"


RUN_LOG = "fairtof_runs.csv"
RUN_COLUMNS = ["processed", "software", "raw_file", "start", "spectra", "time_resolution_s", "bins_per_spectrum", "peaks_fitted",
               "library_ions", "review", "report", "processing_seconds", "ms_per_spectrum", "microseconds_per_spectrum_and_peak"]


def log_run(directory, row):
    """Add the line of one run to the run log (`RUN_LOG`) in ``directory`` and return the path of the log.

    The log says how long processing takes: for each run the number of spectra and
    their time resolution, the number of peaks fitted and the seconds it took. Every
    run adds a line, also of a file that was processed before, so that speeds can be
    followed over versions and settings. ``row`` holds the `RUN_COLUMNS` up to
    ``processing_seconds``; the two rates are worked out here.
    """
    path = Path(directory) / RUN_LOG
    seconds, spectra, peaks = float(row["processing_seconds"]), max(int(row["spectra"]), 1), max(int(row["peaks_fitted"]), 1)
    line = {**row, "time_resolution_s": f"{float(row['time_resolution_s']):.4g}", "processing_seconds": f"{seconds:.1f}",
            "ms_per_spectrum": f"{1e3 * seconds / spectra:.1f}",
            "microseconds_per_spectrum_and_peak": f"{1e6 * seconds / spectra / peaks:.1f}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, RUN_COLUMNS, extrasaction="ignore")
        if new:
            out.writeheader()
        out.writerow(line)
    return path


def summary(fit, evaluation, calibration_ions):
    """Return the numbers of one processed file that are kept in the history, as a dict.

    ``fit`` is the `fit.FileFit`, ``evaluation`` the `evaluation.Evaluation` and
    ``calibration_ions`` the names of the calibration ions used.
    """
    def p95(values):
        return float(np.nanpercentile(np.abs(values), 95)) if values is not None and np.any(np.isfinite(values)) else float("nan")

    listed = evaluation.unit_listed if len(evaluation.unit_mass) else np.zeros(0, dtype=bool)
    if evaluation.unit_source is not None:  # the ions from the ion source are summed up apart (see `evaluation.evaluate`)
        listed = listed & ~evaluation.unit_source
    weight = evaluation.unit_signal[listed]
    not_reproduced = float(np.sum(evaluation.unit_misfit[listed] * weight) / np.sum(weight)) if np.sum(weight) > 0 else float("nan")
    ratios = np.array([p.noise_ratio for p in evaluation.peaks if p.mean_cps >= 1.0])
    parameters = fit.calibration_parameters
    return {
        "resolution": float(np.median(fit.peak_shape.model.resolutions)),
        "baseline": float(np.nanmedian(fit.baseline_nodes) / fit.units_per_ion),
        "calibration_p95_ppm": p95(fit.calibration_residual_ppm),
        "leave_one_out_p95_ppm": p95(evaluation.leave_one_out_ppm),
        "calibration_ions_used": float(len(calibration_ions)),
        "not_reproduced": not_reproduced,
        "scatter_over_uncertainty": float(np.nanmedian(ratios)) if np.any(np.isfinite(ratios)) else float("nan"),
        "mass_axis_p1": float(parameters[0, 0]) if parameters is not None else float(fit.calibration.p1),
        "calibration_ions": "; ".join(calibration_ions),
    }


def read_history(path):
    """Return the lines of a history file as a list of dicts (numbers as float); empty if there is no file."""
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in QUANTITIES:
            try:
                row[key] = float(row.get(key, "") or "nan")
            except ValueError:  # a cell someone typed into: treated as missing
                row[key] = float("nan")
    return rows


def update_history(path, raw_file, start, processed, software, numbers):
    """Put the line of one processed file into the history file and return all its lines.

    A file that is processed again replaces its earlier line. Lines are kept in
    order of ``start`` (ISO text, as are ``processed``).
    """
    path = Path(path)
    rows = [row for row in read_history(path) if row.get("raw_file") != raw_file]
    rows.append({"raw_file": raw_file, "start": start, "processed": processed, "software": software, **numbers})
    rows.sort(key=lambda row: (row.get("start", ""), row.get("raw_file", "")))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.part")
    with open(temporary, "w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, COLUMNS, extrasaction="ignore")
        out.writeheader()
        for row in rows:
            out.writerow({key: (format(row[key], ".8g") if key in QUANTITIES and np.isfinite(row[key])
                                else "" if key in QUANTITIES else row.get(key, "")) for key in COLUMNS})
    os.replace(temporary, path)  # the old file stays whole if writing fails halfway
    return rows


def compare(numbers, start, rows, raw_file="", changed=None):
    """Compare one file with the files measured before it; return a list of `evaluation.Check`.

    ``numbers`` is the `summary` of the file and ``start`` its start time (ISO
    text); ``rows`` are the lines of the history. Used are the last `N_FILES` lines
    that started before this file, are not this file, and started on or after
    ``changed`` (ISO date, the last change to the instrument). With fewer than
    `MIN_FILES` such lines nothing is judged.

    A number is reported if it differs from the median of the earlier files by
    more than `N_SIGMA` times their scatter and by more than its relative
    allowance in `QUANTITIES`. A calibration ion that was used in at least nine of
    ten earlier files and is not used now is reported too.
    """
    earlier = [row for row in rows if row.get("raw_file") != raw_file and row.get("start", "") < start
               and (changed is None or row.get("start", "") >= str(changed))][-N_FILES:]
    question = "Is the file like the files measured before it on this instrument?"
    if len(earlier) < MIN_FILES:
        since = f" since {changed}" if changed else ""
        files = "1 earlier file" if len(earlier) == 1 else f"{len(earlier)} earlier files"
        return [Check("History", question, f"{files}{since}: too few to say (needs {MIN_FILES})",
                      "for information", True)]
    unusual = []
    for key, (text, allowance, pattern) in QUANTITIES.items():
        value = numbers.get(key, float("nan"))
        past = np.array([row[key] for row in earlier], dtype=float)
        past = past[np.isfinite(past)]
        if not np.isfinite(value) or len(past) < MIN_FILES:
            continue
        middle = float(np.median(past))
        scatter = 1.4826 * float(np.median(np.abs(past - middle)))
        if abs(value - middle) > max(N_SIGMA * scatter, allowance * abs(middle)):
            unusual.append(f"{text}: {format(value, pattern)}, usually {format(middle, pattern)} "
                           f"({format(float(past.min()), pattern)} to {format(float(past.max()), pattern)})")
    now = {ion for ion in numbers.get("calibration_ions", "").split("; ") if ion}
    counts = {}
    for row in earlier:
        for ion in {ion for ion in row.get("calibration_ions", "").split("; ") if ion}:
            counts[ion] = counts.get(ion, 0) + 1
    gone = sorted(ion for ion, count in counts.items() if count >= 0.9 * len(earlier) and ion not in now)
    if gone:
        unusual.append("not usable as calibration ion in this file, though it nearly always was: " + ", ".join(gone))
    result = (f"like the {len(earlier)} files before it" if not unusual
              else f"unlike the {len(earlier)} files before it in: " + "; ".join(unusual))
    return [Check("History", question, result, f"{N_SIGMA:g} times their scatter", not unusual)]
