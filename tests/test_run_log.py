"""The run log: how many spectra, at which time resolution, how many peaks, and how long it took."""
import csv
import shutil

import pytest

from fairtof.cli import main
from fairtof.config import load_config
from fairtof.history import RUN_COLUMNS, RUN_LOG, log_run
from fairtof.process import process_file
from fairtof.results import Result
from fairtof.trial import run_trial


def rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_a_line_holds_the_numbers_and_the_rates_worked_out_from_them(tmp_path):
    row = {"processed": "2024-01-01T00:00:00Z", "software": "fairtof x", "raw_file": "a.h5", "start": "2023-01-01T00:00:00",
           "spectra": 720, "time_resolution_s": 30.000004, "bins_per_spectrum": 320000, "peaks_fitted": 265, "library_ions": 1632,
           "review": "yes", "report": "no", "processing_seconds": 23.96}
    path = log_run(tmp_path / "new", row)
    assert path == tmp_path / "new" / RUN_LOG and path.read_text(encoding="utf-8").splitlines()[0] == ",".join(RUN_COLUMNS)
    line = rows(path)[0]
    assert (line["spectra"], line["time_resolution_s"], line["peaks_fitted"], line["processing_seconds"]) == ("720", "30", "265", "24.0")
    assert float(line["ms_per_spectrum"]) == pytest.approx(1e3 * 23.96 / 720, abs=0.05)
    assert float(line["microseconds_per_spectrum_and_peak"]) == pytest.approx(1e6 * 23.96 / 720 / 265, abs=0.05)
    log_run(tmp_path / "new", {**row, "spectra": 0, "peaks_fitted": 0})   # nothing to divide by: no error
    assert len(rows(path)) == 2 and path.read_text(encoding="utf-8").count("processed,") == 1


def test_every_run_adds_a_line_and_the_result_says_how_long_it_took(result_file, tmp_path, capsys):
    source = result_file.parent.parent
    for name in ("table.csv", "settings.toml"):
        shutil.copy(source / name, tmp_path / name)
    raw, config = source / "2024.01.01-00h00m00s.h5", load_config(tmp_path / "settings.toml")
    done = process_file(raw, config, tmp_path / "out")
    assert done.time_resolution == pytest.approx(30.0) and done.seconds > 0
    attributes = Result.open(done.result).attributes
    assert attributes["processing_seconds"] == pytest.approx(done.seconds, abs=0.06) and attributes["time_resolution_seconds"] == pytest.approx(30.0)
    assert main(["process", str(tmp_path / "settings.toml"), str(raw), "-o", str(tmp_path / "out")]) == 0
    assert "15 spectra of 30 s, " in capsys.readouterr().out
    lines = rows(tmp_path / "out" / RUN_LOG)
    assert len(lines) == 2 and {line["raw_file"] for line in lines} == {raw.name}       # the same file twice: two lines
    first = lines[0]
    assert (first["spectra"], first["time_resolution_s"], first["peaks_fitted"]) == ("15", "30", str(done.n_peaks))
    assert first["library_ions"] == "0" and first["review"] == "yes" and first["report"] == "no"
    assert float(first["processing_seconds"]) == pytest.approx(done.seconds, abs=0.06) and first["software"].startswith("fairtof ")
    assert int(first["bins_per_spectrum"]) > 100000 and first["start"].startswith("20")


def test_trials_are_kept_out_of_the_run_log(result_file, tmp_path):
    source = result_file.parent.parent
    for name in ("table.csv", "settings.toml"):
        shutil.copy(source / name, tmp_path / name)
    run_trial(source / "2024.01.01-00h00m00s.h5", tmp_path / "settings.toml", tmp_path / "trial")
    assert not (tmp_path / "trial" / RUN_LOG).exists()
