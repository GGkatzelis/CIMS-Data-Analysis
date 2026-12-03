"""Instrument history: a line of numbers per file, and the comparison of a file with those before it."""
import csv

import netCDF4
import numpy as np
import pytest
from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE

from fairtof.config import load_config
from fairtof.history import (COLUMNS, MIN_FILES, N_FILES, QUANTITIES, compare, history_path, read_history, summary,
                             update_history)
from fairtof.peaklist import ion_mass
from fairtof.process import process_file

USUAL = {"resolution": 2200.0, "baseline": 0.05, "calibration_p95_ppm": 4.0, "leave_one_out_p95_ppm": 6.0,
         "calibration_ions_used": 10.0, "not_reproduced": 0.08, "scatter_over_uncertainty": 0.95, "mass_axis_p1": 16854.0,
         "calibration_ions": "NH4+; H3[18O]+; NO+; Acetone_59"}


def past(count, start_day=1, **changes):
    """``count`` earlier files, one a day, with a little scatter around USUAL."""
    rows = []
    for k in range(count):
        wobble = 1.0 + 0.004 * ((k * 7) % 5 - 2)                       # -0.8 % to +0.8 %
        row = {key: value * wobble if key in QUANTITIES else value for key, value in USUAL.items()}
        row.update(changes)
        rows.append({"raw_file": f"file{k:02d}.h5", "start": f"2023-07-{start_day + k:02d}T00:00:00", **row})
    return rows


def result(checks):
    assert len(checks) == 1 and checks[0].step == "History"
    return checks[0]


def test_a_file_like_those_before_it_passes():
    check = result(compare(dict(USUAL), "2023-08-01T00:00:00", past(12)))
    assert check.passed and check.result == "like the 12 files before it"


def test_too_few_earlier_files_say_nothing():
    for count in (0, MIN_FILES - 1):
        check = result(compare(dict(USUAL, resolution=900.0), "2023-08-01T00:00:00", past(count)))
        assert check.passed and "too few to say" in check.result and check.limit == "for information"
    assert not result(compare(dict(USUAL, resolution=900.0), "2023-08-01T00:00:00", past(MIN_FILES))).passed
    said = [result(compare(USUAL, "2023-08-01T00:00:00", past(count))).result.split(":")[0] for count in (0, 1, 2)]
    assert said == ["0 earlier files", "1 earlier file", "2 earlier files"]


@pytest.mark.parametrize("key, value, shown", [
    ("resolution", 1900.0, "1900, usually 2200"), ("baseline", 0.2, "0.2, usually 0.05"),
    ("calibration_p95_ppm", 9.0, "9.0, usually 4.0"), ("leave_one_out_p95_ppm", 14.0, "14.0, usually 6.0"),
    ("calibration_ions_used", 5.0, "5, usually 10"), ("not_reproduced", 0.15, "0.150, usually 0.080"),
    ("scatter_over_uncertainty", 1.3, "1.30, usually 0.95"), ("mass_axis_p1", 17500.0, "17500.00, usually 16854.00"),
])
def test_each_number_far_from_its_usual_value_is_named_with_both_values(key, value, shown):
    check = result(compare(dict(USUAL, **{key: value}), "2023-08-01T00:00:00", past(12)))
    assert not check.passed and check.result.startswith("unlike the 12 files before it in: ")
    assert shown in check.result and QUANTITIES[key][0] in check.result
    assert check.result.count("usually") == 1                          # and nothing else is named


def test_a_small_difference_is_not_reported_however_steady_the_number_was():
    steady = [dict(row, resolution=2200.0) for row in past(12)]         # no scatter at all in the earlier files
    assert result(compare(dict(USUAL, resolution=2200.0 * 1.04), "2023-08-01T00:00:00", steady)).passed       # 4 %: within 5 %
    assert not result(compare(dict(USUAL, resolution=2200.0 * 1.06), "2023-08-01T00:00:00", steady)).passed


def test_a_number_that_always_scattered_widely_needs_a_large_difference():
    rows = past(12)
    for k, row in enumerate(rows):
        row["baseline"] = 0.05 * (1.0 + 0.5 * (k % 3 - 1))             # 0.025, 0.05, 0.075 in turn: scatter 0.037
    assert result(compare(dict(USUAL, baseline=0.14), "2023-08-01T00:00:00", rows)).passed       # 2.4 times the scatter
    assert not result(compare(dict(USUAL, baseline=0.25), "2023-08-01T00:00:00", rows)).passed   # 5.4 times


def test_a_calibration_ion_that_was_always_there_and_is_gone_is_reported():
    rows = past(10)
    rows[3]["calibration_ions"] = "NH4+; H3[18O]+; NO+"                # acetone was usable in 9 of 10: nearly always
    for row in rows[:5]:
        row["calibration_ions"] += "; Toluene_93"                      # toluene in 5 of 10: not expected
    check = result(compare(dict(USUAL, calibration_ions="NH4+; H3[18O]+; NO+"), "2023-08-01T00:00:00", rows))
    assert not check.passed and check.result.endswith("though it nearly always was: Acetone_59")
    assert result(compare(dict(USUAL, calibration_ions="Acetone_59; NO+; H3[18O]+; NH4+; C2H5O+"), "2023-08-01T00:00:00", rows)).passed


def test_only_earlier_files_since_the_last_change_and_the_last_twenty_count():
    old = past(15, resolution=3000.0)                     # before a change of the instrument: another resolution
    for row in old:
        row["start"] = row["start"].replace("2023-07", "2023-05")
    new = past(8)
    now = dict(USUAL)
    assert not result(compare(now, "2023-08-01T00:00:00", old + new[:2])).passed          # judged against the old state
    check = result(compare(now, "2023-08-01T00:00:00", old + new, changed="2023-07-01"))
    assert check.passed and check.result == "like the 8 files before it"
    assert "since 2023-07-01" in result(compare(now, "2023-08-01T00:00:00", old + new[:3], changed="2023-07-01")).result
    # files measured later, and the file itself, are no part of its past
    later = [dict(row, start="2023-09-01T00:00:00", resolution=900.0) for row in past(6)]
    itself = dict(new[0], raw_file="this.h5", start="2023-07-31T00:00:00", resolution=900.0)
    assert result(compare(now, "2023-08-01T00:00:00", new + later + [itself], raw_file="this.h5")).result == "like the 8 files before it"
    many = past(28)                                                    # the first eight differ; only the last twenty count
    for row in many[:8]:
        row["resolution"] = 3000.0
    assert result(compare(now, "2023-08-01T00:00:00", many)).result == f"like the {N_FILES} files before it"


def test_missing_numbers_are_passed_over(tmp_path):
    rows = past(12)
    for row in rows[:9]:
        row["leave_one_out_p95_ppm"] = float("nan")                    # written by an earlier version: 3 values left
    now = dict(USUAL, leave_one_out_p95_ppm=50.0, resolution=float("nan"))
    assert result(compare(now, "2023-08-01T00:00:00", rows)).passed


def test_history_file_is_kept_in_order_and_a_file_processed_again_replaces_its_line(tmp_path):
    path = history_path(tmp_path, "PTR-ToF-MS, lab 2 / new")
    assert path.name == "fairtof_history_PTR_ToF_MS_lab_2_new.csv" and history_path(tmp_path, "").name == "fairtof_history_instrument.csv"
    assert read_history(path) == []
    update_history(path, "b.h5", "2023-07-02T00:00:00", "2023-08-01T10:00:00Z", "fairtof 0.0.1", dict(USUAL))
    update_history(path, "a.h5", "2023-07-01T00:00:00", "2023-08-01T10:01:00Z", "fairtof 0.0.1", dict(USUAL, resolution=2100.0))
    rows = update_history(path, "b.h5", "2023-07-02T00:00:00", "2023-08-02T09:00:00Z", "fairtof 0.0.2", dict(USUAL, resolution=2300.0,
                                                                                                         baseline=float("nan")))
    assert [row["raw_file"] for row in rows] == ["a.h5", "b.h5"]
    again = read_history(path)
    assert [(row["raw_file"], row["resolution"], row["software"]) for row in again] == [("a.h5", 2100.0, "fairtof 0.0.1"),
                                                                                         ("b.h5", 2300.0, "fairtof 0.0.2")]
    assert np.isnan(again[1]["baseline"]) and again[0]["calibration_ions"] == USUAL["calibration_ions"]
    assert again[0]["mass_axis_p1"] == 16854.0 and not path.with_suffix(".csv.part").exists()
    with open(path, newline="", encoding="utf-8") as stream:
        assert next(csv.reader(stream)) == COLUMNS
    # a cell someone typed text into is a missing value, not an error
    path.write_text(path.read_text(encoding="utf-8").replace("2100", "about 2100"), encoding="utf-8")
    assert np.isnan(read_history(path)[0]["resolution"])


def test_processing_writes_the_history_and_judges_the_next_file_by_it(tmp_path, write_raw_file):
    """Six files one after the other; the seventh has peaks half as wide again."""
    (tmp_path / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    (tmp_path / "settings.toml").write_text(RESULT_SETTINGS, encoding="utf-8")
    config = load_config(tmp_path / "settings.toml")
    peaks = [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()]
    done = []
    for k in range(7):
        raw = write_raw_file(tmp_path / f"2024.01.0{k + 1}-00h00m00s.h5", peaks, writes=1, seed=k, start_day=k,
                             resolution=2200.0 if k < 6 else 1500.0)
        done.append(process_file(raw, config, tmp_path / "out"))
    record = history_path(tmp_path / "out", "test instrument")
    rows = read_history(record)
    assert [row["raw_file"] for row in rows] == [f"2024.01.0{k + 1}-00h00m00s.h5" for k in range(7)]
    assert rows[0]["start"] < rows[1]["start"] and rows[0]["software"].startswith("fairtof ")
    assert rows[0]["resolution"] == pytest.approx(2200.0, rel=0.03) and rows[6]["resolution"] == pytest.approx(1500.0, rel=0.03)
    assert rows[0]["baseline"] == pytest.approx(0.05, rel=0.15) and rows[0]["mass_axis_p1"] == pytest.approx(16854.0, rel=1e-4)
    assert rows[0]["calibration_ions_used"] == len(rows[0]["calibration_ions"].split("; ")) >= 4
    history = [next(c for c in file.checks if c.step == "History") for file in done]
    assert all("too few to say" in check.result for check in history[:5])
    assert history[5].passed and history[5].result == "like the 5 files before it"
    assert not history[6].passed and "resolution" in history[6].result and "usually 22" in history[6].result
    with netCDF4.Dataset(done[6].result) as data:                      # and the check is in the result file with the others
        at = list(data["check_step"][:]).index("History")
        assert data["check_result"][at] == history[6].result and data["check_passed"][at] == 0
    # processed again, a file is compared with the same earlier files as the first time: not with itself, not with later ones
    again = next(c for c in process_file(tmp_path / "2024.01.06-00h00m00s.h5", config, tmp_path / "out").checks if c.step == "History")
    assert again.result == history[5].result and len(read_history(record)) == 7
    # switched off in the settings: no check, and no file in a new folder
    (tmp_path / "off.toml").write_text(RESULT_SETTINGS + "[output]\nhistory = false\n", encoding="utf-8")
    off = process_file(tmp_path / "2024.01.01-00h00m00s.h5", load_config(tmp_path / "off.toml"), tmp_path / "other")
    assert not any(c.step == "History" for c in off.checks) and not list((tmp_path / "other").glob("fairtof_history*"))


def test_the_summary_of_a_processed_file_holds_every_number_of_the_history(result_file):
    rows = read_history(history_path(result_file.parent, "test instrument"))
    assert len(rows) == 1 and set(rows[0]) == set(COLUMNS)
    assert all(np.isfinite(rows[0][key]) for key in QUANTITIES)
    assert 0.0 <= rows[0]["not_reproduced"] < 0.05 and 0.3 < rows[0]["scatter_over_uncertainty"] < 2.0
    assert 0.0 < rows[0]["calibration_p95_ppm"] <= rows[0]["leave_one_out_p95_ppm"] < 15.0
    assert summary.__doc__ and rows[0]["start"] == "2023-07-09T23:43:43"
