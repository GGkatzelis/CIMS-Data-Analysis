"""Proposals from several files, and the reports: a peak proposed from every file is stable, and problems come first.

Two raw files with one peak table. Both hold butanone (a switched-off row) and CH5N2+ beside
acetaldehyde (in the library); only the first holds toluene as radical cation (in the library).
"""
import csv
import html

import numpy as np
import pytest

from fairtof import extend, trial
from fairtof.cli import main
from fairtof.config import load_config
from fairtof.extend import Candidate, across, propose, propose_across
from fairtof.extend_report import reason_class, write_proposal_report
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result
from tests.test_extend import LIBRARY, SETTINGS, STRONG, TABLE, sha

BOTH = [(ion_mass("C4H9O+"), 5000.0), (ion_mass("CH5N2+"), 20000.0)]


@pytest.fixture(scope="module")
def two(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("across")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "known.txt").write_text(LIBRARY, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    strong = [(ion_mass(ion), 40000.0) for ion in STRONG]
    write_raw_file(folder / "first.h5", strong + BOTH + [(ion_mass("C7H8+"), 5000.0)])
    write_raw_file(folder / "second.h5", strong + BOTH, seed=3)
    config = load_config(folder / "settings.toml")
    return folder, [process_file(folder / name, config, folder / "out").result for name in ("first.h5", "second.h5")]


@pytest.fixture(scope="module")
def found(two):
    lines = []
    return propose_across(two[1], report=lines.append), lines


def test_a_peak_proposed_from_every_file_is_stable_and_one_from_a_single_file_is_not(two, found):
    done, lines = found
    peaks = {peak.what: peak for peak in done.peaks}
    assert set(peaks) == {"CH5N2+", "Butanone_73", "C7H8+"} and [p.mass for p in done.peaks] == sorted(p.mass for p in done.peaks)
    for what in ("CH5N2+", "Butanone_73"):
        assert peaks[what].stable and peaks[what].kept_in == ("first.fairtof.nc", "second.fairtof.nc") and len(peaks[what].cps) == 2
    toluene = peaks["C7H8+"]
    assert not toluene.stable and toluene.kept_in == ("first.fairtof.nc",) and len(toluene.cps) == 1
    assert toluene.not_in == (("second.fairtof.nc", "no left-over signal that led to it"),)
    assert peaks["Butanone_73"].cps == pytest.approx([5000 / 30, 5000 / 30], rel=0.05) and peaks["CH5N2+"].alike == ()
    assert "2 peaks are proposed from every file, 1 from some only" in lines and lines[0] == "first.fairtof.nc:"


def test_the_stable_peaks_are_written_as_one_table_and_each_file_is_processed_with_it(two, found):
    folder, results = two
    done, lines = found
    assert done.folder == folder / "out" / "first.across_1" and done.note == ""
    assert done.table == done.folder / "stable_peaks" / trial.TABLE_NAME
    names = [peak.name for peak in __import__("fairtof.peaklist", fromlist=["x"]).read_peak_table(done.table).peaks]
    assert "Butanone_73" in names and any("CH5N2" in name for name in names) and not any("C7H8" in name for name in names)
    assert [before.path for before, _ in done.results] == results
    for before, after in done.results:
        assert len(after.names) == len(before.names) + 2 and after.path.parent == done.folder / "stable_peaks"
    first_after = done.results[0][1]                                     # toluene stays unexplained in the first file
    assert any(abs(u["mass"] - ion_mass("C7H8+")) < 0.01 for u in first_after.unexplained)
    assert not done.results[1][1].unexplained or max(u["cps"] for u in done.results[1][1].unexplained) < 5
    assert sha(folder / "table.csv") == sha(folder / "table.csv") and (folder / "table.csv").read_text(encoding="latin1") == TABLE
    assert [p.folder.name for p in done.proposals] == ["first", "second"] and all((p.folder / extend.REPORT_NAME).is_file() for p in done.proposals)
    assert any(line.startswith("table with the 2 stable peaks: ") for line in lines)


def test_the_comparison_is_written_as_a_list_and_as_a_report(found):
    done, _ = found
    with open(done.folder / extend.ACROSS_NAME, newline="", encoding="utf-8") as stream:
        rows = {row["peak"]: row for row in csv.DictReader(stream)}
    assert rows["C7H8+"]["stable"] == "no" and rows["C7H8+"]["proposed_from"] == "1" and rows["C7H8+"]["of_files"] == "2"
    assert rows["C7H8+"]["not_proposed_from"] == "second.fairtof.nc: no left-over signal that led to it"
    assert rows["Butanone_73"]["stable"] == "yes" and len(rows["Butanone_73"]["cps_in_those"].split(", ")) == 2
    text = html.unescape((done.folder / extend.ACROSS_REPORT_NAME).read_text(encoding="utf-8"))
    assert "2 peaks are proposed from every file, 1 from some only." in text
    problem, table = text.index("Problem: peaks that are not proposed from every file"), text.index("The stable peaks as one table")
    assert problem < table < text.index("<h2>The stable peaks</h2>")       # what is unsettled comes first
    assert "second.fairtof.nc: no left-over signal that led to it" in text[problem:table] and "1 of 2" in text[problem:table]
    assert "0 of the 2 stable peaks are ambiguous" in text and "The peak tables themselves are unchanged." in text


def test_a_peak_tried_and_dropped_or_listed_already_in_another_file_is_said_so(found):
    done, _ = found
    first, second = done.proposals
    dropped = Candidate(trial.Change("add", "C7H8+"), 92.06, 3.0, verdict="dropped: the fit of its unit mass is no better with it")
    peaks = across([first, extend.replace(second, candidates=second.candidates + (dropped,))])
    toluene = next(peak for peak in peaks if peak.what == "C7H8+")
    assert toluene.not_in == (("second.fairtof.nc", "tried, dropped: the fit of its unit mass is no better with it"),)
    listed = across([second, extend.replace(first, before=done.results[0][1], candidates=())])
    butanone = next(peak for peak in listed if peak.what == "Butanone_73")   # the second 'file' has it in its peak list
    assert butanone.stable and butanone.kept_in == ("second.fairtof.nc",) and butanone.listed_in == ("first.fairtof.nc",)
    assert across([]) == [] and all(peak.stable for peak in across([first]))


def test_files_with_different_settings_get_no_common_table_and_the_reason(two, tmp_path, write_raw_file, capsys):
    folder, results = two
    other = tmp_path / "other"
    other.mkdir()
    for name in ("table.csv", "known.txt"):
        (other / name).write_bytes((folder / name).read_bytes())
    (other / "settings.toml").write_text(SETTINGS + "\n[review]\nsignificance = 6.5\n", encoding="utf-8")
    write_raw_file(other / "third.h5", [(ion_mass(ion), 40000.0) for ion in STRONG] + BOTH, seed=4)
    third = process_file(other / "third.h5", load_config(other / "settings.toml"), other / "out").result
    assert main(["extend", str(results[0]), str(third), "-o", str(tmp_path / "apart")]) == 0
    out = capsys.readouterr().out
    assert "processed with different settings" in out and "2 peaks are proposed from every file, 1 from some only" in out
    assert str(tmp_path / "apart" / extend.ACROSS_REPORT_NAME) in out and "The peak tables themselves are unchanged." in out
    assert not (tmp_path / "apart" / "stable_peaks").exists()
    assert "processed with different settings" in (tmp_path / "apart" / extend.ACROSS_REPORT_NAME).read_text(encoding="utf-8")


def test_the_command_for_several_files_reports_each_and_refuses_what_fits_one_only(two, tmp_path, capsys):
    _, results = two
    assert main(["extend", *map(str, results), "-o", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "first.fairtof.nc with the stable peaks: peaks 6 -> 8" in out and "second.fairtof.nc with the stable peaks: peaks 6 -> 8" in out
    assert str(tmp_path / "cli" / extend.ACROSS_NAME) in out
    assert main(["extend", *map(str, results), "--raw", "x.h5"]) == 2
    assert "for one result file only" in capsys.readouterr().err
    assert main(["extend", str(results[0]), str(results[0])]) == 2
    assert "two or more different result files" in capsys.readouterr().err
    assert main(["extend", str(results[0]), "missing.nc"]) == 2
    assert "no such result file: missing.nc" in capsys.readouterr().err


def test_no_stable_peak_means_no_table(found, tmp_path, monkeypatch):
    done, _ = found
    first, second = done.proposals
    empty = extend.replace(second, candidates=())
    answers = iter([first, empty])
    monkeypatch.setattr(extend, "propose", lambda *a, **k: next(answers))
    monkeypatch.setattr(extend, "across", lambda proposals: [
        extend.AcrossPeak("C7H8+", 92.06, ("first.fairtof.nc",), (("second.fairtof.nc", "no left-over signal that led to it"),), (), (1.0,))])
    again = propose_across([first.before.path, second.before.path], tmp_path / "none", report=lambda line: None)
    assert again.table is None and again.results == () and again.note.startswith("No peak is proposed from every file")


# ── The report of one proposal ───────────────────────────────────────────────

def test_the_report_of_a_proposal_puts_the_problems_first(found):
    done, _ = found
    proposal = done.proposals[0]
    text = html.unescape((proposal.folder / extend.REPORT_NAME).read_text(encoding="utf-8"))
    order = [text.index(head) for head in ("What this is", "Problem 1: which ion a proposed peak is",
                                           "Problem 2: signal that stays unexplained", "Problem 3: checks outside their limit",
                                           "Tried and not proposed", "<h2>The proposed peaks</h2>")]
    assert order == sorted(order)
    assert "It does not show which ion it is" in text and "The peak table itself is unchanged." in text
    assert "0 of the 3 proposed peaks (0 % of their signal) are ambiguous" in text
    assert "min_gain 0.01, wing_ratio 300, wing_reach 6, max_rounds 4" in text and "No candidate was dropped." in text
    assert f"Status of the file with the proposed peaks: {proposal.after.attributes['delivery']}" in text
    for peak in ("Butanone_73", "add CH5N2+", "add C7H8+"):
        assert peak in text[order[-1]:]


def test_the_report_names_ambiguous_peaks_as_groups_and_counts_what_was_dropped_and_left(found, tmp_path):
    done, _ = found
    proposal = done.proposals[0]
    kept = [extend.replace(c, alike=(("C6H6N+", -137.0), ("C3H10NO2+", 93.0))) if c.change.what == "C7H8+" else c for c in proposal.candidates]
    name = next(c.name for c in kept if c.change.what == "C7H8+")
    dropped = [Candidate(trial.Change("add", "C5H9+"), 69.07, 4.0, verdict="dropped: not fitted (the ion is fitted already under another name)"),
               Candidate(trial.Change("add", "C2H6NO+"), 60.04, 9.0, verdict="dropped: not separable from Acetone_59"),
               Candidate(trial.Change("add", "C3H5+"), 41.04, 2.0, verdict="dropped: with it X became doubtful"),
               Candidate(trial.Change("add", "C3H6+"), 42.04, 2.0, verdict="dropped: too little signal at its unit mass to show"),
               Candidate(trial.Change("add", "C3H7+"), 43.04, 2.0, verdict="dropped when the whole file was processed: the fit of its unit mass is no better with it (1 %)")]
    left = ((29.024, 630.0, "no row of the table and no ion of the library at this mass"), (33.01, 57.0, "in the wing of a much larger peak"),
            (61.0, 3.0, "tried and not kept: add X+"), (62.0, 2.0, "tried and not kept: add Y+"))
    changed = extend.replace(proposal, candidates=tuple(kept + dropped), left=left)
    text = html.unescape(write_proposal_report(tmp_path / "report.html", changed).read_text(encoding="utf-8"))
    assert "1 of the 3 proposed peaks" in text and f"{name} or C6H6N+ or C3H10NO2+" in text
    assert "C6H6N+ (-137 ppm), C3H10NO2+ (+93 ppm)" in text
    assert "5 candidates were tried and are not proposed." in text and "not separable from Acetone_59" in text
    assert "4 places of left-over signal (692 cps) have no candidate" in text
    assert text.index("no row of the table and no ion of the library") < text.index("in the wing of a much larger peak")  # by signal
    assert "<td>tried and not kept</td><td class=n>2</td><td class=n>5</td>" in (tmp_path / "report.html").read_text(encoding="utf-8")
    kinds = [reason_class(c.verdict) for c in dropped]
    assert kinds[0].startswith("not fitted") and kinds[1].startswith("remark of the review") and kinds[2] == "made a neighbour doubtful"
    assert kinds[3].startswith("too little signal") and kinds[4] == "fit of its unit mass no better with it"


def test_a_report_without_a_library_or_without_peaks_says_so(found, tmp_path):
    done, _ = found
    proposal = done.proposals[0]
    bare = extend.replace(proposal, candidates=tuple(extend.replace(c, alike=None) for c in proposal.candidates), left=())
    text = html.unescape(write_proposal_report(tmp_path / "bare.html", bare).read_text(encoding="utf-8"))
    assert "No ion library was looked up" in text and "No left-over signal without a candidate." in text
    nothing = extend.replace(proposal, candidates=(), after=proposal.before)
    text = html.unescape(write_proposal_report(tmp_path / "nothing.html", nothing).read_text(encoding="utf-8"))
    assert "No peak is proposed." in text and "<h2>The proposed peaks</h2><p>None.</p>" in text
    strict = Result.open(proposal.after.path)
    strict.checks = [dict(step="Peak fit", question="How much?", result="9 %", limit="5 %", passed=False)]
    text = html.unescape(write_proposal_report(tmp_path / "strict.html", extend.replace(proposal, after=strict)).read_text(encoding="utf-8"))
    assert "<td>Peak fit</td><td>How much?</td><td>9 %</td><td>5 %</td>" in text
    assert np.isfinite(proposal.kept[0].fitted_cps)
