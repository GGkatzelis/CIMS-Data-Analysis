"""What a file provides, in a fixed form: the first screen of the report and the page over many files."""
import html
import re
from urllib.parse import unquote
import csv

import numpy as np
import pytest

from fairtof.cli import main
from fairtof.config import load_config
from fairtof.overview import INFORMATION, STEPS, FileSummary, _step, file_summary, landing_html, write_overview
from fairtof.peaklist import ion_mass, isotope_peaks
from fairtof.process import process_file
from fairtof.results import Result
from test_beside_source import OXYGEN, SETTINGS, STRONG, TABLE


@pytest.fixture(scope="module")
def folder(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("overview")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    peaks = [(ion_mass(ion), 40000.0) for ion in STRONG] + [(OXYGEN, 400000.0), (ion_mass("H2O2+"), 600.0), (ion_mass("H4P+"), 3000.0)]
    peaks += [(mass, ratio * 400000.0) for mass, ratio in isotope_peaks("O2+", 1e-5)]
    write_raw_file(folder / "first.h5", peaks)
    write_raw_file(folder / "second.h5", peaks, start_day=1, seed=1)
    (folder / "settings.toml").write_text(SETTINGS.format(line='source_ions = ["O2+"]', more="[output]\nhistory = false\n"), encoding="utf-8")
    config = load_config(folder / "settings.toml")
    first = process_file(folder / "first.h5", config, folder / "out", report=True)
    second = process_file(folder / "second.h5", config, folder / "out", report=False)
    return folder, first, second


def test_the_summary_of_a_file_has_the_same_form_for_every_file(folder):
    _, first, second = folder
    one, two = file_summary(first.result), file_summary(Result.open(second.result))
    assert isinstance(one, FileSummary) and one.file == "first.h5" and two.file == "second.h5"
    assert one.start < two.start and one.spectra == 10 and one.step == 30.0
    assert len(one.steps) == len(two.steps) == len(STEPS) == 8 and all(passed in (True, False, None, INFORMATION) and result for passed, result in one.steps)
    result = Result.open(first.result)
    assert one.peaks == len(result.names) and one.source == int(result.source_ion.sum()) >= 1 and one.beside == int(result.beside_source.sum()) == 1
    assert one.not_trusted == int(result.not_trusted.sum()) == len(one.marked) and one.not_reported == 0
    mean = np.clip(np.nan_to_num(result.mean_cps), 0.0, None)
    compounds = ~result.source_ion & ~result.beside_source
    assert one.compound_cps == pytest.approx(mean[compounds].sum()) and one.source_cps == pytest.approx(mean[result.source_ion].sum())
    assert one.source_cps > one.compound_cps > 0 and 0.0 <= one.trusted_share <= 1.0
    assert one.trusted_share == pytest.approx(mean[compounds & ~result.not_trusted].sum() / mean[compounds].sum())
    assert [size for _, size, _ in one.marked] == sorted((size for _, size, _ in one.marked), reverse=True)
    assert all(reason and not reason.startswith("not to be trusted") for _, _, reason in one.marked)
    assert one.calibration_ppm < 10.0 and 0.0 <= one.not_reproduced < 0.2 and one.echo == ""
    assert one.delivery == first.delivery and one.for_delivery is (not first.delivery.startswith("not for delivery"))
    assert one.report == "first.fairtof.report.html" and two.report == ""
    outside = [step for step, (passed, _) in zip(STEPS, one.steps) if passed is False]
    assert all(step in one.delivery for step in outside) and (bool(outside) == (one.for_delivery is False))


def test_the_first_screen_says_the_verdict_what_the_file_provides_each_step_and_what_is_marked(folder):
    _, first, _ = folder
    summary = file_summary(first.result)
    page = landing_html(summary)
    assert page.startswith("<section><h2 style='margin-top:4px'>Overview</h2>") and page.endswith("</section>")
    assert summary.delivery[1:40] in page and [page.index(f"<td>{step}</td>") for step in STEPS] == sorted(page.index(f"<td>{step}</td>") for step in STEPS)
    assert f"{summary.peaks}: " in page and "1 beside ions from the ion source (uncertain)" in page and "one every 30 s" in page
    if summary.marked:
        assert "Peaks marked as not to be trusted" in page and summary.marked[0][0] in page
        short = landing_html(summary, named=0)
        assert f"and {len(summary.marked)} more, in the list of peak checks." in short and summary.marked[0][0] + "</td>" not in short
    from dataclasses import replace
    clean = landing_html(replace(summary, marked=(), not_trusted=0, delivery="for delivery: every check within its limit", echo="yes: 17 bins after 8 strong peaks"))
    assert "No peak is marked as not to be trusted." in clean and "class=good" in clean and "echo of strong peaks: 17 bins after 8 strong peaks" in clean
    assert "No delivery mark" in landing_html(replace(summary, delivery=""))
    report = (first.result.parent / "first.fairtof.report.html").read_text(encoding="utf-8")
    assert report.index(">Overview</h2>") < report.index(">All checks</h2>") < report.index("Mass calibration and mass assignment</h2>")
    assert "<details><summary>Table: every check of this file</summary>" in report and page in report


def test_one_page_and_one_table_over_many_files(folder, tmp_path, capsys):
    where, first, second = folder
    report = first.result.with_name(first.result.name.replace(".nc", ".report.html"))
    report.write_text("<html></html>", encoding="utf-8")
    page = write_overview([where / "out"], tmp_path / "campaign.html")
    text = page.read_text(encoding="utf-8")
    link = re.search(r'<a href="([^"]+)">', text).group(1)               # the overview lies in another folder than the reports
    assert (tmp_path / unquote(link)).resolve() == report.resolve() and not link.startswith("file:")
    assert "<h1>Overview of 2 processed files</h1>" in text and text.index("first.h5") < text.index("second.h5")
    assert f'<a href="{link}">first.h5</a>' in text and link.endswith("first.fairtof.report.html") and "<td>second.h5</td>" in text
    good = sum(1 for done in (first, second) if not done.delivery.startswith("not for delivery"))
    assert f"{good} of 2 files are for delivery." in text and all((f"<th>{step}</th>" in text) != (step in text.split("without a column: ")[-1].split(".</p>")[0].split(", ")) for step in STEPS)   # a column, or named as never tested
    one = file_summary(first.result)
    assert one.start[:16].replace("T", " ") + "</td>" in text and "table class=files" in text
    if one.marked:
        assert "<h2>Peaks marked as not to be trusted</h2>" in text and one.marked[0][0] in text
        assert "<th>Why</th>" in text and html.escape(one.marked[0][2]) in text        # the reason stands beside the peak
        assert "Their values are in the result files unchanged" in text and "<li>" in text  # and what the mark and each kind of reason mean
    with open(tmp_path / "campaign.csv", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["file"] for row in rows] == ["first.h5", "second.h5"] and rows[0]["peaks"] == str(one.peaks)
    assert rows[0]["for_delivery"] == ("yes" if one.for_delivery else "no") and rows[0]["delivery"] == one.delivery
    assert {rows[0][step.lower().replace(" ", "_")] for step in STEPS} <= {"within", "outside", "not tested", "for information"}
    assert rows[0]["peaks_not_trusted"] == "; ".join(name for name, _, _ in one.marked) and float(rows[0]["trusted_share"]) == pytest.approx(one.trusted_share, abs=1e-4)
    single = write_overview([second.result], tmp_path / "one.html").read_text(encoding="utf-8")
    assert "Overview of 1 processed files" in single and "first.h5" not in single
    assert main(["overview", str(where / "out"), "-o", str(tmp_path / "by_command.html")]) == 0
    assert "overview written:" in capsys.readouterr().out and (tmp_path / "by_command.csv").is_file()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no result file"):
        write_overview([tmp_path / "empty"], tmp_path / "none.html")


def test_a_step_without_a_limit_is_for_information_and_not_called_not_tested(folder, tmp_path):
    def check(step, result, limit, passed):
        return {"step": step, "result": result, "limit": limit, "passed": passed}
    told = [check("Formulas", "3 cannot and are not reported", "for information", True)]
    assert _step(told, "Formulas") == (INFORMATION, "3 cannot and are not reported")
    assert _step(told, "Baseline") == (None, "not tested")                                        # no check at all
    assert _step([check("Formulas", "could not be tested", "for information", None)], "Formulas") == (None, "could not be tested")
    mixed = told + [check("Formulas", "could not be tested", "below 1", None)]                   # a limit that could not be tested stays not tested
    assert _step(mixed, "Formulas")[0] is None
    assert _step(told + [check("Formulas", "0.5", "below 1", True)], "Formulas") == (True, "0.5")
    assert _step(told + [check("Formulas", "2", "below 1", False)], "Formulas") == (False, "2")
    where, first, _ = folder
    summary = file_summary(first.result)
    formulas = summary.steps[STEPS.index("Formulas")]
    assert formulas == (INFORMATION, "yes")                                                       # the real file: looked at, every formula can exist
    row = landing_html(summary).split("<td>Formulas</td>")[1].split("</tr>")[0]
    assert "for information (no limit)" in row and "not tested" not in row
    text = write_overview([where / "out"], tmp_path / "all.html").read_text(encoding="utf-8")
    assert "<th>Formulas</th>" in text and "i for information" in text and 'title="yes">i</span>' in text
    with open(tmp_path / "all.csv", newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["formulas"] == "for information"
