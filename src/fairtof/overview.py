"""What a result file provides, in a fixed form: the first screen of a report, and one page over many files.

`file_summary` reads everything from the result file alone, so the first screen of
the report of a file and its row in the overview of a campaign say the same. The
form is fixed: the same numbers and the same steps in the same order for every
file, also where a step could not be tested.
"""
from __future__ import annotations

import csv
import html
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

from fairtof.results import Result

STEPS = ("Mass calibration", "Mass assignment", "Peak shape", "Peak fit", "Baseline", "Uncertainty", "Isotopes", "Formulas")
MARK = {True: ("within the limit", "good", "&#10003;"), False: ("outside the limit", "look", "&#10007;"), None: ("not tested", "none", "&ndash;")}
INFORMATION = "for information"   # the state of a step whose checks have no limit: they say what was found, and nothing is decided by them
MARK[INFORMATION] = ("for information (no limit)", "none", "i")
TRUST = "not to be trusted: "
STYLE = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;color:#1a1a19;background:#fff;line-height:1.45}
main{max-width:1500px;margin:0 auto;padding:20px 24px 48px} h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:22px 0 6px}
.sub{color:#666;margin:0 0 12px} table{border-collapse:collapse;font-size:13px} th,td{padding:4px 9px;border-bottom:1px solid #e4e4e0;text-align:left;vertical-align:top}
th{font-weight:600;white-space:nowrap} td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap} .wrap{overflow-x:auto}
table.files th{white-space:normal;vertical-align:bottom} table.files th,table.files td{padding:4px 6px} table.files td:first-child{min-width:150px;max-width:230px;overflow-wrap:anywhere}
.good{color:#006c10;font-weight:600} .look{color:#a8430f;font-weight:600} .none{color:#666} a{color:#1a4f8b}
"""


@dataclass(frozen=True)
class FileSummary:
    """What one result file provides.

    file, start, end : name of the raw file and its first and last spectrum (UTC, to the second).
    spectra, step : number of spectra and seconds between them.
    delivery : the delivery mark of the file, as the result file holds it.
    steps : per step of `STEPS`, in that order: (within the limit: True, False, None if not tested, or
        `INFORMATION` if the step was looked at and has no limit; result of its first deciding check, or of
        its first check if none decides).
    peaks : number of fitted peaks.
    source, beside, not_reported, not_trusted : how many of them are ions from the ion source, stand beside
        such ions, have a formula that cannot exist, are marked as not to be trusted.
    compound_cps, source_cps : signal of the compounds (all but the ions from the ion source, the peaks beside
        them and those not reported) and of the ions from the ion source, in ions per second.
    trusted_share : share of the signal of the compounds held by peaks that are not marked.
    calibration_ppm : 95 % of the calibration residuals lie within this.
    not_reproduced : share of the signal at unit masses with listed peaks that the fit does not reproduce
        (unit masses of the ions from the ion source apart; nan if not evaluated).
    marked : the peaks marked as not to be trusted as (name, ions per second, reason), largest first.
    echo : what the file says about an echo ("" if none was found or looked for).
    left_over, left_over_cps : places of left-over signal and their sum (echoes apart).
    report : name of the report beside the result file ("" if there is none).
    """

    file: str
    start: str
    end: str
    spectra: int
    step: float
    delivery: str
    steps: tuple
    peaks: int
    source: int
    beside: int
    not_reported: int
    not_trusted: int
    compound_cps: float
    source_cps: float
    trusted_share: float
    calibration_ppm: float
    not_reproduced: float
    marked: tuple
    echo: str
    left_over: int
    left_over_cps: float
    report: str = ""

    @property
    def for_delivery(self):
        """True if the mark says for delivery, False if it says not, None if the file holds no mark."""
        return None if not self.delivery else not self.delivery.startswith("not for delivery")


def _step(checks, step):
    mine = [c for c in checks if c["step"] == step]
    deciding = [c for c in mine if c["limit"] != "for information"]
    if any(c["passed"] is False for c in deciding):
        return False, next(c["result"] for c in deciding if c["passed"] is False)
    if any(c["passed"] is True for c in deciding):
        return True, deciding[0]["result"]
    told = [c for c in mine if c["passed"] is not None]              # looked at, with no limit: not the same as not tested
    if told and not deciding:
        return INFORMATION, told[0]["result"]
    return None, (mine[0]["result"] if mine else "not tested")


def file_summary(result):
    """Return the `FileSummary` of a result file (a `results.Result` or its path)."""
    result = result if isinstance(result, Result) else Result.open(result)
    mean = np.clip(np.nan_to_num(result.mean_cps), 0.0, None)
    source, beside = result.source_ion, result.beside_source
    out = ~result.reported
    compound = ~source & ~beside & ~out
    total = float(mean[compound].sum())
    marked = sorted(((name, float(size), remark[remark.index(TRUST) + len(TRUST):])
                     for name, size, remark, flag in zip(result.names, mean, result.remarks, result.not_trusted) if flag and TRUST in remark),
                    key=lambda item: -item[1])
    residual = np.abs(np.asarray(result.calibration_residual, dtype=float))
    unit = result.unit_mass
    not_reproduced = float("nan")
    if unit:
        there = unit["listed"].astype(bool) & ~unit["source"] & np.isfinite(unit["share_not_reproduced"]) & (unit["signal"] > 0)
        if there.any():
            not_reproduced = float(np.sum(unit["share_not_reproduced"][there] * unit["signal"][there]) / np.sum(unit["signal"][there]))
    echo = next((c["result"] for c in result.checks if c["step"] == "Echo" and c["result"].startswith("yes")), "")
    rest = [place for place in result.unexplained if not place["suggestions"].startswith("echo of")]
    time = result.time
    report = result.path.with_name(result.path.name.replace(".nc", ".report.html"))
    return FileSummary(
        file=str(result.attributes.get("raw_file", result.path.name)), start=str(time[0])[:19] if len(time) else "", end=str(time[-1])[:19] if len(time) else "",
        spectra=len(time), step=float(np.median(np.diff(time)) / np.timedelta64(1, "s")) if len(time) > 1 else float("nan"),
        delivery=str(result.attributes.get("delivery", "")), steps=tuple(_step(result.checks, step) for step in STEPS),
        peaks=len(result.names), source=int(source.sum()), beside=int(beside.sum()), not_reported=int(out.sum()),
        not_trusted=int(result.not_trusted.sum()), compound_cps=total, source_cps=float(mean[source].sum()),
        trusted_share=float(mean[compound & ~result.not_trusted].sum()) / total if total > 0 else float("nan"),
        calibration_ppm=float(np.nanpercentile(residual, 95)) if np.any(np.isfinite(residual)) else float("nan"),
        not_reproduced=not_reproduced, marked=tuple(marked), echo=echo, left_over=len(rest), left_over_cps=float(sum(place["cps"] for place in rest)),
        report=report.name if report.exists() else "")


def _cell(text, numeric=False):
    return f"<td{' class=n' if numeric else ''}>{text}</td>"


def _table(header, rows, kind=""):
    return (f"<table{' class=' + kind if kind else ''}><thead><tr>" + "".join(f"<th>{html.escape(name)}</th>" for name in header) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(row) + "</tr>" for row in rows) + "</tbody></table>")


def _percent(value, digits=1):
    return f"{100 * value:.{digits}f} %" if np.isfinite(value) else "not known"


def landing_html(summary, named=10):
    """Return the first screen of a report as HTML (one section): verdict, what the file provides, each step, what needs attention."""
    s, text = summary, html.escape
    verdict = {True: "good", False: "look", None: "none"}[s.for_delivery]
    parts = [f"<section><h2 style='margin-top:4px'>Overview</h2><p class={verdict} style='font-size:16px;margin:4px 0 10px'>"
             f"{text(s.delivery[:1].upper() + s.delivery[1:]) if s.delivery else 'No delivery mark: the file was not evaluated'}</p>"]
    trusted = s.peaks - s.source - s.beside - s.not_reported - s.not_trusted
    parts.append("<div class=wrap>" + _table(["What this file provides", ""], [
        [_cell("Time (UTC)"), _cell(f"{text(s.start)} to {text(s.end)}; {s.spectra} spectra, one every {s.step:g} s")],
        [_cell("Peaks fitted"), _cell(f"{s.peaks}: {trusted} compounds without a mark, {s.not_trusted} marked as not to be trusted, "
                                      f"{s.beside} beside ions from the ion source (uncertain), {s.source} ions from the ion source, "
                                      f"{s.not_reported} not reported (formula cannot exist)")],
        [_cell("Signal"), _cell(f"compounds {s.compound_cps:.4g} ions per second, of which {_percent(s.trusted_share)} in peaks without a mark; "
                                f"ions from the ion source {s.source_cps:.4g} ions per second")],
        [_cell("Left-over signal"), _cell(f"{s.left_over} places, {s.left_over_cps:.4g} ions per second in total" + (
            f"; echo of strong peaks: {text(s.echo[5:])}" if s.echo else ""))]]) + "</div>")
    rows = []
    for step, (passed, result) in zip(STEPS, s.steps):
        word, style, sign = MARK[passed]
        rows.append([_cell(f"<span class={style}>{sign}</span>"), _cell(text(step)), _cell(text(result)), _cell(f"<span class={style}>{word}</span>")])
    parts.append("<h3 style='font-size:14px;margin:14px 0 4px'>The steps</h3><div class=wrap>" + _table(["", "Step", "Result", ""], rows) + "</div>")
    if s.marked:
        rows = [[_cell(text(name)), _cell(f"{size:.3g}", True), _cell(text(reason))] for name, size, reason in s.marked[:named]]
        more = f"<p class=sub>and {len(s.marked) - named} more, in the list of peak checks.</p>" if len(s.marked) > named else ""
        parts.append("<h3 style='font-size:14px;margin:14px 0 4px'>Peaks marked as not to be trusted</h3><div class=wrap>"
                     + _table(["Peak", "ions per second", "Why"], rows) + "</div>" + more)
    else:
        parts.append("<p>No peak is marked as not to be trusted.</p>")
    return "".join(parts) + "</section>"


MEANING = (
    ("echo of", "Echo: a small peak follows every strong peak at one fixed delay in flight time, the same number of bins at every mass. "
                "That is left-over signal of the detection, not an ion. A listed peak at such a place, that is small beside the strong peak "
                "and follows it in time, holds this echo and not its own ion."),
    ("from the mass of its formula", "Position: the peak stands free of its neighbours, so its position is measured, and it lies further from "
                                     "the mass of its formula than the mass calibration allows. There is signal, but of another ion than the formula says."),
    ("isotope peak", "Isotope peak: an ion of this formula must show an isotope peak of known size one mass higher. Less signal is found there than "
                     "the formula needs, beyond the uncertainty, so at least part of the peak belongs to another ion."),
)


def _reasons(found):
    """The reasons a peak was marked for over the files in words: one per kind of reason, with the number of files where the kinds differ."""
    kinds = {}
    for reason, count in found.most_common():                            # the same words with other numbers are one kind
        first, files = kinds.get(re.sub(r"[-+]?\d+(\.\d+)?", "#", reason), (reason, 0))
        kinds[re.sub(r"[-+]?\d+(\.\d+)?", "#", reason)] = (first, files + count)
    words = [reason + (f" (in {files} files)" if len(kinds) > 1 else "") for reason, files in kinds.values()]
    return "; or ".join(words)


def _link(report, folder):
    """The way from the folder of the overview to a report: relative where there is one, so that both can be moved together."""
    try:
        return quote(Path(os.path.relpath(report.resolve(), folder.resolve())).as_posix())
    except ValueError:                                                   # on another drive: no relative way
        return report.resolve().as_uri()


def _result_files(sources):
    found = []
    for source in sources:
        source = Path(source)
        found += sorted(source.glob("*.fairtof.nc")) if source.is_dir() else [source]
    if not found:
        raise ValueError("no result file (*.fairtof.nc) was found")
    return found


def write_overview(sources, target):
    """Write one page over many result files, and the same as a table (.csv beside it); return the path of the page.

    ``sources`` are result files or folders that hold them. Each file is one row, by
    its start time, with the same numbers as the first screen of its report and a
    link to that report if it lies beside the result file. Above the rows: how many
    files are for delivery, which steps are outside their limit how often, and which
    peaks are marked as not to be trusted in how many files.
    """
    target = Path(target)
    found = sorted(((file_summary(path), Path(path).parent) for path in _result_files(sources)), key=lambda item: (item[0].start, item[0].file))
    summaries = [summary for summary, _ in found]
    links = [_link(folder / summary.report, target.parent) if summary.report else "" for summary, folder in found]
    n = len(summaries)
    good = sum(1 for s in summaries if s.for_delivery)
    outside = Counter(step for s in summaries for step, (passed, _) in zip(STEPS, s.steps) if passed is False)
    marked = Counter(name for s in summaries for name, _, _ in s.marked)
    size = {name: float(np.mean([cps for s in summaries for other, cps, _ in s.marked if other == name])) for name in marked}
    share = {name: float(np.mean([cps / s.compound_cps for s in summaries for other, cps, _ in s.marked if other == name and s.compound_cps > 0] or [np.nan]))
             for name in marked}
    reasons = {name: Counter(reason for s in summaries for other, _, reason in s.marked if other == name) for name in marked}
    compounds = np.array([s.compound_cps for s in summaries])
    shares = np.array([s.trusted_share for s in summaries])
    text = html.escape
    out = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>Overview of {n} files</title><style>{STYLE}</style></head><body><main>",
           f"<h1>Overview of {n} processed files</h1><p class=sub>{text(summaries[0].start)} to {text(summaries[-1].end)} UTC</p>",
           f"<p><span class={'good' if good == n else 'look'}>{good} of {n} files are for delivery.</span> "
           + ("Steps outside their limit: " + ", ".join(f"{text(step)} in {count}" for step, count in outside.most_common()) + ". "
              if outside else "No step is outside its limit in any file. ")
           + (f"In peaks without a mark: {_percent(np.nanmin(shares))} to {_percent(np.nanmax(shares))} of the signal of the compounds "
              f"({np.min(compounds):.4g} to {np.max(compounds):.4g} ions per second)." if n and np.any(np.isfinite(shares)) else "") + "</p>"]
    if marked:
        rows = [[_cell(text(name)), _cell(f"{count} of {n}", True), _cell(f"{size[name]:.3g}", True), _cell(_percent(share[name], 2) if not share[name] < 5e-5 else "below 0.01 %", True),
                 _cell(text(_reasons(reasons[name])))] for name, count in marked.most_common(20)]
        kinds = [words for key, words in MEANING if any(key in reason for found in reasons.values() for reason in found)]
        out.append("<h2>Peaks marked as not to be trusted</h2>"
                   "<p>A check speaks against these peaks being the ion of their formula. Their values are in the result files unchanged, "
                   "with the mark and its reason beside them, so that whoever uses the data can leave them out. "
                   "A file stays for delivery while the marked peaks hold little of the signal of the compounds "
                   "(the limit is in the settings and in the checks of each report).</p><div class=wrap>"
                   + _table(["Peak", "files", "ions per second where marked", "of the signal of the compounds", "Why"], rows)
                   + "</div><p class=sub>The numbers in the reasons are those of most files; they differ a little from file to file."
                   + (f" And {len(marked) - 20} more peaks." if len(marked) > 20 else "") + "</p>"
                   + ("<ul>" + "".join(f"<li>{text(words)}</li>" for words in kinds) + "</ul>" if kinds else ""))
    shown = [k for k in range(len(STEPS)) if any(s.steps[k][0] is not None for s in summaries)]   # a step no file tested needs no column
    never = [step for k, step in enumerate(STEPS) if k not in shown]
    header = ["File", "Start (UTC)", "Spectra", "For delivery"] + [STEPS[k] for k in shown] + [
        "Peaks", "Marked", "Signal without a mark", "Compounds (ions/s)", "Ion source (ions/s)", "Calibration (ppm, 95 %)", "Not reproduced", "Left over (ions/s)"]
    rows = []
    for s, link in zip(summaries, links):
        name = f'<a href="{text(link)}">{text(s.file)}</a>' if link else text(s.file)
        word, style, sign = MARK[s.for_delivery]
        steps = [_cell(f'<span class={MARK[passed][1]} title="{text(result)}">{MARK[passed][2]}</span>') for passed, result in (s.steps[k] for k in shown)]
        rows.append([_cell(name), _cell(text(s.start[:16].replace("T", " ")), True), _cell(str(s.spectra), True), _cell(f'<span class={style} title="{text(s.delivery)}">{sign}</span>')]
                    + steps + [_cell(str(s.peaks), True), _cell(str(s.not_trusted), True), _cell(_percent(s.trusted_share), True),
                               _cell(f"{s.compound_cps:.4g}", True), _cell(f"{s.source_cps:.4g}", True), _cell(f"{s.calibration_ppm:.1f}", True),
                               _cell(_percent(s.not_reproduced), True), _cell(f"{s.left_over_cps:.4g}", True)])
    out.append("<h2>The files</h2><p class=sub>&#10003; within the limit, &#10007; outside, &ndash; not tested, i for information (a step without a limit); the result of a step shows "
               "when the pointer rests on its mark."
               + (f" Not tested in any file, and so without a column: {text(', '.join(never))}." if never else "")
               + "</p><div class=wrap>" + _table(header, rows, "files") + "</div></main></body></html>")
    target.write_text("".join(out), encoding="utf-8")
    with open(target.with_suffix(".csv"), "w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(["file", "start", "end", "spectra", "seconds_per_spectrum", "for_delivery", "delivery"]
                       + [step.lower().replace(" ", "_") for step in STEPS]
                       + ["peaks", "source_ions", "beside_source_ions", "not_reported", "not_trusted", "trusted_share", "compound_cps", "source_cps",
                          "calibration_ppm_95", "share_not_reproduced", "left_over_places", "left_over_cps", "peaks_not_trusted"])
        for s in summaries:
            table.writerow([s.file, s.start, s.end, s.spectra, f"{s.step:g}", {True: "yes", False: "no", None: ""}[s.for_delivery], s.delivery]
                           + [{True: "within", False: "outside", None: "not tested", INFORMATION: INFORMATION}[passed] for passed, _ in s.steps]
                           + [s.peaks, s.source, s.beside, s.not_reported, s.not_trusted, f"{s.trusted_share:.4f}", f"{s.compound_cps:.4g}",
                              f"{s.source_cps:.4g}", f"{s.calibration_ppm:.2f}", f"{s.not_reproduced:.4f}", s.left_over, f"{s.left_over_cps:.4g}",
                              "; ".join(name for name, _, _ in s.marked)])
    return target
