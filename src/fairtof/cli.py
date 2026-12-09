"""Command line: ``fairtof process SETTINGS RAW_FILE...``, ``fairtof peaks SETTINGS``, ``fairtof extend RESULT``, ``fairtof run``, ``fairtof view``."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import fairtof
from fairtof.config import load_config
from fairtof.process import load_peak_list, process_file, result_path


def _raw_files(patterns):
    """Expand wildcards ourselves (the Windows command prompt does not) and keep the order given."""
    files = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        files.extend(Path(match) for match in matches)
    return files


def _process(arguments):
    config = load_config(arguments.settings)
    files = _raw_files(arguments.raw)
    if not files:
        print("no raw files match", file=sys.stderr)
        return 2
    failed = 0
    for raw_path in files:
        target = result_path(raw_path, config, arguments.output)
        if arguments.skip_existing and target.exists():
            print(f"{raw_path.name}: result exists, skipped")
            continue
        try:
            done = process_file(raw_path, config, arguments.output, True if arguments.report else None)
        except Exception as problem:  # one bad file must not stop an unattended run
            failed += 1
            print(f"{raw_path.name}: FAILED: {type(problem).__name__}: {problem}", file=sys.stderr)
            continue
        print(f"{raw_path.name}: {done.n_spectra} spectra of {done.time_resolution:.3g} s, {done.n_peaks} peaks, {done.seconds:.0f} s; "
              f"{done.n_calibration_ions} of {done.n_calibration_candidates} calibration ions used, largest residual "
              f"{done.worst_calibration_ppm:.1f} ppm; {done.n_doubtful} doubtful peaks, "
              f"{done.n_unexplained} places with unexplained signal -> {done.result}")
        print(f"  {done.delivery}")
        for check in done.checks:
            if check.passed is False:
                print(f"  look at: {check.step}: {check.question} {check.result} (limit {check.limit})")
    return 1 if failed else 0


def _peaks(arguments):
    config = load_config(arguments.settings)
    peaks = load_peak_list(config)
    print(f"{len(peaks)} peaks from {config.peak_table.name} and the settings; {len(peaks.unused)} table rows switched off")
    for note in peaks.notes:
        print(f"  note: {note}")
    if arguments.list:
        for peak in peaks.peaks:
            print(f"  {peak.mass:10.5f}  {peak.formula:20s} {peak.name}")
    return 0


def _view(arguments):
    from fairtof.viewer import main as view

    if arguments.result is not None and not Path(arguments.result).is_file():
        raise ValueError(f"no such result file: {arguments.result}")
    return view(arguments.result)


def _overview(arguments):
    from fairtof.overview import write_overview

    page = write_overview(arguments.results, arguments.output)
    print(f"overview written: {page} (and {page.with_suffix('.csv').name})")
    return 0


def _run(arguments):
    from fairtof.viewer import start_run

    if arguments.settings is not None:
        load_config(arguments.settings)  # a settings file that is not in order is said here, not in a window
    return start_run(arguments.settings, _raw_files(arguments.raw))


def _extend(arguments):
    from fairtof.extend import ACROSS_NAME, ACROSS_REPORT_NAME, PROPOSAL_NAME, REPORT_NAME, propose, propose_across
    from fairtof.trial import _not_reproduced

    for path in arguments.result:
        if not Path(path).is_file():
            raise ValueError(f"no such result file: {path}")
    if len(arguments.result) > 1:
        if arguments.settings or arguments.raw:
            raise ValueError("--settings and --raw can be given for one result file only")
        found = propose_across(arguments.result, arguments.output, whole_file=arguments.whole_file)
        for before, after in found.results:
            print(f"{before.path.name} with the stable peaks: peaks {len(before.names)} -> {len(after.names)}; unexplained signal "
                  f"{sum(u['cps'] for u in before.unexplained):.0f} -> {sum(u['cps'] for u in after.unexplained):.0f} cps; "
                  f"not reproduced {_not_reproduced(before) * 100:.2f} -> {_not_reproduced(after) * 100:.2f} %")
        if found.note:
            print(found.note)
        print(f"every peak with the files it is proposed from: {found.folder / ACROSS_NAME}")
        print(f"report, problems first: {found.folder / ACROSS_REPORT_NAME}")
        print("The peak tables themselves are unchanged.")
        return 0
    done = propose(arguments.result[0], arguments.output, None, arguments.settings, arguments.raw, whole_file=arguments.whole_file)
    limits = done.limits
    print(f"limits (settings, section [extend]): min_gain {limits.min_gain:g}, wing_ratio {limits.wing_ratio:g}, "
          f"wing_reach {limits.wing_reach:g}, max_rounds {limits.max_rounds}")
    kept, dropped = len(done.kept), len(done.candidates) - len(done.kept)
    print(f"{kept} peaks proposed, {dropped} tried and not proposed, {len(done.left)} places of left-over signal without a candidate")
    if kept:
        print(f"peaks: {len(done.before.names)} -> {len(done.after.names)}; unexplained signal: "
              f"{sum(u['cps'] for u in done.before.unexplained):.0f} -> {sum(u['cps'] for u in done.after.unexplained):.0f} cps; "
              f"not reproduced: {_not_reproduced(done.before) * 100:.2f} -> {_not_reproduced(done.after) * 100:.2f} %")
        if any(c.alike is not None for c in done.kept):
            unsure = sum(1 for c in done.kept if c.alike)
            print(f"identity: {kept - unsure} are the only ion of the library within one peak width; {unsure} are ambiguous "
                  f"(another library ion lies within one peak width; see the column 'identity')")
        print(f"proposed table: {done.table}")
        print(f"file processed with it: {done.result}")
    print(f"every candidate with its verdict: {done.folder / PROPOSAL_NAME}")
    print(f"report, problems first: {done.folder / REPORT_NAME}")
    print("The peak table itself is unchanged.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fairtof", description="Process time-of-flight mass spectra to counts per second.")
    parser.add_argument("--version", action="version", version=f"fairtof {fairtof.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    process = commands.add_parser("process", help="process raw files as set out in a settings file")
    process.add_argument("settings", help="settings file (TOML)")
    process.add_argument("raw", nargs="+", help="raw files; wildcards allowed")
    process.add_argument("-o", "--output", help="folder for the results (default: from the settings, else next to each raw file)")
    process.add_argument("--skip-existing", action="store_true", help="leave out raw files whose result file exists")
    process.add_argument("--report", action="store_true", help="also write a quality report with figures (needs matplotlib)")
    process.set_defaults(run=_process)

    peaks = commands.add_parser("peaks", help="show the peak list a settings file leads to, with notes on the table")
    peaks.add_argument("settings", help="settings file (TOML)")
    peaks.add_argument("--list", action="store_true", help="also print every peak")
    peaks.set_defaults(run=_peaks)

    view = commands.add_parser("view", help="look through a processed file in a window (needs PyQt6 and matplotlib)")
    view.add_argument("result", nargs="?", help="result file (.fairtof.nc); without it the window opens empty")
    view.set_defaults(run=_view)

    run = commands.add_parser("run", help="open a window that shows the settings and every limit, to agree with or to change, "
                                          "and then processes raw files (needs PyQt6 and matplotlib)")
    run.add_argument("settings", nargs="?", help="settings file (TOML); without it the window asks")
    run.add_argument("raw", nargs="*", help="raw files; wildcards allowed; more can be added in the window")
    run.set_defaults(run=_run)

    extend = commands.add_parser("extend", help="propose more peaks for the peak list from the signal a processed file left "
                                                  "unexplained; the peak table itself is not changed. The limits that decide "
                                                  "are in the section [extend] of the settings file")
    extend.add_argument("result", nargs="+", help="result file (.fairtof.nc) of the processed file; with several, a proposal is made "
                                                  "from each and the peaks proposed from every file are named as stable")
    extend.add_argument("-o", "--output", help="folder for the proposal (default: a new folder next to the result)")
    extend.add_argument("--whole-file", action="store_true", help="process the whole file in every trial and not only the unit "
                                                                   "masses concerned: several times slower")
    extend.add_argument("--settings", help="settings file of the result, if it is not found near it")
    extend.add_argument("--raw", help="raw file of the result, if it is not found near it")
    extend.set_defaults(run=_extend)

    overview = commands.add_parser("overview", help="write one page over many processed files: which are for delivery, which steps "
                                                      "are outside their limit, which peaks are marked, one row per file")
    overview.add_argument("results", nargs="+", help="result files (.fairtof.nc) or folders that hold them")
    overview.add_argument("-o", "--output", default="fairtof_overview.html", help="the page to write (default: fairtof_overview.html "
                                                                                  "in the current folder); a table of the same name (.csv) is written beside it")
    overview.set_defaults(run=_overview)

    arguments = parser.parse_args(argv)
    try:
        return arguments.run(arguments)
    except (ValueError, OSError, RuntimeError) as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
