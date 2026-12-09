"""Mutation run: would the tests notice a bug here?

Each "mutant" is the code with one small change (a < turned into <=, a + into -, a number
changed, an "and" into "or"). The tests are run against it. If they fail, the mutant is killed:
the tests would have caught that bug. If they pass, it survived: a line whose result no test
checks. The list of survivors is the list of tests still to write.

    python -X utf8 tests/mutation/run_mutations.py --hours 8   # overnight; stops by itself
    python -X utf8 tests/mutation/run_mutations.py --limit 60  # a sample of 60 mutants
    python -X utf8 tests/mutation/run_mutations.py --only history --hours 1   # one file
    python -X utf8 tests/mutation/run_mutations.py --report    # what was found so far

Nothing in the repository is changed: the run works on copies in the temp folder, made when it
starts (the code may be edited meanwhile; results then describe the code as it was). It can be
stopped at any time (Ctrl+C) and started again; it continues where it was. Three mutants are
tested at a time (--workers), and Windows is kept from going to sleep while the run is going.
Results are appended to runs/mutation/results.jsonl, the summary is written to
runs/mutation/report.md (the folder runs/ is not part of the repository). Mutants are tried in
a fixed random order, so a run that was stopped early is still a fair sample of the code.

Not every survivor is a missing test: some changes do not alter any result (a search window
that is one bin wider, a starting value of an iteration). Those are read and left.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "mutation"
RESULTS = OUT / "results.jsonl"

# the code the numbers of a result file come from (not: report figures, command line)
TARGETS = [
    "src/fairtof/masscal.py", "src/fairtof/baseline.py", "src/fairtof/peakshape.py", "src/fairtof/fit.py",
    "src/fairtof/peaklist.py", "src/fairtof/process.py", "src/fairtof/config.py", "src/fairtof/evaluation.py",
    "src/fairtof/diagnostics.py", "src/fairtof/export.py", "src/fairtof/io/tofdaq.py",
    "src/fairtof/results.py", "src/fairtof/history.py", "src/fairtof/trial.py", "src/fairtof/identity.py",
]
# fast tests first: most mutants are killed within seconds and the run stops at the first failure
TESTS = [
    "tests/test_peaklist.py", "tests/test_masscal_synthetic.py", "tests/test_baseline.py", "tests/test_tofdaq.py",
    "tests/test_mutation_survivors.py", "tests/test_properties.py", "tests/test_edge_cases.py", "tests/test_regression_pins.py",
    "tests/test_calibrant_selection.py", "tests/test_masscal_fit.py", "tests/test_diagnostics.py", "tests/test_cli.py",
    "tests/test_peakshape.py", "tests/test_evaluation.py", "tests/test_fit.py",
    "tests/test_history.py", "tests/test_results.py", "tests/test_rare_paths.py", "tests/test_trial.py",
    "tests/test_peaklist_formulas.py", "tests/test_identity.py", "tests/test_limit_settings.py", "tests/test_delivery.py",
    "tests/test_source_ions.py", "tests/test_follow.py", "tests/test_beside_source.py", "tests/test_isotope_flank.py", "tests/test_echo.py", "tests/test_not_trusted.py", "tests/test_overview.py",
]

CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def _sites(tree: ast.AST) -> list[tuple[int, str]]:
    """Every place that can be changed, as (index in ast.walk order, kind)."""
    skip: set[int] = set()
    for node in ast.walk(tree):                         # leave out text: docstrings, messages, logs
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skip.update(id(n) for n in ast.walk(node))
        if isinstance(node, (ast.JoinedStr, ast.Raise, ast.Assert)):
            skip.update(id(n) for n in ast.walk(node))
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                "log_fn", "print", "log", "warn", "debug", "info"):
            skip.update(id(n) for n in ast.walk(node))
    out = []
    for i, node in enumerate(ast.walk(tree)):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP:
            out.append((i, "compare"))
        elif isinstance(node, ast.BinOp) and type(node.op) in BIN:
            out.append((i, "arithmetic"))
        elif isinstance(node, ast.BoolOp) and type(node.op) in BOOL:
            out.append((i, "and/or"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            out.append((i, "number"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append((i, "not"))
    return out


def _mutate(source: str, index: int) -> tuple[str, int, str]:
    """The source with the node at `index` changed; also its line and a description."""
    tree = ast.parse(source)
    node = list(ast.walk(tree))[index]
    before = ast.unparse(node)
    if isinstance(node, ast.Compare):
        node.ops[0] = CMP[type(node.ops[0])]()
    elif isinstance(node, ast.BinOp):
        node.op = BIN[type(node.op)]()
    elif isinstance(node, ast.BoolOp):
        node.op = BOOL[type(node.op)]()
    elif isinstance(node, ast.Constant):
        v = node.value
        node.value = (v + 1) if isinstance(v, int) else (v * 2.0 if v != 0 else 1.0)
    elif isinstance(node, ast.UnaryOp):
        node.op = ast.UAdd()                            # "not x" -> "+x": the condition is not negated
        return ast.unparse(tree), node.lineno, f"{before}  ->  {ast.unparse(node.operand)}"
    return ast.unparse(tree), node.lineno, f"{before}  ->  {ast.unparse(node)}"


def _copy_repo() -> Path:
    work = Path(tempfile.mkdtemp(prefix="fairtof_mut_"))
    for name in ("src", "tests", "examples", "scripts"):  # scripts: one test starts the viewer script
        shutil.copytree(REPO / name, work / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "mutation", "*.egg-info"))
    shutil.copy(REPO / "pyproject.toml", work / "pyproject.toml")
    shutil.copy(REPO / "README.md", work / "README.md")
    return work


def _kill_tree(pid: int) -> None:
    """The test run and the worker processes it started (a plain kill leaves the workers)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, 9)


def _run_tests(work: Path, timeout: float) -> tuple[str, float]:
    # the copy's src folder comes first on the path, before an installed fairtof
    env = dict(os.environ, PYTHONPATH=str(work / "src"), MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               FAIRTOF_UPDATE_PINS="0")
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *TESTS],
                            cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while proc.poll() is None:                          # by the clock, so that it also ends after a sleep
        if time.time() - t0 > timeout:
            _kill_tree(proc.pid)
            return "timeout", time.time() - t0          # an endless loop: counted as noticed
        time.sleep(1.0)
    return ("survived" if proc.returncode == 0 else "killed"), time.time() - t0


def _stay_awake(on: bool) -> None:
    """Windows: no sleep while the run is going (the screen may still switch off)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def _done() -> dict[str, dict]:
    if not RESULTS.is_file():
        return {}
    return {(d := json.loads(line))["id"]: d for line in RESULTS.read_text(encoding="utf-8").splitlines() if line}


def report() -> None:
    done = list(_done().values())
    if not done:
        print("no results yet")
        return
    head = ["# Mutation run", "",
            f"{len(done)} mutants tried. Killed: the tests failed, as they should (a run that no longer "
            "ends counts as killed). Survived: no test noticed.", "",
            "| File | tried | killed | survived | killed % |", "|---|---|---|---|---|"]
    for f in sorted({d["file"] for d in done}):
        sub = [d for d in done if d["file"] == f]
        s = sum(d["state"] == "survived" for d in sub)
        head.append(f"| {f} | {len(sub)} | {len(sub) - s} | {s} | {100 * (len(sub) - s) / len(sub):.0f} |")
    s = sum(d["state"] == "survived" for d in done)
    head.append(f"| **all** | {len(done)} | {len(done) - s} | {s} | {100 * (len(done) - s) / len(done):.0f} |")
    tail = ["", "## Survivors (a change here went unnoticed)", ""]
    for d in sorted((d for d in done if d["state"] == "survived"), key=lambda d: (d["file"], d["line"])):
        tail.append(f"- `{d['file']}:{d['line']}` ({d['kind']}): `{d['change']}`")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(head + tail) + "\n", encoding="utf-8")
    print("\n".join(head))
    print(f"\n{s} survivors listed in {OUT / 'report.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=8.0, help="stop after this many hours (default 8)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many mutants (0 = no limit)")
    ap.add_argument("--workers", type=int, default=3, help="mutants tested at the same time (default 3)")
    ap.add_argument("--only", default="", help="only files whose path contains this text, e.g. history")
    ap.add_argument("--report", action="store_true", help="only write and print the summary")
    a = ap.parse_args()
    if a.report:
        report()
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    _stay_awake(True)
    works = [_copy_repo() for _ in range(max(1, a.workers))]
    print(f"working copies: {len(works)}", flush=True)
    try:
        state, base = _run_tests(works[0], timeout=3600)
        if state != "survived":
            print("the tests do not pass on the unchanged code: fix that first")
            return 1
        timeout = max(180.0, 3.0 * base * len(works) ** 0.5)
        print(f"unchanged code: tests pass in {base:.0f} s; a mutant gets {timeout:.0f} s", flush=True)

        # The source as it is now: the run works on this snapshot, so the code may be edited while it runs.
        sources = {f: (REPO / f).read_text(encoding="utf-8") for f in TARGETS}
        todo = []
        for f in TARGETS:
            todo += [(f, i, kind) for i, kind in _sites(ast.parse(sources[f]))]
        random.Random(20261203).shuffle(todo)
        done = _done()
        print(f"{len(todo)} mutants in {len(TARGETS)} files, {len(done)} already tried", flush=True)
        stop_at = time.time() + 3600 * a.hours
        jobs: queue.Queue = queue.Queue()
        for job in [t for t in todo if f"{t[0]}#{t[1]}" not in done and a.only in t[0]][:a.limit or None]:
            jobs.put(job)
        lock, count = threading.Lock(), [0]

        def worker(work: Path) -> None:
            while time.time() < stop_at:
                try:
                    f, i, kind = jobs.get_nowait()
                except queue.Empty:
                    return
                original = sources[f]
                try:
                    mutated, line, change = _mutate(original, i)
                except Exception as exc:                # a node that cannot be written back
                    print(f"skip {f}#{i}: {exc}", flush=True)
                    continue
                (work / f).write_text(mutated, encoding="utf-8")
                try:
                    state, secs = _run_tests(work, timeout)
                finally:
                    (work / f).write_text(original, encoding="utf-8")
                rec = dict(id=f"{f}#{i}", file=f, line=line, kind=kind, change=change, state=state,
                           seconds=round(secs, 1))
                with lock:
                    with RESULTS.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    count[0] += 1
                    print(f"[{count[0]}] {state:8s} {secs:5.0f} s  {f}:{line}  {change[:70]}", flush=True)

        threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in works]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            time.sleep(2.0)
    except KeyboardInterrupt:
        print("stopped; start again to continue")
    finally:
        _stay_awake(False)
        for w in works:
            shutil.rmtree(w, ignore_errors=True)
    report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
