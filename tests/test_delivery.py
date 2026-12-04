"""The mark "not for delivery": a result whose checks are outside their limits says so itself, wherever it is read."""
import os

import pytest

from fairtof.cli import main
from fairtof.config import load_config
from fairtof.evaluation import NOT_FOR_DELIVERY, Check, delivery_status
from fairtof.process import process_file
from fairtof.results import Result


def check(step, passed):
    return Check(step, "question?", "result", "limit", passed)


def test_no_check_outside_its_limit_is_for_delivery():
    assert delivery_status([check("Baseline", True), check("Peak fit", True)]) == "for delivery: no check outside its limit"
    assert delivery_status([]) == "for delivery: no check outside its limit"


def test_what_could_not_be_tested_is_said_and_does_not_hold_back():
    assert delivery_status([check("Baseline", True), check("Isotopes", None)]) == \
        "for delivery: no check outside its limit; 1 could not be tested"


def test_checks_outside_the_limit_are_counted_and_their_steps_named_once():
    status = delivery_status([check("Peak fit", False), check("Baseline", True), check("Peak fit", False), check("Isotopes", False),
                              check("History", None)])
    assert status == "not for delivery: 3 checks outside the limit (Peak fit, Isotopes); 1 could not be tested"
    assert delivery_status([check("Baseline", False)]) == "not for delivery: 1 check outside the limit (Baseline)"
    assert status.startswith(NOT_FOR_DELIVERY)


@pytest.fixture(scope="module")
def strict(result_file, tmp_path_factory):
    """The test file processed with a limit no file can meet."""
    import shutil

    source, folder = result_file.parent.parent, tmp_path_factory.mktemp("strict")
    shutil.copy(source / "table.csv", folder / "table.csv")
    text = (source / "settings.toml").read_text(encoding="utf-8") + "[checks]\ncalibration_ppm = 0.001\n"
    (folder / "settings.toml").write_text(text, encoding="utf-8")
    return folder, source / "2024.01.01-00h00m00s.h5"


def test_the_result_file_carries_the_mark_and_the_run_reports_it(strict, result_file, capsys):
    folder, raw = strict
    done = process_file(raw, load_config(folder / "settings.toml"), folder / "out")
    assert done.delivery.startswith("not for delivery: ") and "Mass calibration" in done.delivery
    assert Result.open(done.result).attributes["delivery"] == done.delivery
    assert done.delivery == delivery_status(done.checks)
    usual = Result.open(result_file)                                    # the same file with the usual limits
    assert usual.attributes["delivery"] == delivery_status(
        [check(c["step"], c["passed"]) for c in usual.checks])
    assert main(["process", str(folder / "settings.toml"), str(raw), "-o", str(folder / "cli")]) == 0
    assert f"  {done.delivery}\n" in capsys.readouterr().out


def test_the_viewer_shows_the_mark_on_the_first_page(strict):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    from fairtof.viewer.window import Viewer

    application = QApplication.instance() or QApplication([])
    folder, raw = strict
    done = process_file(raw, load_config(folder / "settings.toml"), folder / "seen")
    viewer = Viewer(done.result)
    assert f"<b>{done.delivery}</b>" in viewer.file_label.text()
    viewer.close()
    application.processEvents()
