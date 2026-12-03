"""Pinned numbers: the results of a complete run must not move unnoticed.

A raw file of 15 synthetic spectra is written from a fixed seed: reagent and standard ions, a
pair of overlapping peaks, an ion with its 13C peak listed, a listed ion that is absent, one
that sits 30 ppm from its mass and an unlisted peak. It is processed with the settings below
(fitted exponent, calibration ions chosen from the peak list), and every number of the result
file is compared with tests/reference/synthetic_run_pins.json, together with the outcome of the
checks. The other tests say whether single steps are right; this one says whether anything at
all changed, also where no test looks.

A failure means a change altered what the software returns. If that was intended (and only
then), write the new numbers and commit the file together with the change, saying why in the
commit:

    FAIRTOF_UPDATE_PINS=1 python -m pytest tests/test_regression_pins.py

Tolerances are far above the differences between machines and numerical libraries (the same
machine reproduces the numbers exactly) and far below any change of the method.
"""
import json
import os
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from fairtof.config import load_config
from fairtof.peaklist import ion_mass
from fairtof.process import process_file

PINS = Path(__file__).parent / "reference" / "synthetic_run_pins.json"
UPDATE = os.environ.get("FAIRTOF_UPDATE_PINS") == "1"
RTOL = 1e-6              # relative, on every number
ATOL = 1e-6              # times the largest value of the variable: for numbers that are zero but for rounding
PPM_ATOL = 1e-3          # ppm, for the variables that are a distance from the mass axis: a difference of two nearly
                         # equal numbers, where the last digits depend on the machine (seen: 1e-5 ppm on GitHub)
IN_PPM = ("calibration_residual", "calibration_candidate_offset", "calibration_leave_one_out", "peak_mass_error")
LOOSE = {"calibration_p1": 1e-5, "calibration_p2": 1e-5, "calibration_p3": 1e-5}  # three numbers that can make up for each other
FULL = 400               # variables up to this size are stored value by value, larger ones as a summary

TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Methanol_33;CH5O+;33.033491;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
1;Benzene_79;C6H7+;79.054227;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Toluene_13C_94;[13C]C6H9+;94.073232;0;0;1;M;N;1;1;none
1;Cresol_109;C7H9O+;109.064791;0;0;1;M;N;1;1;none
1;C8H13_109;C8H13+;109.101177;0;0;1;M;N;1;1;none
1;Absent_121;C8H9O+;121.064791;0;0;1;M;N;1;1;none
1;Displaced_137;C10H17+;137.132477;0;0;1;M;N;1;1;none
0;Butanone_73;C4H9O+;73.064791;0;0;1;M;N;1;1;none
"""
SETTINGS = """
[peak_table]
path = "table.csv"
extra_ions = ["NO+"]
[calibration]
ions = ["H3[18O]+", "H5[18O]O+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
block = 5
"""
IONS = {  # formula: ions per spectrum
    "H3[18O]+": 60000, "NO+": 30000, "CH5O+": 8000, "H5[18O]O+": 40000, "C2H5O+": 5000, "C3H7O+": 20000,
    "C4H9O+": 1500, "C6H7+": 3000, "C7H9+": 12000, "[13C]C6H9+": 12000 * 7 * 0.0108157, "C7H9O+": 2500,
    "C8H13+": 900, "C6H4Cl3+": 30000, "C6H4Cl2[37Cl]+": 28700,
}


def _pin(values):
    values = np.ma.filled(np.ma.masked_invalid(np.asarray(values, dtype=float)), np.nan)
    if values.size <= FULL:
        return dict(shape=list(values.shape), values=[None if np.isnan(v) else float(v) for v in values.ravel()])
    finite = values[np.isfinite(values)]
    weights = np.cos(np.arange(values.size))[np.isfinite(values.ravel())]  # a sum that notices values changing places
    return dict(shape=list(values.shape), missing=int(values.size - finite.size), mean=float(finite.mean()),
                std=float(finite.std()), min=float(finite.min()), max=float(finite.max()), weighted=float(finite @ weights),
                scale=float(np.abs(finite).max()))


@pytest.fixture(scope="module")
def now(tmp_path_factory, write_raw_file):
    """Everything that is pinned, computed once."""
    folder = tmp_path_factory.mktemp("pins")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    peaks = [(ion_mass(ion) * (1 + 30e-6 * (ion == "C10H17+")), float(n)) for ion, n in IONS.items()] + [(137.132477 * (1 + 30e-6), 9000.0)]
    raw = write_raw_file(folder / "2024.01.01-00h00m00s.h5", peaks, writes=3, seed=11)
    done = process_file(raw, load_config(folder / "settings.toml"), folder / "out")
    numbers, text = {}, {}
    with netCDF4.Dataset(done.result) as data:
        groups = [("", data)] + [(name + "/", group) for name, group in data.groups.items()]
        for prefix, group in groups:
            for name, variable in group.variables.items():
                values = variable[:]
                if variable.dtype is str or np.asarray(values).dtype.kind in "OUS":
                    text[prefix + name] = [str(v) for v in np.asarray(values).ravel()]
                else:
                    numbers[prefix + name] = _pin(values)
        text["calibration_ions"], text["peak_shape_ions"] = data.calibration_ions, data.peak_shape_ions
    checks = {check.question: None if check.passed is None else bool(check.passed) for check in done.checks}
    return dict(numbers=numbers, text=text, checks=checks,
                counts=dict(peaks=done.n_peaks, spectra=done.n_spectra, doubtful=done.n_doubtful,
                            unexplained=done.n_unexplained, calibration_ions=done.n_calibration_ions,
                            calibration_candidates=done.n_calibration_candidates))


@pytest.fixture(scope="module")
def reference(now):
    if UPDATE:
        PINS.parent.mkdir(exist_ok=True)
        PINS.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert PINS.is_file(), f"{PINS} is missing: write it with FAIRTOF_UPDATE_PINS=1"
    return json.loads(PINS.read_text(encoding="utf-8"))


def test_the_result_file_holds_the_same_variables(now, reference):
    assert sorted(now["numbers"]) == sorted(reference["numbers"])
    assert sorted(now["text"]) == sorted(reference["text"])
    assert {name: pin["shape"] for name, pin in now["numbers"].items()} == \
           {name: pin["shape"] for name, pin in reference["numbers"].items()}


def test_names_remarks_and_chosen_ions_are_the_same(now, reference):
    changed = {name: (reference["text"][name], now["text"][name]) for name in reference["text"]
               if now["text"].get(name) != reference["text"][name] and name != "calibration_candidate_remark"}
    assert not changed
    # the remarks hold measured numbers ("too weak: 4366 ions"): their wording is pinned, not the digits
    words = [[w for w in text.split() if not w.lstrip("+-").replace(".", "").isdigit()] for text in now["text"]["calibration_candidate_remark"]]
    assert words == [[w for w in text.split() if not w.lstrip("+-").replace(".", "").isdigit()]
                     for text in reference["text"]["calibration_candidate_remark"]]
    assert now["counts"] == reference["counts"]
    assert now["checks"] == reference["checks"]


def test_every_number_of_the_result_file_is_the_same(now, reference):
    moved = []
    for name, pin in reference["numbers"].items():
        new = now["numbers"][name]
        if "values" in pin:
            old, here = (np.array([np.nan if v is None else v for v in p["values"]]) for p in (pin, new))
            scale = np.nanmax(np.abs(old)) if np.isfinite(old).any() else 0.0
            if not np.allclose(here, old, rtol=LOOSE.get(name, RTOL), atol=PPM_ATOL if name in IN_PPM else ATOL * scale, equal_nan=True):
                worst = int(np.nanargmax(np.abs(np.nan_to_num(here - old)) + (np.isnan(here) != np.isnan(old))))
                moved.append(f"{name}[{worst}]: {old[worst]!r} -> {here[worst]!r}")
        else:
            if new["missing"] != pin["missing"]:
                moved.append(f"{name}: {pin['missing']} -> {new['missing']} missing values")
            for key in ("mean", "std", "min", "max", "weighted"):
                if not np.isclose(new[key], pin[key], rtol=RTOL, atol=ATOL * pin["scale"]):
                    moved.append(f"{name} {key}: {pin[key]!r} -> {new[key]!r}")
    assert not moved, "\n".join(moved)


def test_the_pinned_run_is_also_a_right_one(now):
    """The pins say "unchanged"; this says the pinned run is worth keeping: known amounts come out."""
    names = now["text"]["peak_name"]
    cps = np.array(now["numbers"]["cps"]["values"], dtype=float).reshape(now["numbers"]["cps"]["shape"]).mean(axis=0)
    mean = dict(zip(names, cps))
    for name, formula in [("Methanol_33", "CH5O+"), ("Acetone_59", "C3H7O+"), ("Toluene_93", "C7H9+"), ("Cresol_109", "C7H9O+"),
                          ("C8H13_109", "C8H13+"), ("NO+", "NO+"), ("C6H4Cl3+", "C6H4Cl3+")]:
        assert mean[name] == pytest.approx(IONS[formula] / 30.0038, rel=0.03), name
    assert mean["Toluene_13C_94"] / mean["Toluene_93"] == pytest.approx(7 * 0.0108157, rel=1e-3)   # tied to its main peak
    assert abs(mean["Absent_121"]) < 0.5
    used = dict(zip(now["text"]["calibration_candidate_name"], now["numbers"]["calibration_candidate_used"]["values"]))
    assert used["Acetone_59"] == 1 and used["Toluene_93"] == 1 and used["Displaced_137"] == 0 and used["Absent_121"] == 0
