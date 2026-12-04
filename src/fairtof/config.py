"""Settings of a processing run, read from one text file.

Everything that decides the result is in this file and not in the code: which peak
table, which ions calibrate the mass axis, which define the peak shape, and the few
numbers of the fit. The file is in TOML format and its full text is stored in every
result file. See ``examples/ptr_h3o.toml`` for a commented example.
"""

from __future__ import annotations

import datetime
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from fairtof.peaklist import EXTRA_ELEMENTS, ion_mass

# The numbers that decide what a check accepts, what the review remarks on and what a proposal keeps.
# Each is a setting: (default, what it means). `load_config` accepts no others in these sections.
LIMIT_SETTINGS = {
    "checks": {
        "calibration_ppm": (10.0, "95 % of the residuals of the calibration ions must lie within this, in ppm"),
        "mass_error_ppm": (10.0, "strong, separate peaks must sit within this of the mass of their formula, in ppm"),
        "mass_trend_ppm": (5.0, "the median mass error of those peaks must lie within this of zero, in ppm"),
        "resolution_deviation": (0.10, "median deviation of their measured width from the width the fit assumed (0.10: 10 %)"),
        "not_reproduced": (0.05, "signal-weighted share of the signal that the fit may leave unreproduced (0.05: 5 %)"),
        "baseline_excess": (0.10, "median difference between baseline and mean signal in peak-free windows (0.10: 10 %)"),
        "noise_low": (0.8, "lowest accepted median of scatter of the time series over counting uncertainty"),
        "noise_high": (1.3, "highest accepted median of scatter of the time series over counting uncertainty"),
        "isotope_ratio": (0.05, "deviation of a measured isotope ratio from the natural one (0.05: 5 %)"),
        "independent_min_cps": (5.0, "a peak is 'strong' for the tests of mass and width from this file average, in ions per second"),
        "independent_min_separation": (3.0, "a peak is 'separate' if the nearest listed peak is this many peak widths away"),
    },
    "review": {
        "significance": (6.0, "left-over signal is reported from this many times its counting uncertainty"),
        "min_fraction": (0.1, "... and only if it is at least this share of the fitted signal within 1.5 peak widths"),
        "wing_fraction": (3e-4, "... and at least this share of the largest fitted peak within 5 peak widths"),
        "formula_tolerance": (0.2, "formulas and library ions are suggested within this many peak widths of the left-over signal"),
        "detection": (3.0, "a peak is 'not detected' (or 'negative') within (below) this many uncertainties of zero"),
        "max_inflation": (2.0, "a peak is 'not separable' if neighbours enlarge its uncertainty by more than this factor"),
        "follow_correlation": (0.9, "a peak 'follows' a stronger neighbour if their time series correlate above this"),
        "follow_distance": (1.5, "... and the two are closer than this many peak widths"),
    },
    "extend": {
        "min_gain": (0.01, "a proposed peak is kept only if the share of its unit mass not reproduced falls by this (0.01: 1 %)"),
        "wing_ratio": (300.0, "no candidate for left-over signal with a fitted peak this many times larger ..."),
        "wing_reach": (6.0, "... within this many peak widths: that is a misfit of the shape of the large peak"),
        "max_rounds": (4, "how often candidates are looked for again after peaks were added"),
    },
}

_ALLOWED = {
    "instrument": {"name", "reagent_ion", "blanked", "changed", "source_ions"},
    "peak_table": {"path", "mode", "extra_ions", "suggest_elements", "library"},
    "calibration": {"ions", "model", "search_ppm", "block", "select", "min_ions", "max_offset_ppm", "use_peak_list"},
    "peak_shape": {"ions"},
    "fit": {"half_window", "isotope_threshold", "tie_listed_isotopes"},
    "output": {"directory", "review", "report", "history"},
    **{section: set(settings) for section, settings in LIMIT_SETTINGS.items()},
}


@dataclass(frozen=True)
class Config:
    """Settings of a run. ``path`` is the file they were read from and ``text`` its content."""

    path: Path
    text: str
    instrument: str
    reagent_ion: str
    peak_table: Path
    peak_table_mode: int
    extra_ions: tuple
    calibration_ions: tuple
    calibration_model: str
    search_ppm: float
    block: int
    select_calibrants: bool
    use_peak_list: bool
    min_ions: float
    max_offset_ppm: float
    shape_ions: tuple
    shape_ions_given: bool
    half_window: float
    isotope_threshold: float
    tie_listed_isotopes: bool
    output_directory: Path | None
    review: bool
    report: bool
    blanked: tuple = ()
    history: bool = True
    changed: str | None = None
    suggest_elements: dict = field(default_factory=dict)
    library: tuple = ()
    source_ions: tuple = ()
    extend_min_gain: float = 0.01
    extend_wing_ratio: float = 300.0
    extend_wing_reach: float = 6.0
    extend_max_rounds: int = 4
    checks: dict = field(default_factory=lambda: {key: default for key, (default, _) in LIMIT_SETTINGS["checks"].items()})
    review_limits: dict = field(default_factory=lambda: {key: default for key, (default, _) in LIMIT_SETTINGS["review"].items()})

    @property
    def limits(self):
        """The limits of the checks under the names `evaluation.evaluate` knows them by."""
        checks = self.checks
        return {**{key: checks[key] for key in ("calibration_ppm", "mass_error_ppm", "mass_trend_ppm", "resolution_deviation",
                                               "baseline_excess", "isotope_ratio")},
                "misfit": checks["not_reproduced"], "noise_ratio": (checks["noise_low"], checks["noise_high"])}


def load_config(path):
    """Read a settings file and check it; problems are reported as ValueError with the file name."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as problem:
        raise ValueError(f"{path}: {problem}") from None

    def fail(message):
        raise ValueError(f"{path}: {message}")

    for section, content in data.items():
        if section not in _ALLOWED:
            fail(f"unknown section [{section}]; known sections: {sorted(_ALLOWED)}")
        unknown = set(content) - _ALLOWED[section]
        if unknown:
            fail(f"unknown setting(s) {sorted(unknown)} in [{section}]; known: {sorted(_ALLOWED[section])}")

    def get(section, key, default=None, required=False):
        if key in data.get(section, {}):
            return data[section][key]
        if required:
            fail(f"missing setting '{key}' in [{section}]")
        return default

    def ions(section, key, default=None, required=False):
        value = get(section, key, default, required)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            fail(f"'{key}' in [{section}] must be a list of ion formulas")
        for formula in value:
            try:
                ion_mass(formula)
            except ValueError as problem:
                fail(f"'{key}' in [{section}]: {problem}")
        hidden = [ion for ion in value if any(low <= ion_mass(ion) <= high for low, high in blanked)]
        if hidden:
            fail(f"'{key}' in [{section}]: {hidden} lie in a mass range that [instrument] blanked says the instrument suppresses")
        if len(set(value)) < len(value):
            fail(f"'{key}' in [{section}] names an ion twice: {sorted({ion for ion in value if value.count(ion) > 1})}")
        return tuple(value)

    blanked = get("instrument", "blanked", [])
    if not isinstance(blanked, list) or not all(
            isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pair)
            and 0 < pair[0] < pair[1] for pair in blanked):
        fail("'blanked' in [instrument] must be a list of m/z ranges, each as [low, high] with low below high")
    blanked = tuple((float(low), float(high)) for low, high in blanked)
    elements = get("peak_table", "suggest_elements", {})
    if not isinstance(elements, dict) or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in elements.values()):
        fail("'suggest_elements' in [peak_table] must give the largest number of atoms per element, e.g. { S = 1, Si = 3 }")
    if set(elements) - set(EXTRA_ELEMENTS):
        fail(f"'suggest_elements' in [peak_table]: {sorted(set(elements) - set(EXTRA_ELEMENTS))} cannot be added; "
             f"possible: {sorted(EXTRA_ELEMENTS)}")

    source_ions = get("instrument", "source_ions", [])
    if not isinstance(source_ions, list) or not all(isinstance(item, str) for item in source_ions):
        fail("'source_ions' in [instrument] must be a list of ion formulas")
    for formula in source_ions:
        try:
            ion_mass(formula)
        except ValueError as problem:
            fail(f"'source_ions' in [instrument]: {problem}")

    numbers = {}
    for section, settings in LIMIT_SETTINGS.items():
        numbers[section] = {}
        for key, (default, _) in settings.items():
            value = get(section, key, default)
            if key == "max_rounds":
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    fail("'max_rounds' in [extend] must be a whole number, 1 or more")
                numbers[section][key] = value
                continue
            share = key in ("min_gain", "follow_correlation")
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0 or (share and value >= 1):
                fail(f"'{key}' in [{section}] must be a number above 0" + (" and below 1" if share else ""))
            numbers[section][key] = float(value)
    if numbers["checks"]["noise_low"] >= numbers["checks"]["noise_high"]:
        fail("'noise_low' in [checks] must be below 'noise_high'")
    limits, max_rounds = numbers["extend"], numbers["extend"]["max_rounds"]

    library = get("peak_table", "library", [])
    library = [library] if isinstance(library, str) else library
    if not isinstance(library, list) or not all(isinstance(item, str) and item for item in library):
        fail("'library' in [peak_table] must be the path of a file with known ions, or a list of such paths")
    library = tuple(Path(item) if Path(item).is_absolute() else path.parent / item for item in library)
    for item in library:
        if not item.is_file():
            fail(f"ion library not found: {item}")

    changed = get("instrument", "changed")
    if changed is not None:
        try:
            changed = datetime.date.fromisoformat(str(changed)).isoformat()
        except ValueError:
            fail("'changed' in [instrument] must be a date, written as 2023-09-01")

    select = bool(get("calibration", "select", True))
    use_peak_list = bool(get("calibration", "use_peak_list", select))
    if use_peak_list and not select:
        fail("'use_peak_list' in [calibration] needs 'select = true': peaks of the list must be tested before use")
    calibration_ions = ions("calibration", "ions", default=[], required=not use_peak_list)
    if len(calibration_ions) < 3 and not use_peak_list:
        fail("[calibration] needs at least three ions")
    shape_ions = ions("peak_shape", "ions", default=list(calibration_ions))
    not_calibrants = [ion for ion in shape_ions if ion not in calibration_ions]
    given_empty = "ions" in data.get("peak_shape", {}) and not shape_ions  # an empty list: leave the setting out instead
    if not_calibrants or given_empty or (not shape_ions and not use_peak_list):
        fail(f"[peak_shape] ions must be one or more of the [calibration] ions; not among them: {not_calibrants}")
    model = get("calibration", "model", "power")
    if model not in ("power", "sqrt"):
        fail("'model' in [calibration] must be \"power\" or \"sqrt\"")
    block = get("calibration", "block", 10)
    if not isinstance(block, int) or block < 1:
        fail("'block' in [calibration] must be a whole number of spectra, 1 or more")
    table = Path(get("peak_table", "path", required=True))
    table = table if table.is_absolute() else path.parent / table
    if not table.is_file():
        fail(f"peak table not found: {table}")
    directory = get("output", "directory")
    if directory is not None:
        directory = Path(directory) if Path(directory).is_absolute() else path.parent / directory
    return Config(
        path=path, text=text,
        instrument=str(get("instrument", "name", "")), reagent_ion=str(get("instrument", "reagent_ion", "")),
        peak_table=table, peak_table_mode=int(get("peak_table", "mode", 1)),
        extra_ions=ions("peak_table", "extra_ions", default=[]),
        calibration_ions=calibration_ions, calibration_model=model,
        search_ppm=float(get("calibration", "search_ppm", 300.0)), block=block, shape_ions=shape_ions,
        select_calibrants=select, use_peak_list=use_peak_list, min_ions=float(get("calibration", "min_ions", 5000.0)),
        max_offset_ppm=float(get("calibration", "max_offset_ppm", 5.0)),
        shape_ions_given="ions" in data.get("peak_shape", {}),
        half_window=float(get("fit", "half_window", 4.0)), isotope_threshold=float(get("fit", "isotope_threshold", 1e-4)),
        tie_listed_isotopes=bool(get("fit", "tie_listed_isotopes", True)),
        output_directory=directory, review=bool(get("output", "review", True)),
        report=bool(get("output", "report", False)), blanked=blanked, suggest_elements=dict(elements),
        history=bool(get("output", "history", True)), changed=changed, library=library,
        source_ions=tuple(source_ions), extend_min_gain=limits["min_gain"], extend_wing_ratio=limits["wing_ratio"],
        extend_wing_reach=limits["wing_reach"], extend_max_rounds=max_rounds,
        checks=numbers["checks"], review_limits=numbers["review"],
    )
