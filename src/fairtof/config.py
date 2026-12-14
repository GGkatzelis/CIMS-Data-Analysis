"""Settings of a processing run, read from one text file.

Everything that decides the result is in this file and not in the code: which peak
table, which ions calibrate the mass axis, which define the peak shape, and the few
numbers of the fit. The file is in TOML format and its full text is stored in every
result file. See ``examples/ptr_h3o.toml`` for a commented example.
"""

from __future__ import annotations

import datetime
import re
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
        "source_share": (0.05, "a peak is 'beside an ion from the ion source' if those ions and their isotope peaks hold more than this of the signal at its unit mass (0.05: 5 %)"),
        "doubtful_share": (0.05, "peaks that position or isotope ratio speak against are marked as not to be trusted; together they may hold this share of the signal of the compounds (0.05: 5 %)"),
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
        "identity_sigmas": (3.0, "an ion is ruled out as the main ion of a peak if measured position or isotope ratio is this many uncertainties off"),
        "isotope_significance": (5.0, "the isotope ratio of a peak is measured if its isotope peak is expected at this many times its uncertainty"),
        "echo_share": (0.1, "left-over signal of a strong peak's size (independent_min_cps) can be the echo of a fitted peak before it if it holds at most this share of that peak (0.1: 10 %)"),
        "echo_places": (4, "... and an echo is told if this many strong peaks have left-over signal at one delay in flight time"),
    },
    "extend": {
        "min_gain": (0.01, "a proposed peak is kept only if the share of its unit mass not reproduced falls by this (0.01: 1 %)"),
        "wing_ratio": (300.0, "no candidate for left-over signal with a fitted peak this many times larger ..."),
        "wing_reach": (6.0, "... within this many peak widths: that is a misfit of the shape of the large peak"),
        "max_rounds": (4, "how often candidates are looked for again after peaks were added"),
    },
}

# Who answers for the data and where they were measured: written into every result file under the name given here.
METADATA_SETTINGS = {
    "pi": ("creator_name", "principal investigator: who answers for the measurement and its analysis"),
    "contact": ("creator_email", "how to reach that person or group (e-mail)"),
    "institution": ("institution", "institution that made the measurement"),
    "station": ("station", "station, chamber or platform of the measurement"),
    "project": ("project", "project or campaign"),
    "data_licence": ("license", "licence under which the data may be used (decided by the owner of the data, e.g. CC-BY-4.0)"),
    "comment": ("comment", "anything else a user of the data should know"),
}

_ALLOWED = {
    "metadata": set(METADATA_SETTINGS),
    "instrument": {"name", "reagent_ion", "blanked", "changed", "source_ions"},
    "peak_table": {"path", "mode", "extra_ions", "suggest_elements", "library"},
    "calibration": {"ions", "model", "search_ppm", "coarse_search_ppm", "block", "select", "min_ions", "max_offset_ppm", "use_peak_list", "follow_outside"},
    "peak_shape": {"ions", "own", "max_ions_per_extraction"},
    "fit": {"half_window", "isotope_threshold", "tie_listed_isotopes", "negative_sigmas"},
    "formulas": {"max_attached", "radical_ions", "keep"},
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
    coarse_search_ppm: float
    block: int
    select_calibrants: bool
    use_peak_list: bool
    min_ions: float
    max_offset_ppm: float
    follow_outside: bool
    shape_ions: tuple
    shape_ions_given: bool
    half_window: float
    isotope_threshold: float
    tie_listed_isotopes: bool
    output_directory: Path | None
    review: bool
    report: bool
    blanked: tuple = ()
    negative_sigmas: float = 3.0
    history: bool = True
    changed: str | None = None
    suggest_elements: dict = field(default_factory=dict)
    library: tuple = ()
    source_ions: tuple = ()
    own_shape_ions: tuple = ()
    max_ions_per_extraction: float = 1.0
    max_attached: int | None = None
    radical_ions: bool = True
    keep_formulas: tuple = ()
    extend_min_gain: float = 0.01
    extend_wing_ratio: float = 300.0
    extend_wing_reach: float = 6.0
    extend_max_rounds: int = 4
    checks: dict = field(default_factory=lambda: {key: default for key, (default, _) in LIMIT_SETTINGS["checks"].items()})
    review_limits: dict = field(default_factory=lambda: {key: default for key, (default, _) in LIMIT_SETTINGS["review"].items()})
    metadata: dict = field(default_factory=dict)  # the settings of [metadata] that are given, by their name there

    @property
    def limits(self):
        """The limits of the checks under the names `evaluation.evaluate` knows them by."""
        checks = self.checks
        return {**{key: checks[key] for key in ("calibration_ppm", "mass_error_ppm", "mass_trend_ppm", "resolution_deviation",
                                               "baseline_excess", "isotope_ratio", "source_share", "doubtful_share")},
                "misfit": checks["not_reproduced"], "noise_ratio": (checks["noise_low"], checks["noise_high"])}

    @property
    def limit_values(self):
        """Every limit as the settings file names it: {section: {setting: value}} (see `LIMIT_SETTINGS`)."""
        return {"checks": dict(self.checks), "review": dict(self.review_limits),
                "extend": {key: getattr(self, f"extend_{key}") for key in LIMIT_SETTINGS["extend"]}}


def _number(value):
    """A number as it is written into a settings file."""
    if isinstance(value, int):
        return str(value)
    short = f"{value:g}"
    return short if float(short) == value else repr(value)


def with_limits(text, values):
    """Return the text of a settings file with limits set: ``values`` is {section: {setting: number}}.

    A setting the text has keeps its line and its comment, only the number is
    replaced. One it does not have is added at the end of its section, with
    what it means as comment; a section that is missing is added at the end.
    Nothing else of the text is touched.
    """
    wanted = {}
    for section, settings in values.items():
        for key, value in settings.items():
            if key not in LIMIT_SETTINGS.get(section, {}):
                raise ValueError(f"'{key}' in [{section}] is not a limit")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"'{key}' in [{section}] must be a number")
            wanted[(section, key)] = value
    lines, section, last, missing = text.splitlines(), None, {}, dict(wanted)
    for at, line in enumerate(lines):
        head = re.match(r"\s*\[([A-Za-z_]+)\]\s*(#.*)?$", line)
        if head:
            section = head.group(1)
            last[section] = at
            continue
        setting = re.match(r"(\s*)([A-Za-z_0-9]+)(\s*=\s*)([^#]*?)(\s*#.*)?$", line)
        if setting is None:
            continue
        last[section] = at
        if (section, setting.group(2)) in missing:
            value = missing.pop((section, setting.group(2)))
            lines[at] = f"{setting.group(1)}{setting.group(2)}{setting.group(3)}{_number(value)}{setting.group(5) or ''}"
    added = {}
    for (section, key), value in missing.items():
        added.setdefault(section, []).append(f"{key} = {_number(value)}    # {LIMIT_SETTINGS[section][key][1]}")
    for section in sorted((s for s in added if s in last), key=lambda s: -last[s]):  # from the end: the places before stay valid
        lines[last[section] + 1:last[section] + 1] = added.pop(section)
    for section, new in added.items():
        lines += ["", f"[{section}]", *new]
    result = "\n".join(lines) + "\n"
    try:
        data = tomllib.loads(result)
    except tomllib.TOMLDecodeError as problem:
        raise ValueError(f"the limits could not be written into the settings: {problem}") from None
    wrong = [f"'{key}' in [{section}]" for (section, key), value in wanted.items() if data.get(section, {}).get(key) != value]
    if wrong:
        raise ValueError(f"the limits could not be written into the settings: {', '.join(wrong)}")
    return result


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

    metadata = dict(data.get("metadata", {}))
    for key, value in metadata.items():
        if not isinstance(value, str) or not value.strip():
            fail(f"'{key}' in [metadata] must be text")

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
    own_shape_ions = ions("peak_shape", "own", default=[])
    if [ion for ion in own_shape_ions if ion not in calibration_ions]:
        fail("'own' in [peak_shape]: every ion must also be listed in 'ions' of [calibration]")
    max_ions_per_extraction = get("peak_shape", "max_ions_per_extraction", 1.0)
    if isinstance(max_ions_per_extraction, bool) or not isinstance(max_ions_per_extraction, (int, float)) or max_ions_per_extraction <= 0:
        fail("'max_ions_per_extraction' in [peak_shape] must be a number above zero")
    max_attached = get("formulas", "max_attached")
    if max_attached is not None and (isinstance(max_attached, bool) or not isinstance(max_attached, int) or max_attached < 0):
        fail("'max_attached' in [formulas] must be a whole number, 0 or more")
    radical_ions = get("formulas", "radical_ions", True)
    if not isinstance(radical_ions, bool):
        fail("'radical_ions' in [formulas] must be true or false")
    keep_formulas = ions("formulas", "keep", default=[])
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
        search_ppm=float(get("calibration", "search_ppm", 300.0)),
        coarse_search_ppm=float(get("calibration", "coarse_search_ppm", 0.0)), block=block, shape_ions=shape_ions,
        select_calibrants=select, use_peak_list=use_peak_list, min_ions=float(get("calibration", "min_ions", 5000.0)),
        max_offset_ppm=float(get("calibration", "max_offset_ppm", 5.0)),
        follow_outside=bool(get("calibration", "follow_outside", True)),
        shape_ions_given="ions" in data.get("peak_shape", {}), own_shape_ions=tuple(own_shape_ions),
        max_ions_per_extraction=float(max_ions_per_extraction),
        max_attached=max_attached, radical_ions=radical_ions, keep_formulas=keep_formulas,
        half_window=float(get("fit", "half_window", 4.0)), isotope_threshold=float(get("fit", "isotope_threshold", 1e-4)),
        tie_listed_isotopes=bool(get("fit", "tie_listed_isotopes", True)), negative_sigmas=float(get("fit", "negative_sigmas", 3.0)),
        output_directory=directory, review=bool(get("output", "review", True)),
        report=bool(get("output", "report", False)), blanked=blanked, suggest_elements=dict(elements),
        history=bool(get("output", "history", True)), changed=changed, library=library,
        source_ions=tuple(source_ions), extend_min_gain=limits["min_gain"], extend_wing_ratio=limits["wing_ratio"],
        extend_wing_reach=limits["wing_reach"], extend_max_rounds=max_rounds,
        checks=numbers["checks"], review_limits=numbers["review"], metadata=metadata,
    )
