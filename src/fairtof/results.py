"""Read a result file back, for looking at what was done: `Result`.

A result file (see `export.write_result`) holds the time series of every ion and
everything needed to judge them: the mass axis of each block, the baseline, the
file averages of signal and fit, the peak shape, the quality numbers of each peak
and the checks. `Result.open` reads it all; the raw file is not needed. The
methods give what one wants to see of a single ion or unit mass, such as the part
each fitted peak has in the signal around it. The viewer (`fairtof.viewer`) shows
nothing that is not available here.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fairtof.masscal import Calibration
from fairtof.peaklist import isotope_peaks
from fairtof.peakshape import PeakShape, PeakShapeModel


@dataclass(frozen=True)
class Window:
    """File averages over a range of m/z, in ions per second and bin.

    mass : m/z of each bin.
    signal : measured signal less the baseline.
    baseline : the baseline taken off.
    fit : all fitted peaks together, as the fit made them.
    parts : for each fitted peak that reaches into the range, its part of the signal
        (its own isotope peaks included), rebuilt from its mean and the peak shape.
    """

    mass: np.ndarray
    signal: np.ndarray
    baseline: np.ndarray
    fit: np.ndarray
    parts: dict = field(default_factory=dict)


def _text(values):
    return [str(v) for v in np.asarray(values).ravel()]


def _time(seconds):
    """Seconds since 1970 as datetime64, to the microsecond (all that a number of this size holds)."""
    return np.datetime64("1970-01-01T00:00:00") + np.round(np.asarray(seconds) * 1e6).astype("timedelta64[us]")


def _numbers(variable):
    return np.ma.filled(np.ma.masked_invalid(np.ma.asarray(variable[:], dtype=float)), np.nan)


class Result:
    """A result file in memory.

    Attributes
    ----------
    path : the file.
    attributes : the global attributes (software, raw file, settings text, ...).
    time : start of each spectrum (numpy datetime64).
    cps, sigma : ions per second and their counting uncertainty, arrays (n_spectra, n_peaks).
    names, formulas, masses : of the fitted peaks, in order of m/z.
    peak : dict of per-peak arrays: "separation", "inflation", "mass_error", "resolution_measured",
        "resolution_assumed", "share_not_reproduced", "share_left_over", "baseline_share",
        "scatter_over_uncertainty", "position_measured" (nan where the file has none).
    tied_to, remarks : per peak, the main peak it follows ("" if fitted freely) and doubts about it.
    formula_problem, reported : per peak, why its formula cannot exist as written ("" if nothing speaks
        against it) and whether its signal is reported under that formula (False where there is a reason).
    checks : list of dicts with "step", "question", "result", "limit", "passed" (True, False or None).
    block_time : start of each block of spectra.
    calibration : array (n_blocks, 3) of p1, p2, p3, or None in files written before these were stored.
    calibration_ions, calibration_ion_masses, calibration_residual, calibration_leave_one_out :
        the ions used and their mass errors per block in ppm (with them in the fit, and left out of it).
    candidates : list of dicts, one per ion that was offered as calibration ion.
    baseline_mass, baseline : baseline per block at fixed m/z, in ions per bin and spectrum.
    unit_mass : dict of arrays "mass", "signal", "share_not_reproduced", "listed", "source"
        (the last: an ion from the ion source lies there, see the setting ``source_ions``).
    unexplained : list of dicts "mass", "cps", "uncertainty", "suggestions".
    shape : the `peakshape.PeakShapeModel` of the fit.
    instrument : dict of the instrument channels recorded with the spectra.
    """

    def __init__(self, path):
        import netCDF4

        self.path = Path(path)
        with netCDF4.Dataset(self.path) as data:
            self.attributes = {name: data.getncattr(name) for name in data.ncattrs()}
            if not str(self.attributes.get("software", "")).startswith("fairtof"):
                raise ValueError(f"{self.path.name} is not a fairtof result file")
            names = set(data.variables)

            def numbers(name):
                return _numbers(data[name]) if name in names else None

            def text(name, default=()):
                return _text(data[name][:]) if name in names else list(default)

            seconds = numbers("time")
            self.time = _time(seconds)
            self.cps, self.sigma = numbers("cps"), numbers("cps_uncertainty")
            self.names, self.formulas, self.masses = text("peak_name"), text("peak_formula"), numbers("peak_mass")
            n = len(self.names)
            self.tied_to = text("peak_tied_to", [""] * n)
            self.formula_problem = text("peak_formula_problem", [""] * n)  # why the formula cannot exist ("" if it can)
            self.reported = np.array([not problem for problem in self.formula_problem], dtype=bool)
            self.remarks = text("peak_remarks", [""] * n)
            self.not_trusted = (numbers("peak_not_trusted") > 0.5) if "peak_not_trusted" in names else np.zeros(n, dtype=bool)
            self.source_ion = (numbers("peak_source_ion") > 0.5) if "peak_source_ion" in names else np.zeros(n, dtype=bool)
            self.beside_source = (numbers("peak_beside_source") > 0.5) if "peak_beside_source" in names else np.zeros(n, dtype=bool)
            self.alternatives = text("peak_alternatives", [""] * n)  # other library ions the peak could be, as text
            self.library_used = "peak_alternatives" in names
            self.identity = text("peak_identity", [""] * n)          # outcome of the tests of position and isotope ratio
            self.isotope_note = text("peak_isotope_note", [""] * n)  # why the isotope ratio was not measured
            fields = {"separation": "peak_separation", "inflation": "peak_uncertainty_inflation",
                      "mass_error": "peak_mass_error", "resolution_measured": "peak_resolution_measured",
                      "resolution_assumed": "peak_resolution_assumed", "share_not_reproduced": "peak_share_not_reproduced",
                      "share_left_over": "peak_share_left_over", "baseline_share": "peak_baseline_share",
                      "scatter_over_uncertainty": "peak_scatter_over_uncertainty", "position_measured": "peak_position_measured",
                      "position_uncertainty": "peak_position_uncertainty", "isotope_ratio": "peak_isotope_ratio",
                      "isotope_ratio_uncertainty": "peak_isotope_ratio_uncertainty",
                      "isotope_ratio_expected": "peak_isotope_ratio_expected", "isotope_step": "peak_isotope_step",
                      "neighbour_uncertainty": "peak_neighbour_uncertainty"}
            self.peak = {key: numbers(name) if name in names else np.full(n, np.nan) for key, name in fields.items()}

            passed = numbers("check_passed")
            self.checks = [dict(step=step, question=question, result=result, limit=limit,
                                passed=None if np.isnan(value) else bool(value))
                           for step, question, result, limit, value in zip(
                               text("check_step"), text("check_question"), text("check_result"), text("check_limit"),
                               passed if passed is not None else [])]

            block = numbers("block_start")
            self.block_time = _time(block)
            self.calibration = (np.column_stack([numbers(f"calibration_p{k}") for k in (1, 2, 3)])
                                if "calibration_p1" in names else None)
            self._nodes = (numbers("calibration_node_bin"), numbers("calibration_node_shift")) if "calibration_node_bin" in names else None
            self.followed_masses = numbers("followed_ion_mass") if "followed_ion_mass" in names else None
            self.followed_offsets = numbers("followed_ion_offset") if "followed_ion_offset" in names else None
            self.calibration_ions = text("calibration_ion_formula")
            self.calibration_ion_masses = numbers("calibration_ion_mass")
            self.calibration_residual = numbers("calibration_residual")
            self.calibration_leave_one_out = numbers("calibration_leave_one_out")
            self.candidates = []
            if "calibration_candidate_name" in names:
                columns = [numbers(f"calibration_candidate_{key}") for key in ("mass", "used", "ions", "resolution", "offset")]
                for row, (name, remark) in enumerate(zip(text("calibration_candidate_name"), text("calibration_candidate_remark"))):
                    mass, used, ions, resolution, offset = (float(column[row]) for column in columns)
                    self.candidates.append(dict(name=name, mass=mass, used=bool(used), remark=remark, ions=ions,
                                                resolution=resolution, offset=offset))

            self.baseline_mass, self.baseline = numbers("baseline_mass"), numbers("baseline")
            self.unit_mass = {}
            if "unit_mass" in names:
                self.unit_mass = dict(mass=numbers("unit_mass"), signal=numbers("unit_mass_signal"),
                                      share_not_reproduced=numbers("unit_mass_share_not_reproduced"),
                                      listed=numbers("unit_mass_listed") > 0)
                self.unit_mass["source"] = (numbers("unit_mass_source_ion") > 0 if "unit_mass_source_ion" in names
                                            else np.zeros(len(self.unit_mass["mass"]), dtype=bool))
            self.unexplained = []
            if "unexplained_mass" in names:
                self.unexplained = [dict(mass=float(m), cps=float(c), uncertainty=float(s), suggestions=t) for m, c, s, t in zip(
                    numbers("unexplained_mass"), numbers("unexplained_cps"), numbers("unexplained_cps_uncertainty"),
                    text("unexplained_suggestions"))]

            grid = numbers("shape_axis")
            shapes = [PeakShape(grid, values, np.zeros_like(grid), 1) for values in numbers("shape")]
            self.shape = PeakShapeModel(numbers("shape_ion_mass"), shapes, numbers("shape_ion_resolution"))

            self._average = None
            if "average_spectrum" in names:
                self._average = tuple(_numbers(data[f"average_{key}"]) for key in ("spectrum", "baseline", "fit"))
                self._axis = Calibration(*(float(self.attributes[f"average_p{k}"]) for k in (1, 2, 3)),
                                         *(tuple(np.atleast_1d(self.attributes[key]).tolist()) for key in ("average_node_bin", "average_node_shift")
                                           if "average_node_bin" in self.attributes))
                self._to_cps = float(self.attributes["counts_to_cps"])
            self.instrument = {}
            if "instrument" in data.groups:
                group = data.groups["instrument"]
                self.instrument = {getattr(group[name], "long_name", name): _numbers(group[name]) for name in group.variables}
        self.mean_cps = np.nanmean(self.cps, axis=0) if len(self.cps) else np.full(n, np.nan)
        try:
            self._threshold = float(tomllib.loads(self.attributes.get("settings", "")).get("fit", {}).get("isotope_threshold", 1e-4))
        except tomllib.TOMLDecodeError:
            self._threshold = 1e-4

    @classmethod
    def open(cls, path):
        """Read the result file ``path``."""
        return cls(path)

    # ── Single ions ──────────────────────────────────────────────────────────

    def index(self, name):
        """Return the position of the peak called ``name``."""
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no peak called {name!r} in {self.path.name}") from None

    def fwhm(self, mass):
        """Return the peak width (FWHM) in m/z that the fit used at ``mass``."""
        return float(mass) / float(self.shape.resolution(mass))

    def describe(self, name):
        """Return all that the file says about one ion, as a list of (what, value) in reading order."""
        k = self.index(name)
        peak = self.peak

        def number(value, pattern, unit=""):
            return "not measured" if not np.isfinite(value) else format(value, pattern) + unit

        lines = [
            ("Name", self.names[k]), ("Formula", self.formulas[k] or "none"),
            *([("Not reported", "the formula " + self.formula_problem[k])] if self.formula_problem[k] else []), ("m/z used in the fit", f"{self.masses[k]:.5f}"),
            ("Mean", f"{self.mean_cps[k]:.4g} ions per second"),
            ("Mean counting uncertainty of one spectrum", number(float(np.nanmean(self.sigma[:, k])), ".3g", " ions per second")),
            ("Fitted", f"tied to {self.tied_to[k]} at the natural isotope ratio" if self.tied_to[k] else "freely"),
            ("Nearest fitted peak", number(peak["separation"][k], ".2f", " peak widths away")),
            ("Uncertainty enlarged by neighbours", number(peak["inflation"][k], ".2f", " times")),
            ("Left open by the flanks of the peaks beside it", number(peak["neighbour_uncertainty"][k], ".2g", " ions per second")),
            ("Signal not reproduced by the fit", number(100 * peak["share_not_reproduced"][k], ".1f", " %")),
            ("Net signal left over", number(100 * peak["share_left_over"][k], "+.1f", " %")),
            ("Baseline under the peak", number(100 * peak["baseline_share"][k], ".2g", " % of its signal")),
            ("Scatter of the time series over counting uncertainty", number(peak["scatter_over_uncertainty"][k], ".2f")),
            ("Measured position", number(peak["mass_error"][k], "+.1f", " ppm from the listed m/z")),
            ("Measured resolution", number(peak["resolution_measured"][k], ".0f")),
            ("Resolution used in the fit", number(peak["resolution_assumed"][k], ".0f")),
        ]
        used = [c for c in self.candidates if abs(c["mass"] / self.masses[k] - 1.0) < 1e-6]
        if used:
            lines.append(("As calibration ion", "used" if used[0]["used"] else f"not used: {used[0]['remark']}"))
        lines.append(("Remarks", self.remarks[k] or "none"))
        if self.identity[k] or self.isotope_note[k]:
            lines.append(("Tests of which ion it is", self.identity[k] or "position not measured (too weak or a listed peak too close)"))
            if self.isotope_note[k]:
                lines.append(("Isotope ratio not measured", self.isotope_note[k]))
        if self.library_used:
            lines.append(("Which ion", f"{self.group(name)}: the ion library knows these within one peak width, and they have "
                          "no peak of their own" if self.alternatives[k] else "the only ion of the library within one peak width"))
        return lines

    def group(self, name):
        """Return what the peak ``name`` stands for: its formula, and "or" every other library ion it cannot be told from."""
        k = self.index(name)
        others = [item.split(" (")[0] for item in self.alternatives[k].split(", ") if item]
        return " or ".join([self.formulas[k] or self.names[k]] + others)

    def peaks_at(self, unit_mass):
        """Return the names of the fitted peaks at a whole-number m/z (from 0.3 below to 0.7 above it)."""
        return [name for name, mass in zip(self.names, self.masses) if unit_mass - 0.3 <= mass < unit_mass + 0.7]

    # ── File averages ────────────────────────────────────────────────────────

    @property
    def has_averages(self):
        """False for files written before the file averages were stored."""
        return self._average is not None

    def window(self, low, high, parts=True):
        """Return the file averages between m/z ``low`` and ``high`` as a `Window`.

        With ``parts`` the signal of each fitted peak is rebuilt from its mean and the
        peak shape. The mass axis drifts within a file and every block was fitted on
        its own axis, so the parts add up to the fit closely, not exactly.
        """
        if self._average is None:
            raise ValueError(f"{self.path.name} holds no file averages; process the raw file again")
        signal, baseline, fit = self._average
        first = max(int(np.floor(self._axis.bin(low))), 0)
        last = min(int(np.ceil(self._axis.bin(high))) + 1, len(signal))
        if last - first < 2:
            raise ValueError(f"m/z {low} to {high} is outside the recorded range")
        bins = np.arange(first, last)
        result = Window(self._axis.mass(bins), (signal[first:last] - baseline[first:last]) * self._to_cps,
                        baseline[first:last] * self._to_cps, fit[first:last] * self._to_cps)
        if parts:
            listed = np.asarray(self.masses)
            for k, (name, mass) in enumerate(zip(self.names, self.masses)):
                if not np.isfinite(self.mean_cps[k]):
                    continue
                places = [(mass, 1.0)]
                if not self.tied_to[k] and self.formulas[k]:
                    try:  # its isotope peaks, unless they are listed themselves and so have a part of their own
                        places += [(m, ratio) for m, ratio in isotope_peaks(self.formulas[k], self._threshold)
                                   if not np.any(np.abs(listed / m - 1.0) < 1e-6)]
                    except ValueError:
                        pass
                part = np.zeros(len(bins))
                for place, ratio in places:
                    reach = 4.0 * self.fwhm(place)
                    if place + reach < result.mass[0] or place - reach > result.mass[-1]:
                        continue
                    part += ratio * self.mean_cps[k] * self._unit_peak(place, bins)
                if part.any():
                    result.parts[name] = part
        return result

    def _unit_peak(self, mass, bins):
        """A peak of one ion per second at ``mass``, per bin."""
        width = self.fwhm(mass)
        position = float(self._axis.bin(mass))
        fwhm_bins = float(self._axis.bin(mass + width / 2.0) - self._axis.bin(mass - width / 2.0))
        shape = self.shape.shape(round(mass))
        return shape((bins - position) / fwhm_bins) / (fwhm_bins * shape.area_per_height)

    def mass_axis(self, block):
        """Return the `masscal.Calibration` of one block of spectra."""
        if self.calibration is None:
            raise ValueError(f"{self.path.name} does not hold the mass axis of its blocks; process the raw file again")
        local = () if self._nodes is None else (tuple(self._nodes[0][block].tolist()), tuple(self._nodes[1][block].tolist()))
        return Calibration(*self.calibration[block], *local)
