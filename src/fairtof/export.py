"""Result files.

One NetCDF file per raw file holds the counts per second of every peak with their
uncertainty, the peak list, what was measured about calibration and peak shape, the
instrument channels recorded with the spectra, and the provenance: software version,
the full settings file, and checksums of the raw file and the peak table.

The review of the peak list (see `diagnostics`) is written as two CSV files.
"""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import netCDF4
import numpy as np

import fairtof
from fairtof.config import METADATA_SETTINGS
from fairtof.evaluation import delivery_status
from fairtof.library import alternatives_text


def file_sha256(path):
    """Return the SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _text_variable(group, name, dimension, values, long_name):
    variable = group.createVariable(name, str, (dimension,))
    for index, value in enumerate(values):
        variable[index] = str(value)
    variable.long_name = long_name


def _safe_name(name, taken):
    safe = re.sub(r"[^A-Za-z0-9_]", "_", name.split("[")[0].strip()) or "channel"
    safe = f"c_{safe}" if safe[0].isdigit() else safe
    candidate, count = safe, 1
    while candidate in taken:
        count += 1
        candidate = f"{safe}_{count}"
    taken.add(candidate)
    return candidate


def write_result(path, raw, fit, peak_list, config, checks=None, calibration_ions=None, selection=None, candidates=None,
                 evaluation=None, unexplained=None, alternatives=None, identities=None, formula_problems=None, neighbour_uncertainty=None):
    """Write the NetCDF result file for one raw file and return its path.

    ``alternatives`` are, for each peak, the other ions of the ion library that it
    could be as well (`library.Library.alternatives`), if a library was looked up,
    and ``identities`` what the tests of position and isotope ratio say about each
    peak (`identity.identify`). ``formula_problems`` says, per peak, why its formula
    cannot exist as written ("" if nothing speaks against it; `process.formula_problems`).

    ``raw`` is the open raw file, ``fit`` the result of `fit.fit_file`, ``peak_list``
    the fitted `peaklist.PeakList`, ``config`` the `config.Config` of the run and
    ``checks`` the optional list from `diagnostics.peak_checks`. ``calibration_ions``
    are the names of the calibration ions that were used (default: all of the
    settings), ``selection`` the `masscal.CalibrantSelection` they came from, if any,
    and ``candidates`` the names of the ions that were offered to it. With ``evaluation``
    (from `evaluation.evaluate`) the quality numbers of each peak and the checks are
    written too, with ``unexplained`` (from `diagnostics.unexplained_signal`) the
    places where signal was left over. The file then holds all that `fairtof.results`
    and the viewer need: nothing has to be computed from the raw file again.
    """
    path = Path(path)
    calibration_ions = tuple(config.calibration_ions if calibration_ions is None else calibration_ions)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = fit.peak_shape.model
    blocks = np.arange(0, len(fit.time), config.block)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as data:
        data.title = "Counts per second per ion from time-of-flight mass spectra"
        data.Conventions = "CF-1.8, ACDD-1.3"
        data.software_license = "GPL-3.0-or-later"
        for key, (attribute, _) in METADATA_SETTINGS.items():  # who answers for the data, as far as the settings say
            if key in config.metadata:
                data.setncattr(attribute, config.metadata[key])
        if len(fit.time):
            data.time_coverage_start, data.time_coverage_end = (str(fit.time[k])[:19] + "Z" for k in (0, -1))
        data.processing_level = "counts per second; not normalised to reagent ions, no background subtracted"
        data.software = f"fairtof {fairtof.__version__}"
        data.created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data.instrument = config.instrument
        data.reagent_ion = config.reagent_ion
        data.raw_file = raw.path.name
        data.raw_file_sha256 = raw.sha256()
        data.acquisition_software = raw.software
        data.settings_file = config.path.name
        data.settings = config.text
        data.peak_table = config.peak_table.name
        data.peak_table_sha256 = file_sha256(config.peak_table)
        data.peak_list_notes = "\n".join(peak_list.notes)
        if config.library:
            data.ion_library = "; ".join(f"{item.name} (sha256 {file_sha256(item)})" for item in config.library)
        data.calibration_ions = ", ".join(calibration_ions)
        data.peak_shape_ions = ", ".join(peak.name for peak in peak_list.peaks
                                         if np.any(np.isclose(model.masses, peak.mass, rtol=1e-7)))

        data.createDimension("time", len(fit.time))
        data.createDimension("peak", len(peak_list))
        data.createDimension("block", len(blocks))
        data.createDimension("calibration_ion", fit.calibration_residual_ppm.shape[1])
        data.createDimension("shape_ion", len(model.masses))
        data.createDimension("shape_point", len(model.grid))

        def variable(name, dimensions, values, units, long_name, **attributes):
            item = data.createVariable(name, "f8", dimensions, zlib=True, fill_value=np.nan)
            item[:] = values
            item.units, item.long_name = units, long_name
            item.setncatts(attributes)
            return item

        seconds = (fit.time - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
        variable("time", ("time",), seconds, "seconds since 1970-01-01 00:00:00 UTC", "start of each spectrum",
                 standard_name="time", calendar="proleptic_gregorian")
        variable("cps", ("time", "peak"), fit.cps, "s-1", "ions per second in the main peak of each ion",
                 ancillary_variables="cps_uncertainty",
                 comment="Isotope peaks are accounted for but not added in. A listed isotope peak that is tied (see peak_tied_to) "
                         "is its main peak times the natural isotope ratio. Values are not forced to be positive.")
        variable("cps_uncertainty", ("time", "peak"), fit.sigma, "s-1", "uncertainty of cps from ion counting alone")
        _text_variable(data, "peak_name", "peak", peak_list.names, "name of the peak")
        _text_variable(data, "peak_formula", "peak", [p.formula for p in peak_list.peaks], "ion formula")
        variable("peak_mass", ("peak",), peak_list.masses, "Th", "m/z used for the fit")
        if formula_problems is not None:
            _text_variable(data, "peak_formula_problem", "peak", list(formula_problems),
                           "why the formula of the peak cannot exist as written; empty if nothing speaks against it")
            variable("peak_reported", ("peak",), [0.0 if problem else 1.0 for problem in formula_problems], "1",
                     "1 if the signal of the peak is reported under its formula, 0 if not",
                     comment="A peak whose formula cannot exist (see peak_formula_problem) is fitted, so that its neighbours stay "
                             "right, and its signal is real, but it does not belong to the formula it is listed with: "
                             "leave it out of anything passed on.")
        variable("peak_separation", ("peak",), fit.separation, "1",
                 "distance to the nearest fitted peak in peak widths (FWHM)")
        variable("peak_uncertainty_inflation", ("peak",), fit.inflation, "1",
                 "factor by which neighbouring peaks enlarge the uncertainty")
        if neighbour_uncertainty is not None:
            share, values = neighbour_uncertainty
            variable("peak_neighbour_uncertainty", ("peak",), values, "s-1",
                     "what the flanks of the peaks beside it leave open of the file mean of the peak", flank_share=float(share),
                     comment="The peak shape is not exact: beside a peak the fit is off by a share of the signal fitted there "
                             "(flank_share, measured in this file as the share that 68 % of such places stay below). This is that "
                             "share of the signal of the other peaks fitted within 1.5 peak widths of the peak: zero for a peak "
                             "that stands alone, large for a small peak under the flank of a much larger one. It is not part of "
                             "cps_uncertainty, which is from ion counting alone, and it is no scatter in time: it is the same "
                             "share of the neighbours in every spectrum.")
        if fit.set_to_zero is not None:
            variable("peak_set_to_zero", ("peak",), fit.set_to_zero, "1",
                     "share of the spectra in which the peak was held at zero",
                     comment="A peak cannot hold fewer than no ions. Where the fit gave a peak a signal below zero by more than "
                             "fit.negative_sigmas times its uncertainty (judged on the mean of each block of spectra), the peak "
                             "was held at zero and the other peaks were fitted without it. Its uncertainty there is that of the "
                             "fit with it: what could have been told of it. A peak below zero within its uncertainty is left "
                             "as fitted, so that averages of weak signals are not too large.")
        _text_variable(data, "peak_tied_to", "peak", [peak_list.names[k] if k >= 0 else "" for k in fit.tied_to],
                       "main peak this isotope peak is tied to at the natural isotope ratio; empty if fitted freely")
        if alternatives is not None:
            _text_variable(data, "peak_alternatives", "peak", [alternatives_text(found) for found in alternatives],
                           "other ions of the ion library within one peak width that have no peak of their own: at this "
                           "resolution the peak holds their signal too; empty if there is none")
        if identities is not None:
            for name, field, units, text in [
                    ("peak_position_uncertainty", "position_sigma_ppm", "ppm", "uncertainty of the measured position (peak_mass_error): counting and mass axis"),
                    ("peak_isotope_ratio", "isotope_ratio", "1", "measured ratio of the isotope peak to the peak; missing if it could not be measured"),
                    ("peak_isotope_ratio_uncertainty", "isotope_sigma", "1", "uncertainty of that ratio"),
                    ("peak_isotope_step", "isotope_step", "1", "how many units above the peak the measured isotope peak lies; 0 if none was measured")]:
                variable(name, ("peak",), [float(getattr(item, field)) for item in identities], units, text)
            variable("peak_isotope_ratio_expected", ("peak",),
                     [item.listed.expected_ratio if item.listed is not None else np.nan for item in identities], "1",
                     "isotope ratio that the formula of the peak gives at that step")
            _text_variable(data, "peak_identity", "peak", [item.text for item in identities],
                           "what measured position and isotope ratio say about which ion the peak is, the other ions of the "
                           "library at this place included; empty if neither could be measured")
            _text_variable(data, "peak_isotope_note", "peak", [item.isotope_note for item in identities],
                           "why the isotope ratio was not measured; empty if it was")
        if checks is not None:
            _text_variable(data, "peak_remarks", "peak", ["; ".join(c.remarks) for c in checks],
                           "doubts about the peak from the review of this file; empty if none")
            variable("peak_not_trusted", ("peak",), [float(any(remark.startswith("not to be trusted") for remark in c.remarks)) for c in checks], "1",
                     "1 if a check of this file speaks against the peak being the ion of its formula (position, isotope ratio, "
                     "or the echo of a strong peak; the reason is in peak_remarks): the value is given, and not to be trusted")

        variable("block_start", ("block",), seconds[blocks], "seconds since 1970-01-01 00:00:00 UTC",
                 f"start of each block of {config.block} spectra used for calibration and baseline")
        variable("calibration_residual", ("block", "calibration_ion"), fit.calibration_residual_ppm, "ppm",
                 "mass error of each calibration ion after calibrating the block")
        _text_variable(data, "calibration_ion_formula", "calibration_ion", calibration_ions, "calibration ion used in this file")
        if selection is not None:
            candidates = list(config.calibration_ions if candidates is None else candidates)
            data.createDimension("calibration_candidate", len(candidates))
            _text_variable(data, "calibration_candidate_name", "calibration_candidate", candidates,
                           "peak offered as calibration ion: named in the settings or taken from the peak list")
            variable("calibration_candidate_mass", ("calibration_candidate",), selection.masses, "Th", "m/z of the candidate")
            variable("calibration_candidate_used", ("calibration_candidate",), selection.used.astype("i1"), "1",
                     "1 if the ion qualified as calibration ion in this file, else 0")
            _text_variable(data, "calibration_candidate_remark", "calibration_candidate", selection.remark,
                           "why the ion did not qualify; empty if used")
            variable("calibration_candidate_offset", ("calibration_candidate",), selection.offset_ppm, "ppm",
                     "median distance of the ion from the mass axis of the ions used")
            variable("calibration_candidate_ions", ("calibration_candidate",), selection.ions, "1",
                     "median number of ions in the peak per block")
            variable("calibration_candidate_resolution", ("calibration_candidate",), selection.resolution, "1",
                     "m/z divided by peak width (FWHM) of the ion")
        if fit.calibration_parameters is not None:
            data.calibration_model = fit.calibration_model
            for column, (name, text) in enumerate([("p1", "factor"), ("p2", "offset in bins"), ("p3", "exponent")]):
                variable(f"calibration_{name}", ("block",), fit.calibration_parameters[:, column], "1",
                         f"mass axis of each block, bin = p1 * (m/z)^p3 + p2: {text}")
            variable("calibration_ion_mass", ("calibration_ion",), fit.calibrant_masses, "Th", "m/z of the calibration ions used")
            variable("calibration_ion_bin", ("block", "calibration_ion"), fit.calibrant_bins, "1",
                     "bin at which each calibration ion was located in each block")
        if fit.followed is not None:
            data.createDimension("followed_ion", len(fit.followed))
            data.createDimension("axis_node", fit.calibration_nodes.shape[1])
            variable("followed_ion_mass", ("followed_ion",), fit.followed[:, 0], "Th",
                     "m/z of the ions outside the mass range of the calibration ions through which the mass axis passes")
            variable("followed_ion_offset", ("followed_ion",), fit.followed[:, 1], "ppm",
                     "distance of each of these ions from the mass axis of the calibration ions, median over the file")
            variable("calibration_node_bin", ("block", "axis_node"), fit.calibration_nodes, "1",
                     "bins of the mass axis bin = p1 * (m/z)^p3 + p2 at which it is shifted to pass through these ions")
            variable("calibration_node_shift", ("block", "axis_node"), fit.calibration_shifts, "1",
                     "shift in bins added at these nodes; interpolated between them, zero at the outermost calibration ions, "
                     "unchanged beyond the first and last node")
        data.createDimension("baseline_node", len(fit.baseline_masses))
        variable("baseline_mass", ("baseline_node",), fit.baseline_masses, "Th", "m/z at which the baseline is given")
        variable("baseline", ("block", "baseline_node"), fit.baseline_nodes / fit.units_per_ion, "1",
                 "baseline of each block in ions per bin and spectrum; between the nodes it is interpolated on the bin axis")
        # File averages on the bin axis of the first block, for a look at the fit of any peak.
        data.createDimension("bin", len(fit.mean_spectrum))
        # The values below are stored in ions; counts_to_cps of the raw file is per unit of the raw spectrum.
        data.counts_to_cps = float(fit.counts_to_cps * fit.units_per_ion)
        for name, values, text in [("average_spectrum", fit.mean_spectrum, "measured signal"),
                                   ("average_baseline", fit.mean_baseline, "baseline"),
                                   ("average_fit", fit.mean_model, "fitted peaks, isotope peaks included, without baseline")]:
            item = data.createVariable(name, "f4", ("bin",), zlib=True, complevel=4, least_significant_digit=4)
            item[:] = values / fit.units_per_ion
            item.units, item.long_name = "1", f"file average of the {text}, in ions per bin and spectrum"
            item.comment = ("Each block was shifted onto the bin axis of the first block before averaging. "
                            "m/z of a bin: ((bin - average_p2) / average_p1)^(1 / average_p3); times counts_to_cps gives ions per second. "
                            "If average_node_bin is given, first take from the bin the shift interpolated between "
                            "average_node_bin + average_node_shift.")
        data.average_p1, data.average_p2, data.average_p3 = (float(v) for v in (fit.calibration.p1, fit.calibration.p2, fit.calibration.p3))
        if len(fit.calibration.nodes):
            data.average_node_bin, data.average_node_shift = np.array(fit.calibration.nodes), np.array(fit.calibration.shifts)
        if evaluation is not None:
            columns = [("peak_mass_error", "mass_error_ppm", "ppm", "measured position minus listed m/z (strong, separate peaks that were not calibration ions)"),
                       ("peak_resolution_measured", "resolution", "1", "measured m/z divided by peak width (same peaks)"),
                       ("peak_resolution_assumed", "resolution_assumed", "1", "m/z divided by peak width as used in the fit"),
                       ("peak_share_not_reproduced", "misfit", "1", "share of the signal within 1.5 peak widths that the fit does not reproduce, beyond counting noise"),
                       ("peak_share_left_over", "leftover", "1", "net difference between signal and fit in the same range, as a share of the signal"),
                       ("peak_baseline_share", "baseline_share", "1", "baseline under the peak relative to the signal in the same range"),
                       ("peak_scatter_over_uncertainty", "noise_ratio", "1", "scatter of the time series divided by the counting uncertainty")]
            for name, field, units, text in columns:
                variable(name, ("peak",), [getattr(p, field) for p in evaluation.peaks], units, text)
            variable("peak_position_measured", ("peak",), [float(p.independent) for p in evaluation.peaks], "1",
                     "1 if the peak is strong and separate enough for its position and width to be measured, else 0")
            data.delivery = delivery_status(evaluation.checks)
            data.createDimension("check", len(evaluation.checks))
            for name, field, text in [("check_step", "step", "processing step the check belongs to"), ("check_question", "question", "what was tested"),
                                      ("check_result", "result", "what was found"), ("check_limit", "limit", "limit applied")]:
                _text_variable(data, name, "check", [getattr(c, field) for c in evaluation.checks], text)
            variable("check_passed", ("check",), [np.nan if c.passed is None else float(c.passed) for c in evaluation.checks], "1",
                     "1 within the limit, 0 outside, missing if it could not be tested")
            data.createDimension("unit_mass", len(evaluation.unit_mass))
            variable("unit_mass", ("unit_mass",), evaluation.unit_mass, "Th", "whole-number m/z with significant signal")
            variable("unit_mass_signal", ("unit_mass",), evaluation.unit_signal, "s-1", "signal at this unit mass")
            variable("unit_mass_share_not_reproduced", ("unit_mass",), evaluation.unit_misfit, "1",
                     "share of that signal the fit does not reproduce, beyond counting noise")
            variable("unit_mass_listed", ("unit_mass",), evaluation.unit_listed.astype(float), "1", "1 if the peak list has a peak at this unit mass")
            if evaluation.unit_source is not None:
                variable("unit_mass_source_ion", ("unit_mass",), evaluation.unit_source.astype(float), "1",
                         "1 if an ion from the ion source (settings: source_ions) lies at this unit mass, or such ions and "
                         "their isotope peaks hold more of its signal than the limit source_share")
                variable("peak_source_ion", ("peak",), evaluation.source_related.astype(float), "1",
                         "1 if the peak is an ion from the ion source (settings: source_ions) or one of their isotope peaks")
                variable("peak_source_share", ("peak",), evaluation.source_share, "1",
                         "share of the fitted signal at the unit mass of the peak that the ions from the ion source and their isotope peaks hold")
                variable("peak_beside_source", ("peak",), evaluation.beside_source.astype(float), "1",
                         "1 if the peak is no ion from the ion source but stands beside them (peak_source_share above the limit): "
                         "its value is uncertain and it takes no part in the checks that decide on delivery")
            if evaluation.leave_one_out_ppm is not None:
                variable("calibration_leave_one_out", ("block", "calibration_ion"), evaluation.leave_one_out_ppm, "ppm",
                         "mass error of each calibration ion when the mass axis of the block is fitted without it")
        if unexplained is not None:
            data.createDimension("unexplained", len(unexplained))
            variable("unexplained_mass", ("unexplained",), [u.mass for u in unexplained], "Th", "m/z of signal the fit left over")
            variable("unexplained_cps", ("unexplained",), [u.cps for u in unexplained], "s-1", "its size as a file average")
            variable("unexplained_cps_uncertainty", ("unexplained",), [u.sigma for u in unexplained], "s-1", "counting uncertainty of that")
            _text_variable(data, "unexplained_suggestions", "unexplained",
                           [suggestion_text(u) for u in unexplained],
                           "what the signal may be: table rows that are switched off, isotope peaks, formulas that fit "
                           "(marked 'library' if the ion library of the settings holds the ion)")
        variable("shape_ion_mass", ("shape_ion",), model.masses, "Th", "m/z of the ions that define the peak shape")
        variable("shape_ion_resolution", ("shape_ion",), model.resolutions, "1", "m/z divided by peak width (FWHM)")
        variable("shape_axis", ("shape_point",), model.grid, "1", "distance from the peak centre in peak widths (FWHM)")
        variable("shape", ("shape_ion", "shape_point"), [s.values for s in model.shapes], "1",
                 "peak shape of each shape ion, relative to its apex")

        channels = raw.traces()
        if channels:
            instrument = data.createGroup("instrument")
            taken = set()
            for group_name, group in channels.items():
                for name, values in group.items():
                    if len(values) != len(fit.time):
                        continue
                    item = instrument.createVariable(_safe_name(f"{group_name}_{name}", taken), "f8", ("time",), zlib=True)
                    item[:] = values
                    item.long_name = f"{group_name}: {name}"
    return path


def suggestion_text(item):
    """Return what a `diagnostics.Unexplained` may be, as the result file says it (read back by `trial.proposals`)."""
    return "; ".join(filter(None, [
        f"echo of {item.echo_of} (the same delay in flight time as after the other strong peaks)" if item.echo_of else "",
        ", ".join(f"switched off in the table: {name}" for name in item.switched_off),
        ", ".join(f"isotope peak of {name}" for name in item.isotope_of),
        ", ".join(f"{formula} ({ppm:+.0f} ppm{', library' if n < item.known else ''})"
                  for n, (formula, _, ppm) in enumerate(item.formulas))]))


def write_unexplained(path, report):
    """Write the list from `diagnostics.unexplained_signal` as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["mass", "cps", "cps_uncertainty", "nearest_fitted_peak", "distance_fwhm", "switched_off_in_table",
                      "isotope_peak_of", "candidate_formulas_ppm", "echo_of"])
        for item in report:
            out.writerow([f"{item.mass:.4f}", f"{item.cps:.4g}", f"{item.sigma:.2g}", item.nearest,
                          f"{item.distance_fwhm:.1f}", ", ".join(item.switched_off), ", ".join(item.isotope_of),
                          ", ".join(f"{formula} ({ppm:+.0f}{', library' if n < item.known else ''})"
                                    for n, (formula, _, ppm) in enumerate(item.formulas)), item.echo_of])
    return Path(path)


def write_peak_checks(path, checks, alternatives=None, identities=None):
    """Write the list from `diagnostics.peak_checks` as a CSV file; ``alternatives`` as for `write_result`."""
    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["name", "mass", "mean_cps", "mean_cps_uncertainty", "separation_fwhm", "uncertainty_inflation",
                      "nearest_fitted_peak", "correlation_with_it", "remarks"]
                     + (["library_ions_within_one_peak_width"] if alternatives is not None else [])
                     + (["tests_of_identity", "isotope_ratio_not_measured_because"] if identities is not None else []))
        for k, c in enumerate(checks):
            out.writerow([c.name, f"{c.mass:.5f}", f"{c.mean_cps:.4g}", f"{c.mean_sigma:.2g}", f"{c.separation:.2f}",
                          f"{c.inflation:.2f}", c.neighbour, "" if np.isnan(c.correlation) else f"{c.correlation:.2f}",
                          "; ".join(c.remarks)] + ([alternatives_text(alternatives[k])] if alternatives is not None else [])
                         + ([identities[k].text, identities[k].isotope_note] if identities is not None else []))
    return Path(path)


def write_evaluation(path, evaluation):
    """Write the per-peak numbers of `evaluation.evaluate` as a CSV file."""
    def number(value, pattern):
        return "" if np.isnan(value) else format(value, pattern)

    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["name", "mass", "mean_cps", "separation_fwhm", "position_measured", "mass_error_ppm", "resolution_measured",
                      "resolution_assumed", "share_not_reproduced", "share_net_left_over", "baseline_share",
                      "scatter_over_uncertainty"])
        for p in evaluation.peaks:
            out.writerow([p.name, f"{p.mass:.5f}", f"{p.mean_cps:.4g}", f"{p.separation:.2f}", "yes" if p.independent else "no",
                          number(p.mass_error_ppm, ".1f"), number(p.resolution, ".0f"), f"{p.resolution_assumed:.0f}",
                          number(p.misfit, ".3f"), number(p.leftover, "+.3f"), number(p.baseline_share, ".3g"),
                          number(p.noise_ratio, ".2f")])
    return Path(path)
