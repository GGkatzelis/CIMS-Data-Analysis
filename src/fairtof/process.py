"""One raw file from start to finish, as set out in a settings file."""

from __future__ import annotations

import time
import warnings
from contextlib import nullcontext
from datetime import datetime, timezone
from dataclasses import dataclass, replace
from pathlib import Path

import netCDF4
import numpy as np

import fairtof

from fairtof.diagnostics import echo_check, find_echo, peak_checks, unexplained_signal
from fairtof.evaluation import delivery_status, evaluate, formula_check
from fairtof.export import write_evaluation, write_peak_checks, write_result, write_unexplained
from fairtof.fit import fit_file
from fairtof.identity import identify, isotope_check, neighbour_remark, neighbour_uncertainty
from fairtof.history import compare, history_path, log_run, read_history, summary, update_history
from fairtof.io import TofDaqFile
from fairtof.library import read_library
from fairtof.masscal import coarse_calibration, select_calibrants
from fairtof.peaklist import PeakList, formula_problem, ion_mass, read_peak_table


@dataclass(frozen=True)
class Processed:
    """What `process_file` produced: the files written and a few numbers for a log line."""

    result: Path
    review_files: tuple
    n_spectra: int
    n_peaks: int
    seconds: float
    worst_calibration_ppm: float
    n_doubtful: int
    n_unexplained: int
    checks: tuple = ()
    n_calibration_ions: int = 0
    n_calibration_candidates: int = 0
    delivery: str = ""  # `evaluation.delivery_status` of the checks
    time_resolution: float = float("nan")  # seconds from one spectrum to the next (median)


def load_peak_list(config):
    """Return the `peaklist.PeakList` of a run: the table plus extra ions and calibration ions."""
    table = read_peak_table(config.peak_table, config.peak_table_mode)
    hidden = [p for p in table.peaks if any(low <= p.mass <= high for low, high in config.blanked)]
    if hidden:  # no peak can be fitted where the instrument suppresses the signal
        notes = tuple(f"{p.name} not fitted: m/z {p.mass:.3f} lies in a blanked mass range" for p in hidden)
        table = PeakList(tuple(p for p in table.peaks if p not in hidden), table.notes + notes, table.unused)
    return table.with_ions(list(config.extra_ions) + list(config.calibration_ions))


def formula_problems(config, peak_list):
    """Return, per peak, why its formula cannot exist as written ("" if nothing speaks against it).

    The test is `peaklist.formula_problem` with the limits of [formulas] in the settings. A peak
    without a readable formula has no formula to report and is named as such. Ions named in the
    settings (extra ions, calibration ions, ions from the ion source and 'keep' in [formulas]) are
    not tested: whoever wrote them there vouches for them.
    """
    named = list(config.extra_ions) + list(config.calibration_ions) + list(config.source_ions) + list(config.keep_formulas)
    vouched = np.array([ion_mass(ion) for ion in named])
    problems = []
    for peak in peak_list.peaks:
        try:
            if abs(ion_mass(peak.formula) / peak.mass - 1.0) < 1e-6 and np.any(np.isclose(vouched, peak.mass, rtol=1e-7)):
                problems.append("")
            else:
                problems.append(formula_problem(peak.formula, config.max_attached, config.radical_ions))
        except ValueError:
            problems.append("no formula that can be read")
    return problems


def tied_peaks(config, peak_list):
    """Return which listed isotope peaks are tied to their main peak (see `PeakList.tied_isotopes`), or None.

    Ions named in the settings (extra ions, calibration ions) are always fitted freely.
    """
    if not config.tie_listed_isotopes:
        return None
    return peak_list.tied_isotopes([ion_mass(ion) for ion in config.extra_ions + config.calibration_ions])


def open_raw(raw_path, config):
    """Open a raw file. With ``coarse_search_ppm`` in the settings, the calibration ions named there
    give the first mass axis in place of the recorder's own calibration (`masscal.coarse_calibration`)."""
    raw = TofDaqFile(raw_path)
    if config.coarse_search_ppm > 0:
        try:
            axis, _, _ = coarse_calibration(raw, [ion_mass(ion) for ion in config.calibration_ions], config.coarse_search_ppm, config.block)
        except Exception:
            raw.close()
            raise
        raw.first_guess = (axis.p1, axis.p2)
    return raw


def calibration_candidates(config, peak_list, tied=None):
    """Return the indices in ``peak_list`` of the ions offered as calibration ions.

    First the ions named in the settings, in that order. With ``use_peak_list``
    every other peak follows whose mass is that of its formula and which is fitted
    on its own (not tied to a main peak); `masscal.select_calibrants` then decides
    which of them are fit for the purpose in a given file.
    """
    masses = peak_list.masses
    chosen = [int(np.argmin(np.abs(masses - ion_mass(ion)))) for ion in config.calibration_ions]
    if config.use_peak_list:
        for index, peak in enumerate(peak_list.peaks):
            try:
                trusted = abs(ion_mass(peak.formula) / peak.mass - 1.0) < 1e-6
            except ValueError:
                trusted = False
            if trusted and index not in chosen and (tied is None or tied[index] is None):
                chosen.append(index)
    return chosen


def result_path(raw_path, config, output_directory=None):
    """Return where the result of ``raw_path`` is written."""
    raw_path = Path(raw_path)
    directory = output_directory or config.output_directory or raw_path.parent
    return Path(directory) / f"{raw_path.stem}.fairtof.nc"


def process_file(raw_path, config, output_directory=None, report=None, turn=None):
    """Process one raw file and write its result (and review) files; return a `Processed`.

    ``report`` switches the quality report (see `fairtof.report`) on or off; None
    leaves it to the settings. ``turn`` is given where several files are processed
    at once (`fairtof.cli`): entered, it waits until the files before this one have
    been put into the instrument history, so that each file is compared with the same
    files as when they are processed one after the other.
    """
    turn = nullcontext() if turn is None else turn
    started = time.perf_counter()
    peak_list = load_peak_list(config)
    target = result_path(raw_path, config, output_directory)
    tied = tied_peaks(config, peak_list)
    candidates = calibration_candidates(config, peak_list, tied)
    names, masses = [peak_list.names[k] for k in candidates], peak_list.masses[candidates]
    listed = len(config.calibration_ions)  # the first candidates are those named in the settings
    shape_masses = np.array([ion_mass(ion) for ion in config.shape_ions])
    with open_raw(raw_path, config) as raw:
        calibration_ions, selection, reject_ppm, own_shape, pooled, lend, followed, widths = tuple(names), None, None, (), False, {}, None, ()
        if config.select_calibrants:
            # Ions named in the settings that do not qualify and lie outside the mass range of those that do
            # are followed by the mass axis one by one, if they are present and strong (`masscal.follow`).
            selection = select_calibrants(raw, masses, config.block, config.calibration_model, config.search_ppm,
                                          min_ions=config.min_ions, max_offset_ppm=config.max_offset_ppm,
                                          follow=np.arange(len(masses)) < listed if config.follow_outside else None)
            if selection.followed is not None and selection.followed.any():
                followed = np.column_stack([masses[selection.followed], selection.offset_ppm[selection.followed]])
            reject_ppm = 3.0 * config.max_offset_ppm  # for single blocks in which a chosen ion is missing
            calibration_ions = tuple(name for name, used in zip(names, selection.used) if used)
            if config.shape_ions_given:
                # The peak shape needs a clean peak, not one that sits exactly on the mass axis.
                shape_masses = np.array([m for m in shape_masses if np.any(selection.sound & np.isclose(masses, m, rtol=1e-7))])
            else:  # the ions used; those named in the settings if any of them is, because they were chosen as clean
                named = masses[:listed][selection.used[:listed]]
                shape_masses = named if len(named) else masses[selection.used]
            # A peak with more ions per extraction than the detector takes one by one (settings, [peak_shape]
            # max_ions_per_extraction) has another shape than all others: wider, with longer tails. It must not give
            # the shape of other peaks. It keeps the shape and width measured on itself, and so do the ions named
            # for that ([peak_shape] own), if they are present and strong.
            apart = np.array([ion_mass(ion) for ion in config.own_shape_ions])
            is_apart = np.array([np.any(np.isclose(apart, m, rtol=1e-7)) for m in masses], dtype=bool)
            extractions = getattr(raw, "extractions_per_spectrum", None)
            if extractions:
                with np.errstate(invalid="ignore"):
                    rate = selection.ions / (min(config.block, raw.n_spectra) * extractions)  # ions per extraction
                    strong = ~is_apart & (rate > config.max_ions_per_extraction)
                # An isotope peak of such an ion that is itself below the limit is a peak like any other.
                lend = {float(m): config.max_ions_per_extraction / float(r) for m, r in zip(masses[strong], rate[strong])}
                is_apart |= strong
            if followed is not None:
                # Outside the mass range of the ions used the peak is as untested as the mass axis (seen: resolution
                # 4900 at m/z 18 and 19 where the line through the others gives 7700, and another shape). A followed
                # ion keeps the shape measured on itself; unless it is wide for being strong or was named to stand
                # apart, its width is also that of the peaks around it.
                widths = masses[selection.followed & ~is_apart]
                is_apart |= selection.followed
            own_shape = masses[is_apart & (selection.found >= 0.9) & (selection.ions >= config.min_ions)]
            others = np.array([m for m in shape_masses if not np.any(np.isclose(masses[is_apart], m, rtol=1e-7))])
            if len(others) == 0 and len(own_shape):
                # Every shape ion named keeps its shape to itself: the other ions used give the shape of the rest. They
                # were not chosen as free of neighbours, so one shape is taken as the median over all of them.
                others = masses[selection.used & ~is_apart]
                pooled = len(others) >= 2
            shape_masses = others if len(others) else shape_masses
            if len(shape_masses) == 0:
                raise ValueError("none of the peak-shape ions is present, strong and of normal width in this file")
        calibration_masses = masses if selection is None else masses[selection.used]
        satellites = peak_list.isotope_peaks(config.isotope_threshold, tied=tied)
        fit = fit_file(
            raw, peak_list.masses, calibration_masses, shape_masses=shape_masses,
            isotope_peaks=satellites, tied=tied,
            block=config.block, model=config.calibration_model, search_ppm=config.search_ppm,
            half_window=config.half_window, reject_ppm=reject_ppm, own_shape_masses=own_shape, pooled_shape=pooled,
            own_shape_lend=lend, followed=followed, width_masses=widths,
            negative_sigmas=config.negative_sigmas if np.isfinite(config.negative_sigmas) else None)
        review = config.review_limits
        checks = peak_checks(fit, peak_list.names, review["detection"], review["max_inflation"], review["follow_correlation"],
                             review["follow_distance"])
        if fit.set_to_zero is not None:  # said at the peak: where it was held at zero, and why
            checks = [replace(check, remarks=check.remarks + (
                f"held at zero in {max(100 * share, 1):.0f} % of the file: fitted clearly below zero there, so no such ion was found",))
                if share > 0 else check for check, share in zip(checks, fit.set_to_zero)]
        evaluation = evaluate(fit, peak_list, isotope_threshold=config.isotope_threshold, blanked=config.blanked,
                              source_masses=[ion_mass(ion) for ion in config.source_ions], limits=config.limits,
                              min_cps=config.checks["independent_min_cps"], min_separation=config.checks["independent_min_separation"])
        library = read_library(config.library) if config.library and config.review else None
        unexplained = (unexplained_signal(fit, peak_list, extra_elements=config.suggest_elements, blanked=config.blanked,
                                          max_attached=config.max_attached or 0,
                                          library=library, min_significance=review["significance"],
                                          min_fraction=review["min_fraction"], min_wing_fraction=review["wing_fraction"],
                                          tolerance_fwhm=review["formula_tolerance"]) if config.review else None)
        doubts = [[] for _ in peak_list.names]  # per peak, what speaks against it being the ion of its formula
        if unexplained is not None:  # small peaks at one delay in flight time after the strong ones: said where they show
            echoes = find_echo(fit, unexplained, peak_list.names, review["echo_share"], config.checks["independent_min_cps"],
                               int(review["echo_places"]), review["follow_correlation"])
            evaluation.checks.append(echo_check(echoes))
            after = {round(mass, 6): strong for echo in echoes for strong, mass, _ in echo.places}
            unexplained = [replace(item, echo_of=after.get(round(item.mass, 6), "")) for item in unexplained]
            for echo in echoes:
                for name, strong, together in echo.listed:
                    doubts[peak_list.names.index(name)].append(
                        f"at the place of the echo of {strong} ({echo.delay:.0f} bins after it, as after the other strong peaks; "
                        f"time series correlate {together:.2f}), it may be no ion of its own")
        alternatives = None
        if library is not None:  # what else each peak could be: library ions within one peak width without a peak of their own
            resolution = fit.peak_shape.model.resolution
            alternatives = [library.alternatives(mass, mass / float(resolution(mass)), peak_list.masses) for mass in peak_list.masses]
        # Which ion each peak is, as far as the file can say: measured position and isotope ratio against each candidate.
        identities = identify(fit, peak_list, evaluation, alternatives, satellites, review["identity_sigmas"],
                              review["isotope_significance"], config.checks["isotope_ratio"], review["wing_fraction"], config.blanked,
                              config.checks["mass_error_ppm"])
        beside = evaluation.beside_source
        if beside.any():  # said at the peak itself, with the other remarks
            checks = [replace(check, remarks=check.remarks + (f"beside an ion from the ion source ({100 * share:.0f} % of the signal "
                                                              "at this unit mass is theirs): uncertain",)) if flagged else check
                      for check, flagged, share in zip(checks, beside, evaluation.source_share)]
        # Not judged by their isotopes: the ions from the ion source, the peaks beside them, and peaks at the place of an echo.
        apart = np.array([bool(doubt) for doubt in doubts]) | beside
        if evaluation.source_related is not None:
            apart = apart | evaluation.source_related
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a peak outside the recorded mass range has no value at all
            mean_cps = np.nanmean(fit.cps, axis=0)
        evaluation.checks.append(isotope_check(identities, config.checks["isotope_ratio"], apart=apart, signal=mean_cps,
                                               most=config.checks["doubtful_share"]))
        for k, (item, peak, out) in enumerate(zip(identities, evaluation.peaks, apart)):
            if peak.independent and abs(peak.mass_error_ppm) > config.checks["mass_error_ppm"]:
                doubts[k].append(f"its position is {peak.mass_error_ppm:+.0f} ppm from the mass of its formula")
            if item.isotope_step and item.listed.isotope == "does not fit" and not out:
                doubts[k].append(f"its isotope peak holds {100 * (item.isotope_ratio / item.listed.expected_ratio - 1):+.0f} % "
                                 "of the signal its formula needs")
        checks = [replace(check, remarks=check.remarks + ("not to be trusted: " + "; ".join(doubt),)) if doubt else check
                  for check, doubt in zip(checks, doubts)]
        open_share, left_open = neighbour_uncertainty(fit)  # said at a peak that is small beside what its neighbours leave open
        checks = [replace(check, remarks=check.remarks + (remark,)) if remark else check for check, remark in
                  zip(checks, (neighbour_remark(m, v, open_share, review["detection"]) for m, v in zip(mean_cps, left_open)))]
        problems = formula_problems(config, peak_list)
        evaluation.checks.append(formula_check(peak_list.names, problems, mean_cps))
        with turn:
            if config.history:  # compare with the files measured before on this instrument, then add this one
                numbers, start = summary(fit, evaluation, calibration_ions), str(fit.time[0])[:19]
                record = history_path(target.parent, config.instrument)
                evaluation.checks.extend(compare(numbers, start, read_history(record), Path(raw_path).name, config.changed))
            write_result(target, raw, fit, peak_list, config, checks, calibration_ions, selection, names, evaluation, unexplained,
                         alternatives, identities, problems, (open_share, left_open))
            if config.history:
                update_history(record, Path(raw_path).name, start, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                               f"fairtof {fairtof.__version__}", numbers)
        review_files, n_unexplained = (), 0
        stem = target.with_suffix("")
        if config.review:
            n_unexplained = len(unexplained)
            review_files = (write_unexplained(f"{stem}.unexplained.csv", unexplained),
                            write_peak_checks(f"{stem}.peak_checks.csv", checks, alternatives, identities),
                            write_evaluation(f"{stem}.evaluation.csv", evaluation))
        if config.report if report is None else report:
            from fairtof.fitpage import unit_fits, write_fits
            from fairtof.overview import file_summary, landing_html
            from fairtof.report import write_report  # needs matplotlib, which is optional

            # Every unit mass with its fitted peaks, on a page of its own beside the report.
            held = fit.set_to_zero if fit.set_to_zero is not None else np.zeros(len(problems))
            notes = ["not reported: formula cannot exist" if problem else "not to be trusted" if doubt
                     else "held at zero: fitted clearly below zero" if share >= 1.0 else ""
                     for problem, doubt, share in zip(problems, doubts, held)]
            lost = {int(mass): float(share) for mass, share in zip(evaluation.unit_mass, evaluation.unit_misfit)}
            fits = write_fits(f"{stem}.fits.html", Path(raw_path).name,
                              unit_fits(fit, peak_list, satellites, tied, config.half_window, notes, lost), config.limits["misfit"])
            review_files += (fits, write_report(f"{stem}.report.html", Path(raw_path).name, fit, peak_list, evaluation,
                                                calibration_ions, unexplained, checks, names, selection,
                                                landing_html(file_summary(target)), fits.name))
        residual = fit.calibration_residual_ppm
        worst = float(np.nanmax(np.abs(residual))) if np.any(np.isfinite(residual)) else float("nan")
        step = float(np.median(np.diff(fit.time)) / np.timedelta64(1, "s")) if len(fit.time) > 1 else float("nan")
        n_spectra, n_bins = raw.n_spectra, len(fit.mean_spectrum)
    seconds = time.perf_counter() - started
    with netCDF4.Dataset(target, "a") as data:  # known only now: how long it took
        data.processing_seconds = round(seconds, 1)
        data.time_resolution_seconds = step
    if config.history:  # trials and proposals are kept out of the run log as they are out of the history
        with getattr(turn, "writing", turn):                              # one line at a time where several files are processed at once
            log_run(target.parent, {
                "processed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "software": f"fairtof {fairtof.__version__}",
                "raw_file": Path(raw_path).name, "start": start, "spectra": n_spectra, "time_resolution_s": step,
                "bins_per_spectrum": n_bins, "peaks_fitted": len(peak_list), "library_ions": len(library) if library is not None else 0,
                "review": "yes" if config.review else "no", "report": "yes" if bool(review_files) and str(review_files[-1]).endswith(".html") else "no",
                "processing_seconds": seconds})
    return Processed(target, review_files, n_spectra, len(peak_list), seconds, worst,
                     sum(1 for check in checks if check.remarks), n_unexplained,
                     tuple(evaluation.checks), len(calibration_ions), len(names),
                     delivery_status(evaluation.checks), step)
