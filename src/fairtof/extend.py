"""A proposal for a longer peak list, made from the signal a fit left over.

The peak table is never changed. `propose` writes a copy of it with more peaks
into a folder of its own, with the reasons for each of them, for a person to look
through and take over what they agree with.

A peak is proposed only if it has a formula and a source for it, and only if a fit
with it is better than the fit without it:

1. Candidates. For each place of left-over signal (see
   `diagnostics.unexplained_signal`) the row of the peak table that is switched off
   at that mass, or else the nearest ion of the ion library (settings: ``library``).
   Formulas made up from the mass alone are not used. No candidate is taken for a
   place in the wing of a much larger peak: what is left there is a misfit of the
   shape of that peak.
   The limits of this and of step 3 are settings (section ``[extend]``, see `Limits`).
2. Trial. The file is processed again with all candidates (see `fairtof.trial`).
3. Verdict. A candidate is kept if the review of the trial has no remark on it
   (see `diagnostics.peak_checks`: detected, not negative, separable from its
   neighbours, no copy of a neighbour), if no neighbour became doubtful through it,
   and if its unit mass is reproduced better with it than without.

The three steps are repeated, because a peak that is fitted can uncover the next,
until nothing more is found.

A trial need not process the whole file. Mass axis, baseline and peak shape do not
depend on the peak list, and a new peak changes the fit only where it stands and
where its isotope peaks fall. So the trials fit only the unit masses concerned
(`local_trial`), which takes a fraction of the time. Isotope peaks of ions further
away than four unit masses below are left out of such a trial; what this neglects
is small against what is judged. The proposed table is then processed once in full,
every kept peak is judged again on that result, and one that does not stand there
is taken out. What is proposed depends on the file: on the signal
in it and on the resolution of the instrument. A proposal from one file is a
starting point; a peak that belongs in the list shows in other files too.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import fairtof
from fairtof import trial
from fairtof.config import load_config
from fairtof.diagnostics import peak_checks, unexplained_signal
from fairtof.evaluation import evaluate
from fairtof.export import suggestion_text
from fairtof.fit import fit_file
from fairtof.extend_report import write_across_report, write_proposal_report
from fairtof.library import alternatives_text, read_library
from fairtof.peaklist import PeakList, ion_mass
from fairtof.process import load_peak_list, open_raw, tied_peaks
from fairtof.results import Result

PROPOSAL_NAME, LIMITS_NAME = "proposal.csv", "proposal_limits.txt"
REPORT_NAME, ACROSS_NAME, ACROSS_REPORT_NAME = "proposal_report.html", "across_files.csv", "across_files_report.html"


@dataclass(frozen=True)
class Limits:
    """The numbers that decide a proposal. They are settings (section ``[extend]``), not part of the code.

    min_gain : a peak is kept only if the share of the signal at its unit mass that
        the fit does not reproduce falls by at least this (0.01: one percent of that signal).
    wing_ratio, wing_reach : no candidate is taken for left-over signal that has a
        fitted peak more than ``wing_ratio`` times its size within ``wing_reach`` peak widths.
    max_rounds : how often candidates are looked for again after peaks were added.
    """

    min_gain: float = 0.01
    wing_ratio: float = 300.0
    wing_reach: float = 6.0
    max_rounds: int = 4

    @classmethod
    def of(cls, config):
        """Return the limits a `config.Config` holds."""
        return cls(config.extend_min_gain, config.extend_wing_ratio, config.extend_wing_reach, config.extend_max_rounds)


@dataclass(frozen=True)
class Candidate:
    """One peak that was considered.

    change : the `trial.Change` (switch on a table row, or add a library ion).
    place, cps : m/z and size of the left-over signal it would explain.
    others : further rows of the table or ions of the library that fit the place as well.
    kept : True if it is part of the proposal.
    verdict : why it was kept or dropped.
    name, mass, fitted_cps : the peak in the trial ("" and nan if it was not fitted).
    unit_before, unit_after : share of the signal at its unit mass that the fit did
        not reproduce without it and with it.
    """

    change: trial.Change
    place: float
    cps: float
    others: tuple = ()
    kept: bool = False
    verdict: str = ""
    name: str = ""
    mass: float = float("nan")
    fitted_cps: float = float("nan")
    unit_before: float = float("nan")
    unit_after: float = float("nan")
    alike: tuple | None = None  # `Library.alternatives` of the peak: other library ions it could be; None: not looked up

    @property
    def identity(self):
        """How sure the formula of a proposed peak is, judged by what else the ion library knows at this place."""
        if self.alike is None:
            return ""
        if not self.alike:
            return "the only ion of the library within one peak width"
        return (f"ambiguous: {len(self.alike)} other ion{'s' if len(self.alike) > 1 else ''} of the library within one peak width "
                "without a peak of their own")


@dataclass(frozen=True)
class Proposal:
    """What `propose` made: the folder, the files in it and the candidates with their verdicts."""

    folder: Path
    table: Path | None
    result: Path | None
    candidates: tuple
    left: tuple
    before: Result
    after: Result
    limits: Limits = Limits()
    settings: Path | None = None  # the settings file and the raw file the proposal was made from
    raw_file: Path | None = None

    @property
    def kept(self):
        return [c for c in self.candidates if c.kept]


DONORS = 4  # unit masses below an evaluated one whose peaks are fitted along: their isotope peaks reach into it
REACH = 2   # unit masses above a new peak that are evaluated with it: where its isotope peaks fall


class Local:
    """The state of a file as `candidates` and `judge` need it: peaks, their review, unit masses, left-over signal.

    Made from a `results.Result` and then brought up to date for single unit masses
    by `local_trial`, without processing the whole file.
    """

    def __init__(self, result):
        self._width = result.fwhm
        self.names, self.masses = list(result.names), np.array(result.masses, dtype=float)
        # The doubts of the fit decide on a proposed peak (as in a local trial); which ion a peak is, is not judged here.
        self.mean_cps = np.array(result.mean_cps, dtype=float)
        self.remarks = [_of_the_fit(remark) for remark in result.remarks]
        self.unexplained = [dict(u) for u in result.unexplained]
        self.unit_mass = {key: np.array(values) for key, values in result.unit_mass.items()}

    def fwhm(self, mass):
        return self._width(mass)

    def index(self, name):
        return self.names.index(name)

    def updated(self, units, names, masses, mean_cps, remarks, unit_mass, unit_share, unexplained):
        """Return a copy in which everything at the unit masses ``units`` is replaced by what is given."""
        new = Local.__new__(Local)
        new._width = self._width
        units = np.array(sorted(units), dtype=float)
        stay = ~np.isin(np.floor(self.masses + 0.3), units)
        come = np.isin(np.floor(np.asarray(masses) + 0.3), units)
        merged = sorted([(self.masses[k], self.names[k], self.mean_cps[k], self.remarks[k]) for k in np.flatnonzero(stay)]
                        + [(masses[k], names[k], mean_cps[k], remarks[k]) for k in np.flatnonzero(come)])
        new.masses, new.names = np.array([item[0] for item in merged]), [item[1] for item in merged]
        new.mean_cps, new.remarks = np.array([item[2] for item in merged]), [item[3] for item in merged]
        new.unit_mass = {key: values.copy() for key, values in self.unit_mass.items()}
        for unit, share in zip(unit_mass, unit_share):
            at = np.flatnonzero(new.unit_mass["mass"] == unit)
            if unit in units and len(at):
                new.unit_mass["share_not_reproduced"][at[0]] = share
        new.unexplained = sorted([u for u in self.unexplained if np.floor(u["mass"] + 0.3) not in units] + list(unexplained),
                                 key=lambda u: -u["cps"])
        return new


class _Shape:
    """The peak shape of a result file in the form `fit.fit_file` takes it."""

    def __init__(self, model):
        self.model = model


def local_trial(raw_file, trial_settings, base, state, units, library=None):
    """Fit the unit masses ``units`` of ``raw_file`` with the peak table of ``trial_settings``; return the new `Local`.

    ``base`` is the `results.Result` of the file as it was processed first: its
    calibration ions and its peak shape are used again. ``state`` is the `Local`
    before the trial; all but the unit masses ``units`` is taken from it. Fitted are
    the peaks at these unit masses and at the `DONORS` unit masses below each.
    ``library`` is the ion library of the settings if it was read before (it is the
    same for every trial); without it the files are read again.
    """
    config = load_config(trial_settings)
    full = load_peak_list(config)
    units = sorted(int(unit) for unit in units)
    wanted = np.zeros(len(full.peaks), dtype=bool)
    for unit in units:
        wanted |= (full.masses >= unit - DONORS - 0.3) & (full.masses < unit + 0.7)
    part = PeakList(tuple(peak for peak, take in zip(full.peaks, wanted) if take), full.notes, full.unused)
    tied = tied_peaks(config, part)
    review, ranges = config.review_limits, [(unit - 0.3, unit + 0.7) for unit in units]
    with open_raw(raw_file, config) as raw:
        fit = fit_file(raw, part.masses, base.calibration_ion_masses, isotope_peaks=part.isotope_peaks(config.isotope_threshold, tied=tied),
                       tied=tied, block=config.block, model=config.calibration_model, search_ppm=config.search_ppm,
                       half_window=config.half_window, peak_shape=_Shape(base.shape),
                       reject_ppm=3.0 * config.max_offset_ppm if config.select_calibrants else None,
                       followed=None if base.followed_masses is None else np.column_stack([base.followed_masses, base.followed_offsets]))
    checks = peak_checks(fit, part.names, review["detection"], review["max_inflation"], review["follow_correlation"],
                         review["follow_distance"])
    quality = evaluate(fit, part, isotope_threshold=config.isotope_threshold, blanked=config.blanked, leave_one_out=False)
    if library is None and config.library:
        library = read_library(config.library)
    places = unexplained_signal(fit, part, extra_elements=config.suggest_elements, blanked=config.blanked, library=library,
                                min_significance=review["significance"], min_fraction=review["min_fraction"],
                                min_wing_fraction=review["wing_fraction"], tolerance_fwhm=review["formula_tolerance"], ranges=ranges,
                                max_attached=config.max_attached or 0)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(fit.cps, axis=0) if len(fit.cps) else np.full(len(part.peaks), np.nan)
    return state.updated(units, part.names, part.masses, mean, ["; ".join(check.remarks) for check in checks],
                         quality.unit_mass, quality.unit_misfit,
                         [dict(mass=u.mass, cps=u.cps, uncertainty=u.sigma, suggestions=suggestion_text(u)) for u in places])


def _of_the_fit(remark):
    """The remarks of a peak without the mark that it is not to be trusted: which ion a peak is, is not judged in a proposal."""
    return "; ".join(part for part in remark.split("; ") if not part.startswith("not to be trusted"))


def units_of(offered):
    """Return the unit masses that the candidates ``offered`` can change: their own and the `REACH` above."""
    units = set()
    for candidate in offered:
        try:
            mass = ion_mass(candidate.change.what)
        except ValueError:  # a row of the table: it lies at the left-over signal
            mass = candidate.place
        for own in {int(np.floor(mass + 0.3)), int(np.floor(candidate.place + 0.3))}:
            units |= {own + step for step in range(REACH + 1)}
    return units


def in_wing(result, mass, cps, limits=Limits()):
    """True if a fitted peak more than ``limits.wing_ratio`` times the size ``cps`` lies within ``limits.wing_reach`` peak widths of ``mass``."""
    near = np.abs(result.masses - mass) < limits.wing_reach * result.fwhm(mass)
    return bool(np.any(near & (np.nan_to_num(result.mean_cps) > limits.wing_ratio * cps)))


def candidates(result, done=(), limits=Limits()):
    """Return (candidates, places without one) for the left-over signal of ``result``.

    ``done`` holds the (action, what) of changes that were decided on before; they
    are not offered again, and the next row or ion that fits the place is taken in
    their stead. The places without a candidate come as (m/z, cps, why).
    """
    done, found, left = set(done), [], []
    for place in result.unexplained:
        mass, cps = place["mass"], place["cps"]
        offered = trial.proposals(place["suggestions"], f"{cps:.3g} cps unexplained at {mass:.4f}")
        on = [c for c in offered if c.action == "switch on"]
        known = [c for c in offered if c.action == "add" and "library" in c.reason]
        if "echo of" in place["suggestions"]:
            left.append((mass, cps, "the echo of a strong peak (the same delay in flight time as after the others): no ion"))
        elif in_wing(result, mass, cps, limits):
            left.append((mass, cps, "in the wing of a much larger peak"))
        elif on or known:
            fresh = [c for c in on + known if (c.action, c.what) not in done]
            if not fresh:
                left.append((mass, cps, "tried and not kept: " + ", ".join(str(c) for c in on + known)))
                continue
            done.add((fresh[0].action, fresh[0].what))
            found.append(Candidate(fresh[0], mass, cps, tuple(c.what for c in fresh[1:])))
        elif "isotope peak of" in place["suggestions"]:
            left.append((mass, cps, "at an isotope peak of a fitted ion: its ratio to that ion is not the natural one"))
        else:
            left.append((mass, cps, "no row of the table and no ion of the library at this mass"))
    return found, left


def verdict(remark, worse, before, after, min_gain=Limits.min_gain):
    """Return (kept, reason) for a candidate from what its trial showed.

    ``remark`` is the review's remark on the new peak ("" if none), ``worse`` the
    names of neighbours that the review finds doubtful only since it is there,
    ``before`` and ``after`` the share of the signal at its unit mass that the fit
    does not reproduce without and with it (nan if the signal there is too small
    to say).
    """
    if remark:
        return False, f"dropped: {remark}"
    if worse:
        return False, f"dropped: with it {', '.join(worse)} became doubtful"
    if not (np.isfinite(before) and np.isfinite(after)):
        return False, "dropped: too little signal at its unit mass to show that the fit is better with it"
    if before - after < min_gain:
        return False, (f"dropped: the fit of its unit mass is no better with it "
                       f"({before * 100:.1f} % not reproduced without, {after * 100:.1f} % with)")
    return True, f"kept: {before * 100:.1f} % of its unit mass not reproduced without it, {after * 100:.1f} % with it"


def _unit_share(result, mass):
    unit = result.unit_mass
    at = np.flatnonzero(unit["mass"] == np.floor(mass + 0.2)) if unit else []
    return float(unit["share_not_reproduced"][at[0]]) if len(at) else float("nan")


def judge(candidate, before, after, min_gain=Limits.min_gain):
    """Return ``candidate`` with the verdict that the trial result ``after`` gives it, compared with ``before``."""
    change = candidate.change
    if change.action == "switch on":
        new = [k for k, name in enumerate(after.names) if name == change.what and name not in before.names]
    else:
        mass = ion_mass(change.what)
        new = [k for k, name in enumerate(after.names) if abs(after.masses[k] / mass - 1.0) <= 1e-6 and name not in before.names]
    if not new:
        return Candidate(change, candidate.place, candidate.cps, candidate.others, False,
                         "dropped: not fitted (the ion is fitted already under another name, or lies in a blanked range)")
    k = new[0]
    mass, reach = float(after.masses[k]), 1.5 * after.fwhm(float(after.masses[k]))
    worse = [after.names[j] for j in range(len(after.names))
             if j != k and abs(after.masses[j] - mass) < reach and after.names[j] in before.names
             and _of_the_fit(after.remarks[j]) and not _of_the_fit(before.remarks[before.index(after.names[j])])]
    unit_before, unit_after = _unit_share(before, mass), _unit_share(after, mass)
    kept, reason = verdict(_of_the_fit(after.remarks[k]), worse, unit_before, unit_after, min_gain)
    return Candidate(change, candidate.place, candidate.cps, candidate.others, kept, reason, after.names[k], mass,
                     float(after.mean_cps[k]), unit_before, unit_after)


def propose(result_path, folder=None, limits=None, settings=None, raw_file=None, report=print, whole_file=False):
    """Make a proposal for a longer peak list from the result file ``result_path``; return a `Proposal`.

    The settings file and the raw file of the result are looked for near it (see
    `trial.find_nearby`) unless given. ``folder`` (default: a new folder
    ``<raw name>.proposal_N`` next to the result) receives the proposed peak table
    (`trial.TABLE_NAME`), settings that use it, the list of changes, the result of
    the file processed with it, and `PROPOSAL_NAME`: every candidate with its
    verdict and every place of left-over signal without one. ``report`` is called
    with a line of text after each step. If nothing can be proposed the folder
    holds only `PROPOSAL_NAME`, `LIMITS_NAME` and the report. The report
    (`REPORT_NAME`, see `fairtof.extend_report`) puts first what the proposal could
    not settle.

    ``limits`` (a `Limits`) are the numbers that decide; by default those of the
    section ``[extend]`` of the settings file. They are written to `LIMITS_NAME` in
    the folder, so that a proposal can be traced to the limits it was made with.

    The trials fit only the unit masses concerned and the result is confirmed on
    the whole file at the end (see the top of this module). ``whole_file=True``
    processes the whole file in every trial: several times slower, and free of the
    small neglect of the short way.
    """
    before = Result.open(result_path)
    settings = settings or trial.find_nearby(str(before.attributes.get("settings_file", "")), before.path.parent)
    raw_file = raw_file or trial.find_nearby(str(before.attributes.get("raw_file", "")), before.path.parent,
                                             before.attributes.get("raw_file_sha256"))
    if settings is None or raw_file is None:
        missing = "settings file" if settings is None else "raw file"
        raise ValueError(f"the {missing} of {before.path.name} was not found near it; give its path")
    if trial.settings_changed(before, settings):
        raise ValueError(f"{settings} is no longer the settings file {before.path.name} was made with; process the file again first")
    limits = limits or Limits.of(load_config(settings))
    folder = Path(folder) if folder is not None else trial.new_trial_folder(before.path, "proposal")
    current, accepted, judged, decided, left = (before if whole_file else Local(before)), [], [], set(), []

    known = load_config(settings).library
    library = read_library(known) if known else None

    def run(changes, where, state, units):
        trial_settings, _ = trial.write_trial(settings, changes, where)
        if whole_file:
            return Result.open(trial.run_trial(raw_file, trial_settings))
        return local_trial(raw_file, trial_settings, before, state, units, library)

    for number in range(1, limits.max_rounds + 1):
        offered, left = candidates(current, decided, limits)
        if not offered:
            break
        decided |= {(c.change.action, c.change.what) for c in offered}
        units = units_of(offered)
        tried = run(accepted + [c.change for c in offered], folder / "rounds" / f"{number}_tried", current, units)
        verdicts = [judge(c, current, tried, limits.min_gain) for c in offered]
        judged += verdicts
        good = [c.change for c in verdicts if c.kept]
        report(f"round {number}: {len(offered)} candidates tried, {len(good)} kept")
        if len(good) == len(offered):
            accepted, current = accepted + good, tried
        elif good:  # the kept ones without the dropped ones beside them
            accepted += good
            current = run(accepted, folder / "rounds" / f"{number}_kept", current, units)
    table = result = None
    after = before
    folder.mkdir(parents=True, exist_ok=True)
    if accepted and not whole_file:
        # The whole file with the proposed table: every kept peak must stand there too.
        after = Result.open(trial.run_trial(raw_file, trial.write_trial(settings, accepted, folder)[0]))
        again = {(c.change.action, c.change.what): judge(c, before, after, limits.min_gain) for c in judged if c.kept}
        fallen = {key for key, c in again.items() if not c.kept}
        judged = [again.get((c.change.action, c.change.what), c) if c.kept else c for c in judged]
        judged = [Candidate(c.change, c.place, c.cps, c.others, False, c.verdict.replace("dropped:", "dropped when the whole file was processed:"),
                            c.name, c.mass, c.fitted_cps, c.unit_before, c.unit_after)
                  if (c.change.action, c.change.what) in fallen else c for c in judged]
        report(f"whole file processed with the proposed table: {len(again) - len(fallen)} of {len(again)} peaks stand")
        if fallen:
            accepted = [change for change in accepted if (change.action, change.what) not in fallen]
            for old in (folder / trial.TABLE_NAME, after.path):
                old.unlink()
            after = Result.open(trial.run_trial(raw_file, trial.write_trial(settings, accepted, folder)[0])) if accepted else before
    elif accepted:
        trial.write_trial(settings, accepted, folder)
        after = Result.open(shutil.copy2(current.path, folder / current.path.name))
    if accepted:
        table, result = folder / trial.TABLE_NAME, after.path
        left = candidates(after, decided, limits)[1]
    current = after
    if library is not None:  # a better fit shows that there is signal, not which ion it is: name what else it could be
        judged = [replace(c, alike=library.alternatives(c.mass, after.fwhm(c.mass), after.masses)) if c.kept else c for c in judged]
    _write(folder / PROPOSAL_NAME, judged, left)
    (folder / LIMITS_NAME).write_text("\n".join([
        f"Proposal for {before.path.name}, made with fairtof {fairtof.__version__}",
        f"settings: {Path(settings).name}; the limits are those of its section [extend] unless given otherwise",
        "",
        f"min_gain = {limits.min_gain:g}     a peak is kept only if the share of its unit mass not reproduced falls by this",
        f"wing_ratio = {limits.wing_ratio:g}   no candidate where a fitted peak this many times larger lies within ...",
        f"wing_reach = {limits.wing_reach:g}     ... this many peak widths",
        f"max_rounds = {limits.max_rounds}     how often candidates were looked for again",
        "",
        "Fixed by the method, not by a limit: candidates come from switched-off rows of the peak table and from the",
        "ion library only; a peak with a remark of the review, or one that makes a neighbour doubtful, is not kept.",
        "",
        "A kept peak says that there is signal which the fit reproduces better with it. It does not say which ion it is:",
        "the column 'identity' marks as ambiguous every peak for which the ion library knows another ion within one peak",
        "width. Such a formula stands for the signal of all of them.",
        ""]), encoding="utf-8")
    done = Proposal(folder, table, result, tuple(judged), tuple(left), before, current, limits, Path(settings), Path(raw_file))
    write_proposal_report(folder / REPORT_NAME, done)
    return done


@dataclass(frozen=True)
class AcrossPeak:
    """One peak that is proposed from at least one of several files.

    what, mass : the row of the table or the ion, and its m/z.
    kept_in : names of the result files it is proposed from.
    not_in : (name, why) for the files it is not proposed from.
    listed_in : names of the files whose peak list has it already.
    cps : its size in the files it is proposed from.
    alike : other library ions it could be (see `Candidate.alike`), from the first of those files.
    """

    what: str
    mass: float
    kept_in: tuple
    not_in: tuple
    listed_in: tuple
    cps: tuple
    alike: tuple | None = None

    @property
    def stable(self):
        """True if every file either proposes the peak or has it in its peak list already."""
        return not self.not_in


@dataclass(frozen=True)
class AcrossFiles:
    """What `propose_across` made: the proposal of each file, the peaks compared, and the table of the stable ones.

    table : the peak table with the stable peaks (None if none was written; ``note`` says why).
    results : (before, after) for each file processed with that table.
    """

    folder: Path
    proposals: tuple
    peaks: tuple
    table: Path | None = None
    results: tuple = ()
    note: str = ""


def _same(mass, other):
    return abs(mass / other - 1.0) <= 1e-6


def _mass(candidate):
    """The m/z a candidate stands at: that of its peak if it was fitted, else that of its ion (nan for an unfitted table row)."""
    if np.isfinite(candidate.mass):
        return candidate.mass
    return ion_mass(candidate.change.what) if candidate.change.action == "add" else float("nan")


def across(proposals):
    """Compare the proposals of several files; return an `AcrossPeak` for each peak proposed from at least one, in order of m/z.

    Peaks are the same if they stand at the same m/z (within 1 ppm), whatever the
    tables of the files call them.
    """
    found = []
    for proposal in proposals:
        for candidate in proposal.kept:
            if not any(_same(candidate.mass, mass) for mass, _ in found):
                found.append((candidate.mass, candidate))
    peaks = []
    for mass, first in sorted(found, key=lambda item: item[0]):
        kept_in, not_in, listed_in, cps = [], [], [], []
        for proposal in proposals:
            name = proposal.before.path.name
            tried = [c for c in proposal.candidates if np.isfinite(_mass(c)) and _same(_mass(c), mass)]
            if any(c.kept for c in tried):
                kept_in.append(name)
                cps.append(next(c.fitted_cps for c in tried if c.kept))
            elif any(_same(mass, listed) for listed in proposal.before.masses):
                listed_in.append(name)
            elif tried:
                not_in.append((name, "tried, " + tried[-1].verdict))
            else:
                not_in.append((name, "no left-over signal that led to it"))
        peaks.append(AcrossPeak(first.change.what, float(mass), tuple(kept_in), tuple(not_in), tuple(listed_in), tuple(cps), first.alike))
    return peaks


def propose_across(result_paths, folder=None, limits=None, report=print, whole_file=False):
    """Make a proposal from each of several result files and compare them; return an `AcrossFiles`.

    A peak proposed from one file may be noise or a compound that was there only
    then. One that is proposed from every file, each judged on its own, is more to
    be trusted: such peaks are called stable. ``folder`` (default: a new folder
    ``<raw name>.across_N`` next to the first result) receives the proposal of each
    file in a folder of its own, the comparison (`ACROSS_NAME`) and a report. If
    all files were processed with the same settings, the stable peaks are also
    written as one peak table, and each file is processed with it.
    """
    paths = [Path(path) for path in result_paths]
    if len(paths) < 2 or len({path.resolve() for path in paths}) < len(paths):
        raise ValueError("a comparison across files needs two or more different result files")
    folder = Path(folder) if folder is not None else trial.new_trial_folder(paths[0], "across")
    proposals = []
    for path in paths:
        report(f"{path.name}:")
        stem = path.name.removesuffix(".nc").removesuffix(".fairtof")
        proposals.append(propose(path, folder / stem, limits, report=report, whole_file=whole_file))
    peaks = across(proposals)
    stable = [peak for peak in peaks if peak.stable]
    report(f"{len(stable)} peaks are proposed from every file, {len(peaks) - len(stable)} from some only")
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ACROSS_NAME, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["peak", "mz", "stable", "proposed_from", "of_files", "cps_in_those", "not_proposed_from",
                      "in_the_peak_list_already_of", "library_ions_within_one_peak_width"])
        for peak in peaks:
            out.writerow([peak.what, f"{peak.mass:.5f}", "yes" if peak.stable else "no", len(peak.kept_in), len(paths),
                          ", ".join(f"{cps:.4g}" for cps in peak.cps), "; ".join(f"{name}: {why}" for name, why in peak.not_in),
                          ", ".join(peak.listed_in), alternatives_text(peak.alike or ())])
    table, results, note = None, (), ""
    texts = {str(proposal.before.attributes.get("settings", "")) for proposal in proposals}
    first = proposals[0]
    changes = [c.change for c in first.kept if any(peak.stable and _same(peak.mass, c.mass) for peak in peaks)]
    if len(texts) > 1:
        note = ("The files were processed with different settings, so the stable peaks were not written as one peak table: "
                f"see {ACROSS_NAME} and take them over into each table.")
    elif not changes:
        note = "No peak is proposed from every file, so there is no table of stable peaks."
    else:
        common = folder / "stable_peaks"
        trial_settings, _ = trial.write_trial(first.settings, changes, common)
        table = common / trial.TABLE_NAME
        results = tuple((proposal.before, Result.open(trial.run_trial(proposal.raw_file, trial_settings))) for proposal in proposals)
        report(f"table with the {len(changes)} stable peaks: {table}; each file was processed with it")
    done = AcrossFiles(folder, tuple(proposals), tuple(peaks), table, results, note)
    write_across_report(folder / ACROSS_REPORT_NAME, done)
    return done


def _write(path, judged, left):
    def number(value, pattern):
        return format(value, pattern) if np.isfinite(value) else ""

    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["decision", "change", "peak", "mz", "cps", "left_over_mz", "left_over_cps", "unit_mass_not_reproduced_before_%",
                      "unit_mass_not_reproduced_with_it_%", "reason", "other_library_ions_at_this_place",
                      "identity", "library_ions_within_one_peak_width"])
        for c in sorted(judged, key=lambda c: (not c.kept, -c.cps)):
            out.writerow(["proposed" if c.kept else "not proposed", str(c.change), c.name, number(c.mass, ".5f"), number(c.fitted_cps, ".4g"),
                          f"{c.place:.4f}", f"{c.cps:.4g}", number(c.unit_before * 100, ".1f"), number(c.unit_after * 100, ".1f"),
                          c.verdict.split(": ", 1)[1], ", ".join(c.others), c.identity,
                          alternatives_text(c.alike or ())])
        for mass, cps, why in sorted(left, key=lambda item: -item[1]):
            out.writerow(["no candidate", "", "", "", "", f"{mass:.4f}", f"{cps:.4g}", "", "", why, "", "", ""])
    return path
