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
until nothing more is found. What is proposed depends on the file: on the signal
in it and on the resolution of the instrument. A proposal from one file is a
starting point; a peak that belongs in the list shows in other files too.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import fairtof
from fairtof import trial
from fairtof.config import load_config
from fairtof.peaklist import ion_mass
from fairtof.results import Result

PROPOSAL_NAME, LIMITS_NAME = "proposal.csv", "proposal_limits.txt"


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

    @property
    def kept(self):
        return [c for c in self.candidates if c.kept]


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
        if in_wing(result, mass, cps, limits):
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
             and after.remarks[j] and not before.remarks[before.index(after.names[j])]]
    unit_before, unit_after = _unit_share(before, mass), _unit_share(after, mass)
    kept, reason = verdict(after.remarks[k], worse, unit_before, unit_after, min_gain)
    return Candidate(change, candidate.place, candidate.cps, candidate.others, kept, reason, after.names[k], mass,
                     float(after.mean_cps[k]), unit_before, unit_after)


def propose(result_path, folder=None, limits=None, settings=None, raw_file=None, report=print):
    """Make a proposal for a longer peak list from the result file ``result_path``; return a `Proposal`.

    The settings file and the raw file of the result are looked for near it (see
    `trial.find_nearby`) unless given. ``folder`` (default: a new folder
    ``<raw name>.proposal_N`` next to the result) receives the proposed peak table
    (`trial.TABLE_NAME`), settings that use it, the list of changes, the result of
    the file processed with it, and `PROPOSAL_NAME`: every candidate with its
    verdict and every place of left-over signal without one. ``report`` is called
    with a line of text after each step. If nothing can be proposed the folder
    holds only `PROPOSAL_NAME` and `LIMITS_NAME`.

    ``limits`` (a `Limits`) are the numbers that decide; by default those of the
    section ``[extend]`` of the settings file. They are written to `LIMITS_NAME` in
    the folder, so that a proposal can be traced to the limits it was made with.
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
    current, accepted, judged, decided, left = before, [], [], set(), []
    for number in range(1, limits.max_rounds + 1):
        offered, left = candidates(current, decided, limits)
        if not offered:
            break
        decided |= {(c.change.action, c.change.what) for c in offered}
        tried_folder = folder / "rounds" / f"{number}_tried"
        trial_settings, _ = trial.write_trial(settings, accepted + [c.change for c in offered], tried_folder)
        tried = Result.open(trial.run_trial(raw_file, trial_settings))
        verdicts = [judge(c, current, tried, limits.min_gain) for c in offered]
        judged += verdicts
        good = [c.change for c in verdicts if c.kept]
        report(f"round {number}: {len(offered)} candidates tried, {len(good)} kept")
        if len(good) == len(offered):
            accepted, current = accepted + good, tried
        elif good:  # the kept ones without the dropped ones beside them
            accepted += good
            kept_folder = folder / "rounds" / f"{number}_kept"
            trial_settings, _ = trial.write_trial(settings, accepted, kept_folder)
            current = Result.open(trial.run_trial(raw_file, trial_settings))
    if current is not before:
        left = candidates(current, decided, limits)[1]
    table = result = None
    folder.mkdir(parents=True, exist_ok=True)
    if accepted:
        trial.write_trial(settings, accepted, folder)
        table = folder / trial.TABLE_NAME
        result = Path(shutil.copy2(current.path, folder / current.path.name))
        current = Result.open(result)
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
        ""]), encoding="utf-8")
    return Proposal(folder, table, result, tuple(judged), tuple(left), before, current, limits)


def _write(path, judged, left):
    def number(value, pattern):
        return format(value, pattern) if np.isfinite(value) else ""

    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["decision", "change", "peak", "mz", "cps", "left_over_mz", "left_over_cps", "unit_mass_not_reproduced_before_%",
                      "unit_mass_not_reproduced_with_it_%", "reason", "other_library_ions_at_this_place"])
        for c in sorted(judged, key=lambda c: (not c.kept, -c.cps)):
            out.writerow(["proposed" if c.kept else "not proposed", str(c.change), c.name, number(c.mass, ".5f"), number(c.fitted_cps, ".4g"),
                          f"{c.place:.4f}", f"{c.cps:.4g}", number(c.unit_before * 100, ".1f"), number(c.unit_after * 100, ".1f"),
                          c.verdict.split(": ", 1)[1], ", ".join(c.others)])
        for mass, cps, why in sorted(left, key=lambda item: -item[1]):
            out.writerow(["no candidate", "", "", "", "", f"{mass:.4f}", f"{cps:.4g}", "", "", why, ""])
    return path
