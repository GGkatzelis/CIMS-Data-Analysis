"""Reports of a proposal for a longer peak list (`fairtof.extend`): one HTML file each, problems first.

A proposal is made without a person looking at each peak. These reports are what a
person reads instead: what the proposal could not settle comes before what it did.
The files need nothing else to be opened and hold no figures.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np

import fairtof
from fairtof.library import alternatives_text
from fairtof.report import _STYLE, _table

REASONS = [  # (words of a verdict, what is counted under)
    ("not fitted", "not fitted (fitted already under another name, or in a blanked range)"),
    ("became doubtful", "made a neighbour doubtful"),
    ("too little signal", "too little signal at its unit mass to judge"),
    ("no better with it", "fit of its unit mass no better with it"),
]


def reason_class(verdict):
    """Return the kind of reason a candidate was dropped for (the review's own remarks count as one kind)."""
    for words, kind in REASONS:
        if words in verdict:
            return kind
    return "remark of the review on the new peak (not detected, negative, not separable, follows a neighbour)"


def _unexplained(result):
    return sum(u["cps"] for u in result.unexplained)


def _not_reproduced(result):
    from fairtof.trial import _not_reproduced as share

    return share(result)


def _page(title, sub, sections):
    body = "".join(f"<section><h2>{html.escape(head)}</h2>{text}</section>" for head, text in sections)
    return (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{html.escape(title)}</title><style>{_STYLE}</style></head>"
            f"<body><main><h1>{html.escape(title)}</h1><p class=sub>{html.escape(sub)}</p>{body}</main></body></html>")


def _p(text):
    return f"<p>{html.escape(text)}</p>"


def _tests(result, name):
    """What the tests of `fairtof.identity` say about the peak ``name`` of ``result`` ("" if nothing, or if it is not there)."""
    return result.identity[result.index(name)] if name in result.names else ""


def _outside(result):
    return [check for check in result.checks if check["passed"] is False]


def numbers_table(pairs):
    """Table of the numbers of files before and with the proposed peaks; ``pairs`` is [(name, before, after)]."""
    rows = [(name, len(before.names), len(after.names), f"{_unexplained(before):.0f}", f"{_unexplained(after):.0f}",
             f"{100 * _not_reproduced(before):.2f}", f"{100 * _not_reproduced(after):.2f}", len(_outside(before)), len(_outside(after)))
            for name, before, after in pairs]
    return "<div class=wrap>" + _table(
        ["File", "peaks before", "with the proposal", "unexplained before (cps)", "with it", "not reproduced before (%)", "with it",
         "checks outside limit before", "with it"], rows, numeric=range(1, 9)) + "</div>"


def write_proposal_report(path, proposal):
    """Write the report of one `extend.Proposal` to ``path`` and return the path."""
    before, after = proposal.before, proposal.after
    kept = sorted(proposal.kept, key=lambda c: -np.nan_to_num(c.fitted_cps))
    dropped = [c for c in proposal.candidates if not c.kept]
    looked_up = [c for c in kept if c.alike is not None]
    unsure = [c for c in looked_up if c.alike]
    limits = proposal.limits
    sections = [("What this is", _p(
        "A proposal for a longer peak list, made by the software from the signal the fit left unexplained. A peak is proposed "
        "if a row of the peak table that is switched off, or an ion of the ion library, lies at left-over signal, and if the "
        "fit is better with it by the limits below. That shows that there is signal there. It does not show which ion it is, "
        "and it rests on this one file. The peak table itself is unchanged.")
        + _p(f"Limits (settings, section [extend]): min_gain {limits.min_gain:g}, wing_ratio {limits.wing_ratio:g}, "
             f"wing_reach {limits.wing_reach:g}, max_rounds {limits.max_rounds}.")
        + numbers_table([(before.path.name, before, after)])
        + _p(f"Status of the file with the proposed peaks: {after.attributes.get('delivery', 'not stated')}"))]

    total = sum(np.nan_to_num(c.fitted_cps) for c in kept)
    if looked_up:
        share = sum(np.nan_to_num(c.fitted_cps) for c in unsure) / total if total else 0.0
        text = _p(f"{len(unsure)} of the {len(looked_up)} proposed peaks ({100 * share:.0f} % of their signal) are ambiguous: the ion "
                  "library knows another ion within one peak width that has no peak of its own. At this resolution such a "
                  "peak holds the signal of all of them; its formula names the group, not one ion. Where the position of the "
                  "peak or its isotope ratio could be measured, the last column says which of them these rule out.")
        if unsure:
            text += "<div class=wrap>" + _table(
                ["Peak", "m/z", "cps", "stands for", "what measured position and isotope ratio say"],
                [(c.name, f"{c.mass:.4f}", f"{c.fitted_cps:.3g}", " or ".join([c.name] + [formula for formula, _ in c.alike]),
                  _tests(after, c.name)) for c in unsure], numeric=(1, 2)) + "</div>"
    else:
        text = _p("No ion library was looked up, so nothing can be said about which other ions lie at the proposed peaks."
                  if kept else "No peak is proposed.")
    sections.append(("Problem 1: which ion a proposed peak is", text))

    if proposal.left:
        kinds = {}
        for _, cps, why in proposal.left:
            kind = why.split(":")[0]
            count, signal = kinds.get(kind, (0, 0.0))
            kinds[kind] = (count + 1, signal + cps)
        largest = sorted(proposal.left, key=lambda item: -item[1])[:20]
        text = (_p(f"{len(proposal.left)} places of left-over signal ({sum(cps for _, cps, _ in proposal.left):.0f} cps) have no "
                   "candidate. They stay unexplained.")
                + _table(["Why", "places", "cps"], [(kind, count, f"{signal:.0f}") for kind, (count, signal) in
                                                    sorted(kinds.items(), key=lambda item: -item[1][1])], numeric=(1, 2))
                + "<details><summary>the 20 largest</summary>"
                + _table(["m/z", "cps", "why no candidate"], [(f"{mass:.4f}", f"{cps:.3g}", why) for mass, cps, why in largest],
                         numeric=(0, 1)) + "</details>")
    else:
        text = _p("No left-over signal without a candidate.")
    sections.append(("Problem 2: signal that stays unexplained", text))

    outside = _outside(after)
    sections.append(("Problem 3: checks outside their limit with the proposed peaks", _table(
        ["Step", "What was tested", "Found", "Limit"], [(c["step"], c["question"], c["result"], c["limit"]) for c in outside])
        if outside else _p("None.")))

    if dropped:
        kinds = {}
        for c in dropped:
            kinds[reason_class(c.verdict)] = kinds.get(reason_class(c.verdict), 0) + 1
        text = (_p(f"{len(dropped)} candidates were tried and are not proposed.")
                + _table(["Why", "candidates"], sorted(kinds.items(), key=lambda item: -item[1]), numeric=(1,))
                + "<details><summary>each of them</summary>"
                + _table(["Candidate", "left-over m/z", "left-over cps", "why not"],
                         [(str(c.change), f"{c.place:.4f}", f"{c.cps:.3g}", c.verdict.split(": ", 1)[-1])
                          for c in sorted(dropped, key=lambda c: -c.cps)], numeric=(1, 2)) + "</details>")
    else:
        text = _p("No candidate was dropped.")
    sections.append(("Tried and not proposed", text))

    sections.append(("The proposed peaks", "<div class=wrap>" + _table(
        ["Peak", "change to the table", "m/z", "cps", "unit mass not reproduced before (%)", "with it (%)",
         "other library ions within one peak width", "what measured position and isotope ratio say"],
        [(c.name, str(c.change), f"{c.mass:.4f}", f"{c.fitted_cps:.3g}", f"{100 * c.unit_before:.1f}", f"{100 * c.unit_after:.1f}",
          alternatives_text(c.alike or ()), _tests(after, c.name)) for c in kept], numeric=(2, 3, 4, 5)) + "</div>" if kept else _p("None.")))
    Path(path).write_text(_page(f"Proposal for the peak list: {before.path.name}",
                                f"made with fairtof {fairtof.__version__}; the peak table itself is unchanged", sections),
                          encoding="utf-8")
    return Path(path)


def write_across_report(path, across):
    """Write the report of an `extend.AcrossFiles` to ``path`` and return the path."""
    names = [p.before.path.name for p in across.proposals]
    stable = [peak for peak in across.peaks if peak.stable]
    unstable = [peak for peak in across.peaks if not peak.stable]
    sections = [("What this is", _p(
        f"Proposals for a longer peak list were made from {len(names)} files, each on its own. A peak that is proposed from "
        "every file is called stable here; one that is proposed from some of them only may be noise, a compound that was "
        "there only then, or a peak at the edge of what the limits accept. The peak tables themselves are unchanged.")
        + numbers_table([(p.before.path.name, p.before, p.after) for p in across.proposals])
        + _p(f"{len(stable)} peaks are proposed from every file, {len(unstable)} from some only."))]
    sections.append(("Problem: peaks that are not proposed from every file", "<div class=wrap>" + _table(
        ["Peak", "m/z", "proposed from", "largest cps", "in the other files"],
        [(peak.what, f"{peak.mass:.4f}", f"{len(peak.kept_in)} of {len(names)}", f"{max(peak.cps):.3g}",
          "; ".join(f"{name}: {why}" for name, why in peak.not_in)) for peak in sorted(unstable, key=lambda p: -max(p.cps))],
        numeric=(1, 3)) + "</div>" if unstable else _p("None: every proposed peak is proposed from every file.")))
    unsure = [peak for peak in stable if peak.alike]
    sections.append(("Problem: which ion a stable peak is", _p(
        f"{len(unsure)} of the {len(stable)} stable peaks are ambiguous: the ion library knows another ion within one peak width "
        "that has no peak of its own. Being found in every file does not settle which of them it is.")
        + ("<div class=wrap>" + _table(["Peak", "m/z", "stands for"], [
            (peak.what, f"{peak.mass:.4f}", " or ".join([peak.what] + [formula for formula, _ in peak.alike])) for peak in unsure],
            numeric=(1,)) + "</div>" if unsure else "")))
    if across.results:
        text = (_p(f"The stable peaks as one table: {across.table}. Each file processed with it:")
                + numbers_table([(before.path.name, before, after) for before, after in across.results])
                + "".join(_p(f"{after.path.name}: {after.attributes.get('delivery', 'not stated')}") for _, after in across.results))
    else:
        text = _p(across.note or "No table of the stable peaks was written.")
    sections.append(("The stable peaks as one table", text))
    sections.append(("The stable peaks", "<div class=wrap>" + _table(
        ["Peak", "m/z", "cps in each file", "other library ions within one peak width"],
        [(peak.what, f"{peak.mass:.4f}", ", ".join(f"{cps:.3g}" for cps in peak.cps), alternatives_text(peak.alike or ()))
         for peak in sorted(stable, key=lambda p: -max(p.cps))], numeric=(1,)) + "</div>" if stable else _p("None.")))
    Path(path).write_text(_page(f"Proposals for the peak list across {len(names)} files",
                                f"made with fairtof {fairtof.__version__}: " + ", ".join(names), sections), encoding="utf-8")
    return Path(path)
