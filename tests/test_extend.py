"""The proposal for a longer peak list: which peaks are offered, how each is judged, and what is written.

The raw file holds three ions the peak table does not fit: butanone (m/z 73, a row that is switched
off), toluene as radical cation (m/z 92, in the ion library) and CH5N2+ half a peak width above
acetaldehyde (m/z 45, in the library). A fourth ion of the library is not in the data.
"""
import csv
import hashlib

import numpy as np
import pytest

from fairtof import extend, trial
from fairtof.cli import main
from fairtof.config import load_config
from fairtof.extend import Candidate, Limits, Local, candidates, in_wing, judge, local_trial, propose, units_of, verdict
from fairtof.peaklist import ion_mass, read_peak_table
from fairtof.process import process_file
from fairtof.results import Result

STRONG = ["H3[18O]+", "C2H5O+", "C3H7O+", "C7H9+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
TABLE = """Evaluate;Compound;Formula;m_peak;m_min;m_max;Prim_Ion;Fit_curve;Eval_Type;sensitivity;rate constant;Remarks
1;Water_21;H3[18O]+;21.022086;0;0;1;M;N;1;1;none
1;Acetaldehyde_45;C2H5O+;45.033491;0;0;1;M;N;1;1;none
1;Acetone_59;C3H7O+;59.049141;0;0;1;M;N;1;1;none
0;Butanone_73;C4H9O+;73.064791;0;0;1;M;N;1;1;none
1;Toluene_93;C7H9+;93.069877;0;0;1;M;N;1;1;none
1;Standard_181;C6H4Cl3+;180.937310;0;0;1;M;N;1;1;none
1;Standard_183;C6H4Cl2[37Cl]+;182.934360;0;0;1;M;N;1;1;none
"""
LIBRARY = ("def\tfit\tion\tx0\ttag\tsumFormula\tcharge\n"
           "1\t1\tC7H8+\t92.062052\t\tC7H8\t1\n1\t1\tCH5N2+\t45.044724\t\tCH5N2\t1\n1\t1\tC5H9+\t69.069877\t\tC5H9\t1\n")
SETTINGS = ('[peak_table]\npath = "table.csv"\nlibrary = "known.txt"\n[calibration]\nmodel = "sqrt"\nblock = 5\n'
            'ions = ["H3[18O]+", "C3H7O+", "C7H9+", "C6H4Cl3+"]\nselect = false\n[output]\nhistory = false\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def processed(tmp_path_factory, write_raw_file):
    folder = tmp_path_factory.mktemp("extend")
    (folder / "table.csv").write_text(TABLE, encoding="latin1")
    (folder / "known.txt").write_text(LIBRARY, encoding="latin1")
    (folder / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    write_raw_file(folder / "raw.h5", [(ion_mass(ion), 40000.0) for ion in STRONG]
                   + [(ion_mass("C4H9O+"), 5000.0), (ion_mass("C7H8+"), 5000.0), (ion_mass("CH5N2+"), 20000.0)])
    return process_file(folder / "raw.h5", load_config(folder / "settings.toml"), folder / "out").result


@pytest.fixture(scope="module")
def proposal(processed):
    lines = []
    return propose(processed, report=lines.append), lines


# ── The verdict ──────────────────────────────────────────────────────

def test_a_peak_is_kept_only_if_the_review_is_silent_and_its_unit_mass_is_fitted_better():
    assert verdict("", [], 0.30, 0.02) == (True, "kept: 30.0 % of its unit mass not reproduced without it, 2.0 % with it")
    assert verdict("not detected", [], 0.30, 0.02) == (False, "dropped: not detected")
    assert verdict("", ["Acetone_60", "X"], 0.30, 0.02) == (False, "dropped: with it Acetone_60, X became doubtful")
    kept, why = verdict("", [], 0.232, 0.229)
    assert not kept and "no better with it (23.2 % not reproduced without, 22.9 % with)" in why
    assert verdict("", [], 0.050, 0.040)[0] and not verdict("", [], 0.050, 0.0401)[0]    # the gain asked for: one percent
    assert not verdict("", [], 0.05, 0.08)[0]                                             # worse with it
    assert verdict("", [], 0.050, 0.030, min_gain=0.02)[0] and not verdict("", [], 0.050, 0.031, min_gain=0.02)[0]
    for before, after in ((np.nan, 0.01), (0.3, np.nan)):
        kept, why = verdict("", [], before, after)
        assert not kept and "too little signal" in why
    assert verdict("negative", ["X"], np.nan, np.nan)[1] == "dropped: negative"           # the review comes first


# ── The candidates ───────────────────────────────────────────────────

def test_candidates_are_the_switched_off_row_and_the_library_ions_at_the_left_over_signal(processed):
    found, left = candidates(Result.open(processed))
    assert sorted(str(c.change) for c in found) == ["add C7H8+", "add CH5N2+", "switch on Butanone_73"]
    by = {str(c.change): c for c in found}
    assert by["add C7H8+"].place == pytest.approx(ion_mass("C7H8+"), abs=0.002)
    assert by["switch on Butanone_73"].cps == pytest.approx(5000 / 30, rel=0.1)
    assert all(not c.kept and c.verdict == "" for c in found)
    # The residue of the ion beside acetaldehyde lies further from acetaldehyde than the ion itself (the fitted
    # peak took up the near part): more than the 0.2 peak widths that the library is searched otherwise.
    second = by["add CH5N2+"]
    assert "library" in second.change.reason
    width = Result.open(processed).fwhm(45.04)
    assert 0.2 * width < second.place - ion_mass("CH5N2+") < 0.4 * width


def test_what_was_decided_before_is_not_offered_again_and_the_next_in_line_is(processed):
    result = Result.open(processed)
    found, left = candidates(result, {("switch on", "Butanone_73"), ("add", "C7H8+")})
    # for butanone the library has nothing more; C4H9O+ made up from the mass is no candidate
    assert [str(c.change) for c in found] == ["add CH5N2+"]
    assert sorted(why for _, _, why in left) == ["tried and not kept: add C7H8+", "tried and not kept: switch on Butanone_73"]
    place = dict(mass=92.06, cps=10.0, uncertainty=0.1, suggestions="switched off in the table: A_92, switched off in the table: "
                 "B_92; C7H8+ (+1 ppm, library), C3H10NO2+ (+93 ppm, library), C6H6N+ (+20 ppm)")

    class One:
        unexplained = [place]
        masses, mean_cps = result.masses, result.mean_cps
        fwhm = staticmethod(result.fwhm)

    first = candidates(One)[0][0]
    assert str(first.change) == "switch on A_92" and first.others == ("B_92", "C7H8+", "C3H10NO2+")   # no made-up formula
    assert str(candidates(One, {("switch on", "A_92"), ("switch on", "B_92")})[0][0].change) == "add C7H8+"


def test_no_candidate_in_the_wing_of_a_much_larger_peak_or_without_a_source(processed):
    result = Result.open(processed)
    acetone, width = ion_mass("C3H7O+"), result.fwhm(59.0)
    size = float(result.mean_cps[result.index("Acetone_59")])
    assert in_wing(result, acetone + 5.9 * width, size / 301) and not in_wing(result, acetone + 6.1 * width, size / 301)
    assert not in_wing(result, acetone + 5.9 * width, size / 299)

    def left_for(mass, cps, suggestions):
        class One:
            unexplained = [dict(mass=mass, cps=cps, uncertainty=0.1, suggestions=suggestions)]
            masses, mean_cps = result.masses, result.mean_cps
            fwhm = staticmethod(result.fwhm)
        found, left = candidates(One)
        assert not found
        return left[0][2]

    assert left_for(acetone + 3 * width, size / 1000, "C3H7O2+ (+1 ppm, library)") == "in the wing of a much larger peak"
    assert left_for(150.0, 1.0, "C10H14O+ (+3 ppm)").startswith("no row of the table and no ion of the library")
    assert left_for(150.0, 1.0, "").startswith("no row of the table")
    assert left_for(150.0, 1.0, "isotope peak of X_149").startswith("at an isotope peak of a fitted ion")


# ── The whole proposal ───────────────────────────────────────────────

def test_the_three_missing_ions_are_proposed_and_the_peak_table_is_untouched(processed, proposal):
    done, lines = proposal
    table = processed.parent.parent / "table.csv"
    assert table.read_text(encoding="latin1") == TABLE
    assert sorted(str(c.change) for c in done.kept) == ["add C7H8+", "add CH5N2+", "switch on Butanone_73"]
    assert len(done.candidates) == 3 and lines[0] == "round 1: 3 candidates tried, 3 kept"
    assert done.folder == processed.parent / "raw.proposal_1" and done.table == done.folder / trial.TABLE_NAME
    names = read_peak_table(done.table).names
    assert {"Butanone_73", "C7H8_92", "CH5N2_45"} <= set(names) and len(names) == 6 + 3
    assert sorted(set(done.after.names) - set(done.before.names)) == ["Butanone_73", "C7H8_92", "CH5N2_45"]
    assert done.result.parent == done.folder and done.after.path == done.result
    assert (done.folder / trial.SETTINGS_NAME).is_file() and (done.folder / trial.CHANGES_NAME).is_file()
    for c in done.kept:
        assert c.unit_after < c.unit_before - 0.05 and c.verdict.startswith("kept: ")
        assert c.name in done.after.names
        if c.name != "CH5N2_45":                                          # standing alone: the peak is what was left over
            assert c.fitted_cps == pytest.approx(c.cps, rel=0.02)
    second = next(c for c in done.kept if c.name == "CH5N2_45")           # the peak beside acetaldehyde ...
    assert second.cps < 0.7 * second.fitted_cps                           # ... which had taken up a third of it
    acetaldehyde = [r.mean_cps[r.index("Acetaldehyde_45")] for r in (done.before, done.after)]
    assert acetaldehyde[0] > 1.25 * 40000 / 30 and acetaldehyde[1] == pytest.approx(40000 / 30, rel=0.02)
    assert second.fitted_cps == pytest.approx(20000 / 30, rel=0.1) and second.mass == pytest.approx(ion_mass("CH5N2+"))
    assert sum(u["cps"] for u in done.after.unexplained) < 0.05 * sum(u["cps"] for u in done.before.unexplained)
    assert not [w for _, _, w in done.left if "tried" in w]


def test_the_list_of_the_proposal_names_every_candidate_and_every_place_left(proposal):
    done, _ = proposal
    with open(done.folder / extend.PROPOSAL_NAME, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    proposed = [row for row in rows if row["decision"] == "proposed"]
    assert [row["peak"] for row in proposed] == ["CH5N2_45", "Butanone_73", "C7H8_92"] or \
        [row["peak"] for row in proposed][0] == "CH5N2_45"               # largest first
    assert len(proposed) == 3 and len(rows) == 3 + len(done.left)
    first = proposed[0]
    assert first["change"] == "add CH5N2+" and float(first["mz"]) == pytest.approx(ion_mass("CH5N2+"), abs=1e-5)
    assert float(first["unit_mass_not_reproduced_before_%"]) > float(first["unit_mass_not_reproduced_with_it_%"]) + 5
    assert "not reproduced without it" in first["reason"] and not first["reason"].startswith("kept")
    assert all(row["decision"] == "no candidate" and row["reason"] for row in rows[3:])


def test_a_second_proposal_gets_a_folder_of_its_own_and_one_can_be_named(processed, proposal, tmp_path):
    assert trial.new_trial_folder(processed, "proposal") == processed.parent / "raw.proposal_2"
    assert trial.new_trial_folder(processed) == processed.parent / "raw.trial_1"
    done = propose(processed, tmp_path / "mine", Limits(max_rounds=1), report=lambda line: None)
    assert done.folder == tmp_path / "mine" and len(done.kept) == 3 and done.limits.max_rounds == 1


def test_with_nothing_to_propose_only_the_list_is_written(proposal, tmp_path):
    done, _ = proposal
    again = propose(done.result, tmp_path / "again", report=lambda line: None)   # the proposal of a file that has all its peaks
    assert again.kept == [] and again.table is None and again.result is None and again.after is again.before
    assert sorted(p.name for p in again.folder.iterdir()) == [extend.PROPOSAL_NAME, extend.LIMITS_NAME]


def test_a_candidate_that_is_not_fitted_or_does_not_help_is_dropped(processed, proposal):
    done, _ = proposal
    before, after = done.before, done.after
    absent = judge(Candidate(trial.Change("add", "C5H9+"), 69.07, 1.0), before, after)       # not in the trial at all
    assert not absent.kept and "not fitted" in absent.verdict and absent.name == "" and np.isnan(absent.fitted_cps)
    same = judge(Candidate(trial.Change("switch on", "Butanone_73"), 73.06, 1.0), after, after)   # was fitted before already
    assert not same.kept and "not fitted" in same.verdict
    kept = judge(Candidate(trial.Change("switch on", "Butanone_73"), 73.06, 160.0, ("X",)), before, after)
    assert kept.kept and kept.name == "Butanone_73" and kept.others == ("X",) and kept.place == 73.06 and kept.cps == 160.0
    assert kept.unit_before > 0.5 and kept.unit_after < 0.05


def test_the_command_says_what_was_proposed_and_where_it_is(processed, tmp_path, capsys):
    assert main(["extend", str(processed), "-o", str(tmp_path / "cli")]) == 0
    out = capsys.readouterr().out
    assert "limits (settings, section [extend]): min_gain 0.01, wing_ratio 300, wing_reach 6, max_rounds 4" in out
    assert "round 1: 3 candidates tried, 3 kept" in out and "3 peaks proposed, 0 tried and not proposed" in out
    assert "peaks: 6 -> 9" in out and str(tmp_path / "cli" / trial.TABLE_NAME) in out
    assert "The peak table itself is unchanged." in out
    assert "identity: 3 are the only ion of the library within one peak width; 0 are ambiguous" in out
    assert main(["extend", str(tmp_path / "missing.nc")]) == 2
    assert "no such result file" in capsys.readouterr().err


def test_sources_that_are_missing_or_changed_are_named(processed, tmp_path):
    import shutil
    lone = tmp_path / "a" / "b" / "c" / "d" / processed.name
    lone.parent.mkdir(parents=True)
    shutil.copy2(processed, lone)
    with pytest.raises(ValueError, match="settings file of .* was not found"):
        propose(lone)
    settings = processed.parent.parent / "settings.toml"
    with pytest.raises(ValueError, match="raw file of .* was not found"):
        propose(lone, settings=settings)
    changed = tmp_path / "settings.toml"
    changed.write_text(SETTINGS.replace("block = 5", "block = 3"), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer the settings file"):
        propose(processed, settings=changed)


# ── The limits are settings ──────────────────────────────────────────

def test_the_limits_come_from_the_settings_and_are_written_beside_the_proposal(processed, tmp_path):
    folder = processed.parent.parent
    assert Limits.of(load_config(folder / "settings.toml")) == Limits() == Limits(0.01, 300.0, 6.0, 4)
    own = folder / "own.toml"
    own.write_text(SETTINGS + "[extend]\nmin_gain = 0.02\nwing_ratio = 50\nwing_reach = 3.5\nmax_rounds = 2\n", encoding="utf-8")
    assert Limits.of(load_config(own)) == Limits(0.02, 50.0, 3.5, 2)
    # the limits have no part in processing: a result made before they were changed is still that of these settings
    assert not trial.settings_changed(Result.open(processed), own)
    done = propose(processed, tmp_path / "own", settings=own, report=lambda line: None)
    assert done.limits == Limits(0.02, 50.0, 3.5, 2) and len(done.kept) == 3
    text = (done.folder / extend.LIMITS_NAME).read_text(encoding="utf-8")
    for line in ("min_gain = 0.02", "wing_ratio = 50", "wing_reach = 3.5", "max_rounds = 2", "settings: own.toml", processed.name):
        assert line in text
    given = propose(processed, tmp_path / "given", Limits(min_gain=0.5), settings=own, report=lambda line: None)
    assert "min_gain = 0.5" in (given.folder / extend.LIMITS_NAME).read_text(encoding="utf-8")


def test_a_higher_gain_asked_for_drops_peaks_and_a_wider_wing_takes_candidates_away(processed, tmp_path):
    strict = propose(processed, tmp_path / "strict", Limits(min_gain=0.995), report=lambda line: None)
    kept = sorted(c.name for c in strict.kept)                           # only where nearly all of the unit mass was unexplained
    assert kept == ["Butanone_73"] and len(strict.candidates) >= 3
    dropped = next(c for c in strict.candidates if c.change.what == "CH5N2+")
    assert not dropped.kept and "no better with it" in dropped.verdict
    result = Result.open(processed)
    assert len(candidates(result, limits=Limits(wing_ratio=2.0, wing_reach=1.0))[0]) == 2     # CH5N2+ beside acetaldehyde goes
    assert len(candidates(result, limits=Limits(wing_ratio=2.0, wing_reach=0.5))[0]) == 3
    acetone, width, size = ion_mass("C3H7O+"), result.fwhm(59.0), float(result.mean_cps[result.index("Acetone_59")])
    assert in_wing(result, acetone + 2.9 * width, size / 51, Limits(wing_ratio=50.0, wing_reach=3.0))
    assert not in_wing(result, acetone + 3.1 * width, size / 51, Limits(wing_ratio=50.0, wing_reach=3.0))
    assert not in_wing(result, acetone + 2.9 * width, size / 49, Limits(wing_ratio=50.0, wing_reach=3.0))


@pytest.mark.parametrize("line, message", [
    ("min_gain = 0", "must be a number above 0 and below 1"), ("min_gain = 1.0", "must be a number above 0 and below 1"),
    ('min_gain = "1 %"', "must be a number above 0"), ("wing_ratio = -3", "must be a number above 0"),
    ("wing_reach = true", "must be a number above 0"), ("max_rounds = 0", "whole number, 1 or more"),
    ("max_rounds = 2.5", "whole number, 1 or more"), ("gain = 0.1", "unknown setting"),
])
def test_wrong_limits_are_refused_with_the_reason(processed, line, message):
    wrong = processed.parent.parent / "wrong.toml"
    wrong.write_text(SETTINGS + "[extend]\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(wrong)


# ── Trials on the unit masses concerned only ─────────────────────────

def test_the_short_way_and_the_whole_file_give_the_same_proposal(processed, proposal, tmp_path):
    short, lines = proposal
    assert lines[-1] == "whole file processed with the proposed table: 3 of 3 peaks stand"
    whole = propose(processed, tmp_path / "whole", whole_file=True, report=lambda line: None)
    assert sorted(c.name for c in whole.kept) == sorted(c.name for c in short.kept)
    for name in ("Butanone_73", "C7H8_92", "CH5N2_45", "Acetaldehyde_45", "Acetone_59"):
        a, b = short.after, whole.after
        assert a.mean_cps[a.index(name)] == pytest.approx(b.mean_cps[b.index(name)], rel=1e-6)   # both end with the whole file
    assert not (short.folder / "rounds" / "1_tried").joinpath(processed.name).exists()        # no result file per trial
    assert (whole.folder / "rounds" / "1_tried" / processed.name).exists()


def test_a_local_trial_brings_the_unit_masses_concerned_up_to_date_and_leaves_the_rest(processed, proposal):
    done, _ = proposal
    base = Result.open(processed)
    state = Local(base)
    assert state.names == list(base.names) and state.index("Acetone_59") == base.index("Acetone_59")
    raw, settings = processed.parent.parent / "raw.h5", done.folder / trial.SETTINGS_NAME
    new = local_trial(raw, settings, base, state, {73, 74, 75})
    assert set(new.names) - set(state.names) == {"Butanone_73"}                    # the other new rows are at other unit masses
    whole = done.after
    assert new.mean_cps[new.index("Butanone_73")] == pytest.approx(whole.mean_cps[whole.index("Butanone_73")], rel=1e-3)
    assert new.remarks[new.index("Butanone_73")] == ""
    at = list(new.unit_mass["mass"]).index(73)
    assert new.unit_mass["share_not_reproduced"][at] == pytest.approx(whole.unit_mass["share_not_reproduced"][list(whole.unit_mass["mass"]).index(73)], abs=0.002)
    assert state.unit_mass["share_not_reproduced"][at] > 0.9                      # the state before is not touched
    assert [u for u in state.unexplained if 72.7 < u["mass"] < 73.7] and not [u for u in new.unexplained if 72.7 < u["mass"] < 73.7]
    elsewhere = [k for k, m in enumerate(state.masses) if not 72.7 <= m < 75.7]
    assert [new.mean_cps[new.index(state.names[k])] for k in elsewhere] == [state.mean_cps[k] for k in elsewhere]
    assert [u["mass"] for u in new.unexplained] == [u["mass"] for u in state.unexplained if not 72.7 < u["mass"] < 75.7]
    assert list(np.sort(new.masses)) == list(new.masses)


def test_the_unit_masses_of_a_candidate_are_its_own_and_the_two_above():
    assert units_of([Candidate(trial.Change("add", "C7H8+"), 92.0621, 30.0)]) == {92, 93, 94}
    assert units_of([Candidate(trial.Change("switch on", "Some_row"), 122.9, 1.0)]) == {123, 124, 125}   # 122.9 belongs to m/z 123
    both = units_of([Candidate(trial.Change("add", "C7H8+"), 92.06, 1.0), Candidate(trial.Change("add", "CH5N2+"), 45.05, 1.0)])
    assert both == {45, 46, 47, 92, 93, 94} and units_of([]) == set()


# ── Which ion it is ──────────────────────────────────────────────────

def test_other_library_ions_within_one_peak_width_are_named_with_their_distance():
    from fairtof.library import Library

    masses = np.array([92.0495, 92.062052, 92.0626, 92.09])
    library = Library(("A+", "C7H8+", "B+", "C+"), masses, ((), (), (), ()))
    found = extend.alike(library, 92.062052, 0.02)
    assert [formula for formula, _ in found] == ["B+", "A+"]             # closest first; the ion itself and C+ (too far) are not named
    assert found[0][1] == pytest.approx((92.0626 / 92.062052 - 1) * 1e6) and found[1][1] < 0
    assert extend.alike(library, 92.062052, 0.0004) == ()


def test_the_identity_of_a_peak_is_said_in_words():
    change = trial.Change("add", "C7H8+")
    assert Candidate(change, 92.06, 1.0).identity == ""                  # not looked up: nothing is claimed
    assert Candidate(change, 92.06, 1.0, alike=()).identity == "the only ion of the library within one peak width"
    assert Candidate(change, 92.06, 1.0, alike=(("A+", 5.0),)).identity == "ambiguous: 1 other ion of the library within one peak width"
    assert Candidate(change, 92.06, 1.0, alike=(("A+", 5.0), ("B+", -9.0))).identity.startswith("ambiguous: 2 other ions ")


def test_a_proposal_says_for_each_kept_peak_whether_the_library_knows_another_ion_there(processed, proposal, tmp_path, monkeypatch, capsys):
    done, _ = proposal
    assert all(c.alike == () for c in done.kept) and all(c.alike is None for c in done.candidates if not c.kept)
    with open(done.folder / extend.PROPOSAL_NAME, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["identity"] == "the only ion of the library within one peak width" and row["library_ions_within_one_peak_width"] == ""
               for row in rows if row["decision"] == "proposed")
    assert all(row["identity"] == "" for row in rows if row["decision"] != "proposed")
    assert "does not say which ion it is" in (done.folder / extend.LIMITS_NAME).read_text(encoding="utf-8")

    read = extend.read_library

    def with_a_neighbour(paths):                                          # the same library with one more ion beside C7H8+
        library = read(paths)
        width = done.after.fwhm(92.06)
        at = int(np.searchsorted(library.masses, 92.062052 - 0.6 * width))
        return type(library)(library.formulas[:at] + ("C6H6N+",) + library.formulas[at:],
                             np.insert(library.masses, at, 92.062052 - 0.6 * width), library.sources[:at] + ((),) + library.sources[at:])

    monkeypatch.setattr(extend, "read_library", with_a_neighbour)
    assert main(["extend", str(processed), "-o", str(tmp_path / "beside")]) == 0
    assert "identity: 2 are the only ion of the library within one peak width; 1 are ambiguous" in capsys.readouterr().out
    with open(tmp_path / "beside" / extend.PROPOSAL_NAME, newline="", encoding="utf-8") as stream:
        toluene = next(row for row in csv.DictReader(stream) if row["change"] == "add C7H8+")
    assert toluene["decision"] == "proposed" and toluene["identity"] == "ambiguous: 1 other ion of the library within one peak width"
    assert toluene["library_ions_within_one_peak_width"].startswith("C6H6N+ (-")
