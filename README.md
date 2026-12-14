# FAIRTOF

Python toolchain for processing CIMS / PTR-ToF-MS data, from raw spectra to counts
per second per chemical formula. Early development. Licence: GNU General Public License, version 3 or later (see `LICENSE`).

## Use

```
python -m pip install -e .
fairtof peaks    settings.toml                       # show the peak list and notes on the peak table
fairtof process  settings.toml  raw/*.h5 -o results  # process raw files
fairtof process  settings.toml  raw/*.h5 -o results --skip-existing   # only files not yet done
fairtof process  settings.toml  raw/*.h5 -o results --report          # also write a quality report
fairtof process  settings.toml  raw/*.h5 -o results --jobs 3          # three files at once: the same results in less time
fairtof run      settings.toml  raw/*.h5              # a window first: see every limit, agree or change, then process
fairtof view     results/file.fairtof.nc             # look through a processed file in a window
fairtof extend   results/file.fairtof.nc             # propose more peaks from the signal left unexplained
fairtof extend   results/a.fairtof.nc results/b.fairtof.nc   # the same from several files: which peaks are proposed from all
fairtof overview results -o campaign.html             # one page over all processed files of a folder
```

All settings are in one text file; `examples/ptr_h3o.toml` is a commented example. For each
raw file these files are written:

| File | Content |
|---|---|
| `<raw name>.fairtof.nc` | NetCDF: counts per second and uncertainty per peak and spectrum, the peak list, the mass axis of each block with its calibration ions and their residuals, the baseline, the file averages of signal and fit, measured peak shape and resolution, quality numbers per peak, the checks, signal the fit left over, the instrument channels, and the provenance (software version, the full settings, checksums of raw file and peak table) |
| `<raw name>.fairtof.unexplained.csv` | Signal the fit left over, with switched-off table rows and candidate formulas at that mass |
| `<raw name>.fairtof.peak_checks.csv` | Every listed peak with remarks where it is not detected, negative or not separable from a neighbour |
| `<raw name>.fairtof.evaluation.csv` | Quality numbers per peak: measured position and width of strong separate peaks, share of the signal the fit does not reproduce, scatter against counting uncertainty |
| `fairtof_runs.csv` | Run log: one line per processed file with the number of spectra and their time resolution, the peaks fitted and the seconds it took, to follow speeds over versions and settings |
| `fairtof_history_<instrument>.csv` | One line of quality numbers per processed file (resolution, baseline, calibration, calibration ions used ...). Each file is compared with the 20 files measured before it; what is unusual for the instrument is reported as a check |
| `<raw name>.fairtof.fits.html` | With `--report`: every unit mass with listed peaks as a picture of its own, over the range of the fit: the file average, the fitted peak of each formula, their sum, and a line at the mass of each formula |
| `<raw name>.fairtof.report.html` | With `--report` (needs matplotlib): the checks of mass calibration, mass assignment, peak shape, peak fit, baseline, uncertainty and isotope ratios, with figures |

`fairtof view` (needs PyQt6 and matplotlib: `pip install -e .[viewer]`) opens a result file in a window; without a file
name, or when `scripts/view_results.py` is run from an editor, it asks which one. It shows the checks of each
processing step, mass calibration, baseline and peak shape, every unit mass with the part of each fitted peak, and every
ion with its time series and all its numbers. It reads the result file only and changes no result and no peak table.

`fairtof run` (or `scripts/start_run.py` from an editor) is the counterpart before a run. Its window shows the settings
file and, in a table, every limit that decides what a check accepts, what the review reports and which peaks a proposal
keeps: its value, the first choice of the software and what it means. Agree with them or change them; changed limits are
saved as a settings file first and the run reads that file, so the settings file stays the one record of a run. The window
then processes the chosen raw files and opens the result in the viewer. No limit is fixed in the code: all are settings
(sections `[checks]`, `[review]` and `[extend]`, see `examples/ptr_h3o.toml`).

Every report opens with the same first screen: whether the file is for delivery, what it provides (time, peaks with
and without a mark, signal of the compounds and of the ions from the ion source), one line for each of eight steps in
a fixed order, and the peaks marked as not to be trusted with the reason. The details follow below. `fairtof overview`
puts the same numbers of many files on one page, one row per file with a link to its report, and above the rows how
many files are for delivery, which steps are outside their limit how often and which peaks are marked in how many
files; the same is written as a table (`.csv`). Both are read from the result files alone.

`fairtof extend` proposes more peaks for the peak list without a person looking at each of them. Candidates are rows
of the peak table that are switched off and ions of an ion library (setting `library`) at signal the fit left unexplained;
each is tried and kept only if the fit is better with it. The peak table is never changed: the proposal is a copy in a
folder of its own, with a report (`proposal_report.html`) that puts first what the proposal could not settle. A better fit
shows that there is signal, not which ion it is: where the library knows another ion within one peak width that has no
peak of its own, the peak is marked ambiguous and named as a group ("C7H8+ or C6H6N+"). Every result file processed with
a library names these other ions for each of its peaks. Given several result files, a proposal is made from each and the
peaks proposed from every file are named as stable; if the files share their settings, the stable peaks are written as
one table and each file is processed with it.

Which of several ions a peak is, the file itself can say in part (`src/fairtof/identity.py`). The centre of a strong peak
without a close neighbour is known far better than its width, so an ion that lies further from the measured centre than
three uncertainties is ruled out as the main ion, and the largest share it can still hold is given. The isotope peak one
or two units above an ion has the ratio its formula fixes; where that place is free of listed peaks the ratio is measured.
This test is one-sided: more signal than the isotopes explain decides nothing (other ions can lie there), less speaks
against the formula and is reported as a check. Under the flank of a larger peak the ratio is known only as well as
the fit reproduces flanks, which is measured in each file beside the fitted peaks; an isotope peak too small beside
that is not measured, and the result file says so. A ratio also counts as too small only if all signal above the
baseline at the place of the isotope peak falls short of what the formula needs: where it would be enough, the peaks
fitted around it took it, and nothing is said against the formula. Both outcomes are written for each peak into the result file.

The detection of an instrument can answer a strong peak with a small second one a fixed time later: an echo. In the
spectrum it lies the same number of bins after every strong peak, at any mass, which no ion does. Where clear left-over
signal gathers at one such delay after several strong peaks, the checks say so, the left-over signal is marked as an
echo and no peak is proposed for it. A listed peak at such a place that also follows the strong peak in time is marked:
it may be no ion of its own. Nothing is changed in the fit (`echo_share` and `echo_places` in `[review]`).

A peak that one of these tests speaks against is not a reason to hold back a whole file. Its value is written as it
is, and the peak is marked as not to be trusted, with the reason (`peak_not_trusted` and `peak_remarks` in the result
file): its position lies off the mass of its formula, its isotope peak holds too little signal, or it sits at the place
of an echo and follows the strong peak in time. The checks of mass assignment and of isotopes stand as long as the
marked peaks hold little of the signal of the compounds (`doubtful_share` in `[checks]`, 5 % by default); peaks at the
place of an echo are not judged by their isotopes.

Before that, every formula of the peak list is asked a simpler question: can this ion exist as written
(`formula_problem` in `src/fairtof/peaklist.py`)? Hydrogen and halogen atoms form one bond and need partners; a formula
with more of them than its other atoms can hold, even as a cluster in which each atom but carbon is a molecule of its
own, cannot exist (H13O4+, C10H34NO3+). The section `[formulas]` of the settings narrows this to what the instrument can
give: the largest number of molecules attached in a cluster, and whether radical ions occur. A peak that fails is still
fitted, so that its neighbours stay right, but it is marked in the result file (`peak_reported` 0, with the reason in
`peak_formula_problem`) and named in the checks: its signal is real, the formula it is listed with is not. Formulas with
metals are not tested, and ions named in the settings are taken as vouched for.

Every result file states in the attribute `delivery` whether a check is outside its limit ("not for delivery: ...").
Nothing is held back by it. Who answers for the data (section `[metadata]` of the settings: principal investigator,
contact, institution, station, project, licence of the data) is written into every result file under the attribute
names of the ACDD convention.

Changes to the peak list can be tried from the viewer. On the page of a unit mass, mark what should be different: switch on
an entry of the table that is switched off, add an ion by its formula, or switch off a listed peak; proposals come from the
signal the fit left over. "Run the trial" writes a copy of the peak table with these changes and a copy of the settings into
a folder next to the result (`<raw name>.trial_1`, `_2`, ...), processes the raw file again with them and opens the outcome
in a second window, with a table of what changed at the unit masses concerned. The peak table itself is never written to:
whoever keeps it takes a change over by hand. A better fit alone does not prove a peak; look at the remarks on each added
peak (for instance that it cannot be told from its neighbour). The same can be done from a script, see `fairtof.trial`.

The counts per second are the ions counted in each peak. No correction for duty cycle,
detector dead time or transmission is applied.

What the processing does, in order: choice of the calibration ions for the file from the
candidates in the settings, mass calibration and baseline per block of spectra, peak
shape and resolution from chosen ions, then a least-squares fit of all listed peaks (isotope
peaks tied to their main peaks) for every spectrum.

The mass axis is tested only between the lightest and the heaviest calibration ion that qualifies
in a file. Outside that range the lightest ions can lie tens of ppm beside it. An ion named as
calibration ion that lies out there and is present and strong is therefore followed: in every block
the axis is shifted to pass through it, with the shift falling to zero at the outermost
calibration ion (`follow_outside` in the settings; the result file names these ions and stores the shift).

The ions from the ion source (reagent ions, their clusters; `source_ions` in the settings) are
thousands of times stronger than the compounds measured. A compound peak at a unit mass where these
ions and their isotope peaks hold more than a set share of the signal (`source_share` in `[checks]`,
5 % as first choice) stands on their tails. It is fitted and reported like any other, but carries the
remark "beside an ion from the ion source", and it takes no part in the checks that decide whether a
file is fit for delivery.

## Layout

| Path | Content |
|---|---|
| `src/fairtof/io/` | Readers that turn vendor files into one common data model |
| `src/fairtof/masscal.py` | Mass calibration and choice of the calibration ions |
| `src/fairtof/baseline.py` | Baseline per spectrum |
| `src/fairtof/peakshape.py` | Peak shape and resolution as a function of mass |
| `src/fairtof/fit.py` | Multi-peak fit against a peak list |
| `src/fairtof/peaklist.py` | Peak tables, formula masses, isotopes |
| `src/fairtof/extend.py` | Proposal for a longer peak list: candidates from the table and the ion library, each tried and kept only if the fit is better with it |
| `src/fairtof/extend_report.py` | Reports of a proposal and of proposals across files (HTML), problems first |
| `src/fairtof/identity.py` | Which ion a peak is: measured position and isotope ratio against the listed ion and the other library ions at its place |
| `src/fairtof/fitpage.py` | Every unit mass of a file with the fitted peak of each formula, as one page (HTML) |
| `src/fairtof/overview.py` | What a result file provides, in a fixed form: the first screen of the report and one page over many files |
| `src/fairtof/library.py` | Library of known ions: the reference in which left-over signal is looked up |
| `src/fairtof/diagnostics.py` | Review of a fitted file: unexplained signal, doubtful peaks |
| `src/fairtof/evaluation.py` | Checks of each processing step, computed from the file itself |
| `src/fairtof/history.py` | Instrument history: each file compared with the files measured before it |
| `src/fairtof/report.py` | Quality report with figures (HTML) |
| `src/fairtof/export.py` | Result files with provenance |
| `src/fairtof/trial.py` | Trying a change to the peak list: trial copy of the peak table and settings, trial run, comparison |
| `src/fairtof/results.py` | Reads a result file back: every number of an ion, the part of each peak in the averaged signal |
| `src/fairtof/viewer/` | Window to look through a processed file (`fairtof view`); its figures also work from a script. `before.py`: window before a run (`fairtof run`) that shows the settings and every limit |
| `src/fairtof/config.py`, `process.py`, `cli.py` | Settings file, one file start to finish, command line |
| `examples/` | Example settings file |
| `src/fairtof/synthetic.py` | Synthetic spectra with known answers, for testing accuracy |
| `tests/` | Tests (see Development) |
| `.github/workflows/tests.yml` | Runs the tests on GitHub on every push (any branch) and on pull requests to main |
| `scripts/view_results.py` | Opens the viewer from the editor: run it and choose a result file |
| `scripts/start_run.py` | Opens the window before a run from the editor |
| `scripts/compare_with_idl.py` | Compares a result with that of the IDL software for the same raw file, compound by compound |
| `scripts/` | Otherwise one-off trial and comparison scripts (OpenTof, IDL) |

## Development

```
python -m pip install -e .[dev]
python -m pytest                 # all tests, about two minutes
python -m pytest --cov           # the same, with the lines no test ran, per file
```

All tests run on synthetic spectra with a known answer (`src/fairtof/synthetic.py`); no measurement
is needed. GitHub runs them on every push and on pull requests to main, on the oldest and the newest
supported Python. The kinds of test, each guarding against a different kind of mistake:

| Tests | What they catch |
|---|---|
| `tests/test_masscal_synthetic.py`, `tests/test_fit.py`, ... (one file per step) | A step that gives a wrong number: each compares the result with the known answer of a synthetic case |
| `tests/test_edge_cases.py` | Crashes and silent nonsense on unusual input: wrong settings, ions outside the recorded range, very short files, too few calibration ions |
| `tests/test_properties.py` | Rules that must hold for any input, tried on hundreds of generated cases (Hypothesis) |
| `tests/test_regression_pins.py` | Any change of a result at all: every number of a complete synthetic run is compared with `tests/reference/synthetic_run_pins.json` |
| `tests/test_mutation_survivors.py` | Mistakes in lines that no other test checked, as shown by the mutation run |
| `tests/test_docs_inventory.py` | Documents that no longer match the code |
| `tests/mutation/run_mutations.py` | Gaps in the tests themselves: it makes small changes to the code and lists those that no test noticed. Run by hand, not part of the test run |

If a change is meant to alter results, write the new reference numbers with
`FAIRTOF_UPDATE_PINS=1 python -m pytest tests/test_regression_pins.py` and commit them with the change.
