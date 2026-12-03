# FAIRTOF

Python toolchain for processing CIMS / PTR-ToF-MS data, from raw spectra to counts
per second per chemical formula. Early development; no licence has been chosen yet.

## Use

```
python -m pip install -e .
fairtof peaks    settings.toml                       # show the peak list and notes on the peak table
fairtof process  settings.toml  raw/*.h5 -o results  # process raw files
fairtof process  settings.toml  raw/*.h5 -o results --skip-existing   # only files not yet done
fairtof process  settings.toml  raw/*.h5 -o results --report          # also write a quality report
```

All settings are in one text file; `examples/ptr_h3o.toml` is a commented example. For each
raw file these files are written:

| File | Content |
|---|---|
| `<raw name>.fairtof.nc` | NetCDF: counts per second and uncertainty per peak and spectrum, the peak list, calibration residuals, measured peak shape and resolution, the instrument channels, and the provenance (software version, the full settings, checksums of raw file and peak table) |
| `<raw name>.fairtof.unexplained.csv` | Signal the fit left over, with switched-off table rows and candidate formulas at that mass |
| `<raw name>.fairtof.peak_checks.csv` | Every listed peak with remarks where it is not detected, negative or not separable from a neighbour |
| `<raw name>.fairtof.evaluation.csv` | Quality numbers per peak: measured position and width of strong separate peaks, share of the signal the fit does not reproduce, scatter against counting uncertainty |
| `<raw name>.fairtof.report.html` | With `--report` (needs matplotlib): the checks of mass calibration, mass assignment, peak shape, peak fit, baseline, uncertainty and isotope ratios, with figures |

The counts per second are the ions counted in each peak. No correction for duty cycle,
detector dead time or transmission is applied.

What the processing does, in order: mass calibration and baseline per block of spectra, peak
shape and resolution from chosen ions, then a least-squares fit of all listed peaks (isotope
peaks tied to their main peaks) for every spectrum.

## Layout

| Path | Content |
|---|---|
| `src/fairtof/io/` | Readers that turn vendor files into one common data model |
| `src/fairtof/masscal.py` | Mass calibration |
| `src/fairtof/baseline.py` | Baseline per spectrum |
| `src/fairtof/peakshape.py` | Peak shape and resolution as a function of mass |
| `src/fairtof/fit.py` | Multi-peak fit against a peak list |
| `src/fairtof/peaklist.py` | Peak tables, formula masses, isotopes |
| `src/fairtof/diagnostics.py` | Review of a fitted file: unexplained signal, doubtful peaks |
| `src/fairtof/evaluation.py` | Checks of each processing step, computed from the file itself |
| `src/fairtof/report.py` | Quality report with figures (HTML) |
| `src/fairtof/export.py` | Result files with provenance |
| `src/fairtof/config.py`, `process.py`, `cli.py` | Settings file, one file start to finish, command line |
| `examples/` | Example settings file |
| `src/fairtof/synthetic.py` | Synthetic spectra with known answers, for testing accuracy |
| `tests/` | Unit tests |
| `scripts/` | One-off trial and comparison scripts (OpenTof, IDL) |

## Development

```
python -m pip install -e .[dev]
python -m pytest
```
