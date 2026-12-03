# FAIRTOF

Python toolchain for processing CIMS / PTR-ToF-MS data, from raw spectra to counts
per second per chemical formula. Early development; see
[docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md) for goals, decisions and the plan.

## Layout

| Path | Content |
|---|---|
| `src/fairtof/io/` | Readers that turn vendor files into one common data model |
| `src/fairtof/masscal.py` | Mass calibration |
| `src/fairtof/baseline.py` | Baseline per spectrum |
| `src/fairtof/peakshape.py` | Peak shape and resolution as a function of mass |
| `src/fairtof/fit.py` | Multi-peak fit against a peak list |
| `src/fairtof/peaklist.py` | Peak tables, formula masses, isotopes |
| `src/fairtof/export.py` | Output files with provenance |
| `src/fairtof/config.py`, `cli.py` | Campaign configuration and command line |
| `src/fairtof/synthetic.py` | Synthetic spectra with known answers, for testing accuracy |
| `tests/` | Unit tests |
| `scripts/` | One-off trial and comparison scripts (OpenTof, IDL) |

Modules without code yet contain only a description of their planned input and output.

## Development

```
python -m pip install -e .[dev]
python -m pytest
```
