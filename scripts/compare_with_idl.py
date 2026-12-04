"""Compare a fairtof result with the result of the IDL PTR-ToF software for the same raw file.

Usage:
    python scripts/compare_with_idl.py RESULT.fairtof.nc IDL_RESULT.nc IDL_PTR_PARAM.nc [OUT.csv]

The IDL result holds normalised counts per second (ncps), a fairtof result plain counts per
second. For the comparison the fairtof values are converted with the formulas of the IDL
code: primary ions from the isotope peaks H3[18O]+ and H5[18O]O+, drift pressure from the
IDL parameter file, and the transmission curve of the instrument (`TRANSMISSION_*` below:
change them for another instrument). Only IDL variables in ncps are compared. A row per
compound: median of both, their ratio, and the correlation of the two time series.
"""
import csv
import sys
from pathlib import Path

import netCDF4
import numpy as np

O18_ABUNDANCE = 0.00205  # value used in the IDL code
TRANSMISSION_MASSES = [0.0, 21.0, 79.0, 93.0, 105.0, 107.0, 113.0, 121.0, 147.0, 181.0]
TRANSMISSION_VALUES = [0.0, 0.149, 0.497, 0.571, 0.599, 0.616, 0.64, 0.675, 0.81, 1.0]
TRANSMISSION_FIT = np.polyfit(TRANSMISSION_MASSES, TRANSMISSION_VALUES, 2)
COLUMNS = ["compound", "mz", "idl_median_ncps", "fairtof_median_ncps", "ratio", "correlation", "remarks"]


def transmission(mass):
    return np.polyval(TRANSMISSION_FIT, mass)


def read_idl(path, units="ncps"):
    """Return the variables of an IDL result file; those not in ``units`` are left out (None: keep all)."""
    with netCDF4.Dataset(path) as data:
        return {name: np.ma.filled(var[:].astype(float), np.nan) for name, var in data.variables.items()
                if units is None or name == "time" or getattr(var, "units", "") == units}


def compare(result, idl_nc, ptr_param_nc):
    """Return one dict per compound that both results hold (keys: `COLUMNS`); ``result`` is a `fairtof.results.Result`."""
    idl = read_idl(idl_nc)
    p_drift = read_idl(ptr_param_nc, units=None)["p_Drift"]
    if not (len(result.time) == len(idl["time"]) == len(p_drift)):
        raise ValueError(f"the results differ in length: {len(result.time)} / {len(idl['time'])} / {len(p_drift)} spectra")
    cps = {name.upper(): result.cps[:, k] for k, name in enumerate(result.names)}
    for needed in ("H3[18O]+", "H5[18O]O+"):
        if needed not in cps:
            raise ValueError(f"the fairtof result has no peak {needed}, which the conversion to ncps needs")
    primary = (cps["H3[18O]+"] / O18_ABUNDANCE / transmission(21.022085)
               + cps["H5[18O]O+"] / (2 * O18_ABUNDANCE) / transmission(39.03265))
    remarks = {name.upper(): remark for name, remark in zip(result.names, result.remarks)}
    masses = {name.upper(): mass for name, mass in zip(result.names, result.masses)}
    rows = []
    for name, theirs in idl.items():
        key = name.upper()
        if name == "time" or key not in cps:
            continue
        ours = cps[key] * 1e6 * 2.2 / (primary * p_drift * transmission(masses[key]))
        ok = np.isfinite(ours) & np.isfinite(theirs)
        if ok.sum() < 10:
            continue
        a, b = float(np.median(theirs[ok])), float(np.median(ours[ok]))
        varies = np.std(ours[ok]) > 0 and np.std(theirs[ok]) > 0
        rows.append({"compound": name, "mz": float(masses[key]), "idl_median_ncps": a, "fairtof_median_ncps": b,
                     "ratio": b / a if a > 0 else float("nan"),
                     "correlation": float(np.corrcoef(ours[ok], theirs[ok])[0, 1]) if varies else float("nan"),
                     "remarks": remarks[key]})
    return rows


def summary(rows, strong=10.0):
    """Return the numbers of a comparison: compounds compared, those of at least ``strong`` ncps in the IDL result,
    and for these the median ratio, its 10th and 90th percentile, the share within -20 / +25 % and the median correlation."""
    high = [row for row in rows if row["idl_median_ncps"] >= strong and np.isfinite(row["ratio"])]
    ratios = np.array([row["ratio"] for row in high])
    correlations = np.array([row["correlation"] for row in high])
    if not len(ratios):
        return {"compared": len(rows), "strong": 0}
    return {"compared": len(rows), "strong": len(high), "median_ratio": float(np.median(ratios)),
            "p10": float(np.percentile(ratios, 10)), "p90": float(np.percentile(ratios, 90)),
            "within": float(np.mean((ratios >= 0.8) & (ratios <= 1.25))),
            "median_correlation": float(np.nanmedian(correlations)) if np.any(np.isfinite(correlations)) else float("nan")}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, COLUMNS)
        out.writeheader()
        for row in sorted(rows, key=lambda row: row["mz"]):
            out.writerow({key: (f"{value:.5g}" if isinstance(value, float) else value) for key, value in row.items()})
    return Path(path)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    try:
        import fairtof  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from fairtof.results import Result

    found = compare(Result.open(sys.argv[1]), sys.argv[2], sys.argv[3])
    numbers = summary(found)
    print(f"{numbers['compared']} compounds compared, {numbers['strong']} of 10 ncps or more in the IDL result")
    if numbers["strong"]:
        print(f"for these: fairtof / IDL median {numbers['median_ratio']:.3f} (10th to 90th percentile {numbers['p10']:.2f} to "
              f"{numbers['p90']:.2f}); {100 * numbers['within']:.0f} % within -20 / +25 %; median correlation "
              f"{numbers['median_correlation']:.3f}")
    target = write(sys.argv[4] if len(sys.argv) == 5 else Path(sys.argv[1]).with_suffix(".idl_comparison.csv"), found)
    print(f"each compound: {target}")
