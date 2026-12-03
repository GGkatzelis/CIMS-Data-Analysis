"""Compare OpenTof peak areas with the IDL result for the same raw file.

Usage:
    python compare_idl.py OPENTOF_DIR IDL_RESULT_NC IDL_PTR_PARAM_NC

Only IDL variables in ncps are compared (those the peak table converts to ppb are
skipped). The OpenTof areas (ions/s) are converted to ncps with the IDL formulas (ptrtofms.pro, ptrtofms_calculate.pro, ptrtofms_get_transmission.pro).
Writes OPENTOF_DIR/comparison.csv with one row per compound.
"""
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

O18_ABUNDANCE = 0.00205  # value used in ptrtofms.pro
TRANSMISSION_MASSES = [0.0, 21.0, 79.0, 93.0, 105.0, 107.0, 113.0, 121.0, 147.0, 181.0]
TRANSMISSION_VALUES = [0.0, 0.149, 0.497, 0.571, 0.599, 0.616, 0.64, 0.675, 0.81, 1.0]
TRANSMISSION_FIT = np.polyfit(TRANSMISSION_MASSES, TRANSMISSION_VALUES, 2)


def transmission(mass):
    return np.polyval(TRANSMISSION_FIT, mass)


def read_nc(path, units="ncps"):
    """Return the variables of an IDL result file; those not in `units` are left out (None = keep all)."""
    with netCDF4.Dataset(path) as data:
        return {name: np.ma.filled(var[:].astype(float), np.nan) for name, var in data.variables.items()
                if units is None or name == "time" or getattr(var, "units", "") == units}


def main(opentof_dir, idl_nc, ptr_param_nc):
    opentof_dir = Path(opentof_dir)
    areas = pd.read_csv(opentof_dir / "opentof_cps.csv")
    peaks = pd.read_csv(opentof_dir / "peak_list_used.csv")
    idl = read_nc(idl_nc)
    p_drift = read_nc(ptr_param_nc, units=None)["p_Drift"]
    if not (len(areas) == len(idl["time"]) == len(p_drift)):
        raise SystemExit(f"length mismatch: {len(areas)} / {len(idl['time'])} / {len(p_drift)}")

    def area(target):
        return areas[f"{target}_area"].to_numpy(float)

    primary = (area("H3[18O]+") / O18_ABUNDANCE / transmission(21.022085)
               + area("H5[18O]O+") / (2 * O18_ABUNDANCE) / transmission(39.03265))
    print(f"OpenTof primary ions: median {np.nanmedian(primary):.3e} cps; "
          f"H3[18O]+ {np.nanmedian(area('H3[18O]+')):.1f}, H5[18O]O+ {np.nanmedian(area('H5[18O]O+')):.1f} ions/s")

    idl_names = {name.upper(): name for name in idl}
    rows = []
    for _, peak in peaks.iterrows():
        name = idl_names.get(str(peak["compound"]).upper())
        column = f"{peak['opentof_target']}_area"
        if name is None or column not in areas:
            continue
        ours = areas[column].to_numpy(float) * 1e6 * 2.2 / (primary * p_drift * transmission(peak["m_peak"]))
        theirs = idl[name]
        ok = np.isfinite(ours) & np.isfinite(theirs)
        rows.append({
            "compound": name, "formula": peak["formula"], "m_peak": peak["m_peak"],
            "idl_ncps": np.median(theirs[ok]), "opentof_ncps": np.median(ours[ok]),
            "ratio": np.median(ours[ok]) / np.median(theirs[ok]) if np.median(theirs[ok]) else np.nan,
            "correlation": np.corrcoef(ours[ok], theirs[ok])[0, 1] if ok.sum() > 2 else np.nan,
        })
    table = pd.DataFrame(rows).sort_values("m_peak")
    table.to_csv(opentof_dir / "comparison.csv", index=False)

    print(f"{len(table)} compounds compared")
    for label, low, high in [("IDL median >= 10 ncps", 10, np.inf), ("1 to 10 ncps", 1, 10), ("0.1 to 1 ncps", 0.1, 1)]:
        part = table[(table["idl_ncps"] >= low) & (table["idl_ncps"] < high)]
        if len(part):
            q = part["ratio"].quantile([0.1, 0.5, 0.9]).round(2).tolist()
            within = (part["ratio"].between(0.8, 1.25)).mean() * 100
            print(f"{label:22s} n={len(part):3d}  ratio OpenTof/IDL p10/p50/p90 = {q}  "
                  f"within -20/+25 %: {within:.0f} %  median r = {part['correlation'].median():.2f}")
    strong = table[table["idl_ncps"] >= 10]
    print(strong.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
