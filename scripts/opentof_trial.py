"""Trial: process one Ionicon PTR-ToF file with OpenTof using the IDL peak table.

Usage:
    python opentof_trial.py RAW_H5 PEAK_TABLE_CSV OUT_DIR [MASS_CAL_MODE]

MASS_CAL_MODE: 0 = i = p1*sqrt(m) + p2 (instrument and IDL model, default); 2 = i = p1*m^p3 + p2.

Writes OUT_DIR/opentof_cps.csv (one column of peak area per ion, ions/s) and
OUT_DIR/peak_list_used.csv (which table rows were fitted and under which name).
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import opentof as ot
import pandas as pd

# The three IDL calibrants plus O2+ and the 37Cl isotope of the trichlorobenzene ion,
# so that OpenTof can reject an outlier and still solve the calibration.
CALIBRANTS = ["H3[18O]+", "NO+", "O2+", "C6H4Cl3+", "C6H4Cl2[37Cl]+"]
# Primary-ion isotope peaks the IDL code integrates outside the peak table (m/z as in ptrtofms.pro).
PRIMARY_IONS = {"H3[18O]+": 21.022085, "H5[18O]O+": 39.03265}
PPM_TOLERANCE = 5.0  # use the formula only if it reproduces the table mass


def read_peak_table(path):
    """Read the IDL peak evaluation table (';' separated, two header lines)."""
    table = pd.read_csv(path, sep=";", skiprows=1, encoding="latin1")
    table.columns = [c.strip() for c in table.columns]
    return table[table["Evaluate"] >= 1].sort_values("m_peak").reset_index(drop=True)


def build_peak_list(table):
    """Return OpenTof targets: the formula where it matches the table mass, else m/z."""
    targets, rows = [], []
    primary = pd.DataFrame({"Compound": [f"primary_{k}" for k in PRIMARY_IONS], "Formula": list(PRIMARY_IONS),
                            "m_peak": list(PRIMARY_IONS.values())})
    table = pd.concat([primary, table], ignore_index=True).sort_values("m_peak")
    for _, row in table.iterrows():
        formula = str(row["Formula"]).strip()
        try:
            mass = ot.return_mass(formula)
        except Exception:
            mass = None
        matches = mass is not None and abs(mass - row["m_peak"]) / row["m_peak"] * 1e6 <= PPM_TOLERANCE
        target = formula if matches else float(row["m_peak"])
        if target in targets:
            continue
        targets.append(target)
        rows.append({"compound": row["Compound"], "formula": formula, "m_peak": row["m_peak"],
                     "opentof_target": target, "used_formula": matches})
    return targets, pd.DataFrame(rows)


def main(raw_h5, peak_table_csv, out_dir, mass_cal_mode=0):
    mass_cal_mode = int(mass_cal_mode)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    def step(name, func, *args, **kwargs):
        start = time.time()
        func(*args, **kwargs)
        timings[name] = round(time.time() - start, 1)
        print(f"[{timings[name]:7.1f} s] {name}", flush=True)

    dep = ot.Deployment.single_file(raw_h5, plot_dir=str(out_dir))
    calibrants = {c: ot.return_mass(c) for c in CALIBRANTS}
    plots = dict(plot_flag=True, show_plot_flag=False)

    step("mass calibration 1", dep.mass_calibration, calibrants=calibrants, mass_cal_mode=mass_cal_mode,
         auto_reject=True, **plots)
    step("reference spectrum", dep.determine_reference_spectrum, **plots)
    step("baseline", dep.determine_baseline, **plots)
    step("peak width", dep.determine_peak_width, mode="ransac", **plots)
    step("peak shape", dep.determine_peak_shape, **plots)
    step("mass calibration 2", dep.mass_calibration, calibrants=calibrants, mass_cal_mode=mass_cal_mode,
         auto_reject=True, peak_type="custom", custom_shape=dep.custom_peak_shape, **plots)

    targets, used = build_peak_list(read_peak_table(peak_table_csv))
    used.to_csv(out_dir / "peak_list_used.csv", index=False)
    print(f"{len(targets)} peaks, {int(used['used_formula'].sum())} by formula", flush=True)

    step("populate peak list", dep.populate_peak_list_and_isotopes, targets)
    step("constrained fit", dep.FFI_constrained, peak_type="custom")

    result = dep.peak_data.copy()
    if "timestamp" not in result.columns:
        result.insert(0, "timestamp", np.asarray(dep.timestamps))
    result.to_csv(out_dir / "opentof_cps.csv", index=False)
    pd.Series(timings).to_csv(out_dir / "timings.csv", header=["seconds"])
    print("columns:", list(result.columns)[:8], "...", result.shape)


if __name__ == "__main__":
    main(*sys.argv[1:5])
