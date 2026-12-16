#!/usr/bin/env python3
"""Reproduce eclipse ephemeris and raw Gaia DR4 AL astrometric refit for Gaia DR4 4040991173822849664."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def parse_tuple(s):
    return [x.strip() for x in str(s).strip("() ").split(",")]


def main():
    # 1. Verify linear primary ephemeris and eccentric secondary phase
    t_pri = np.array([57854.3542, 58311.2250, 58769.7040])
    epochs = np.array([0.0, 1.0, 2.0])
    slope, intercept = np.polyfit(epochs, t_pri, 1)
    t_sec = 57595.2530
    phi_sec = ((t_sec - intercept) / slope) % 1.0
    print(f"Linear primary ephemeris: P_ecl = {slope:.3f} d, T0 = MJD {intercept:.3f}, phi_sec = {phi_sec:.4f}")
    print(f"Next primary (E=8): MJD {intercept + 8 * slope:.2f} (2027-04-20)")

    # 2. Verify raw Gaia DR4 AL epoch astrometry 5-param vs 9-param orbit improvement
    df = pd.read_csv(HERE / "gaia_epoch_astrometry.csv")
    ts, psis, pfs, ys, sigs = [], [], [], [], []
    for _, row in df.iterrows():
        used = [x.lower() == "true" for x in parse_tuple(row["used_by_agis_al"])]
        pos = [float(x) for x in parse_tuple(row["centroid_pos_al"])]
        err = [float(x) for x in parse_tuple(row["centroid_pos_error_al"])]
        ang = [float(x) for x in parse_tuple(row["scan_pos_angle"])]
        obs = [float(x) for x in parse_tuple(row["obs_time_tcb"])]
        idx = [i for i, u in enumerate(used) if u and np.isfinite(pos[i]) and np.isfinite(err[i]) and err[i] > 0]
        if not idx:
            continue
        w = np.array([1.0 / err[i] ** 2 for i in idx])
        y_m = float(np.sum(w * np.array([pos[i] for i in idx])) / np.sum(w))
        s_m = float(np.sqrt(1.0 / np.sum(w)))
        t_ns = float(np.mean([obs[i] for i in idx]))
        # Gaia TCB ns since J2010.0 (JD 2455197.5 -> MJD 55197.0)
        mjd = 55197.0 + t_ns / 86400e9
        ts.append(mjd)
        psis.append(np.deg2rad(float(np.mean([ang[i] for i in idx]))))
        pfs.append(float(row["parallax_factor_al"]))
        ys.append(y_m)
        sigs.append(s_m)

    t_yr = (np.array(ts) - 57936.375) / 365.25
    psi = np.array(psis)
    pf = np.array(pfs)
    y = np.array(ys)
    sig = np.array(sigs)
    w = 1.0 / sig

    X5 = np.column_stack([np.sin(psi), np.cos(psi), t_yr * np.sin(psi), t_yr * np.cos(psi), pf])
    b5, *_ = np.linalg.lstsq(X5 * w[:, None], y * w, rcond=None)
    r5 = y - X5 @ b5
    chi2_5 = float(np.sum((r5 / sig) ** 2))

    P_yr = slope / 365.25
    th = 2.0 * np.pi * t_yr / P_yr
    X9 = np.column_stack([X5, np.cos(th) * np.sin(psi), np.sin(th) * np.sin(psi), np.cos(th) * np.cos(psi), np.sin(th) * np.cos(psi)])
    b9, *_ = np.linalg.lstsq(X9 * w[:, None], y * w, rcond=None)
    r9 = y - X9 @ b9
    chi2_9 = float(np.sum((r9 / sig) ** 2))
    print(f"Raw AL astrometry formal CCD errors (n={len(y)}): RMS_5={np.std(r5):.4f} mas, chi2_5={chi2_5:.1f} -> RMS_9={np.std(r9):.4f} mas, chi2_9={chi2_9:.1f}, Delta_chi2={chi2_5 - chi2_9:.1f}")
    jitter = float(df["agis_source_excess_noise"].iloc[0])
    sig_j = np.hypot(sig, jitter)
    wj = 1.0 / sig_j
    b5j, *_ = np.linalg.lstsq(X5 * wj[:, None], y * wj, rcond=None)
    b9j, *_ = np.linalg.lstsq(X9 * wj[:, None], y * wj, rcond=None)
    c5j = float(np.sum(((y - X5 @ b5j) / sig_j) ** 2))
    c9j = float(np.sum(((y - X9 @ b9j) / sig_j) ** 2))
    print(f"Raw AL with AGIS excess noise ({jitter:.4f} mas): chi2_5={c5j:.1f} -> chi2_9={c9j:.1f}, Delta_chi2={c5j - c9j:.1f}")


if __name__ == "__main__":
    main()
