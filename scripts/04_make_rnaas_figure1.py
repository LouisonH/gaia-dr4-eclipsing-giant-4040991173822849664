#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI single composite figure for RNAAS:
RNAAS_Figure1_4040991173822849664.png
Panels:
  (a) Time-aligned Gaia DR4 (G/BP/RP) + ASAS-SN V (be/bg) light curves showing all 4 eclipses
  (b) Phase-folded eclipse stack on P_ecl = 457.675 d (3 primary + 1 eccentric secondary)
  (c) Blind astrometric periodogram (50-1000 d) of 84 raw Gaia DR4 AL transits (peak 457.0 d, Δχ²=206.4)
  (d) Raw Gaia DR4 AL residuals before vs after adding the 457.7 d orbit (a0 = 0.1028 mas)
"""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TRACK_DIR = Path(__file__).resolve().parent
LC_DIR = TRACK_DIR / "lightcurves"
SID = 4040991173822849664

P_ECL = 457.675
T0_PRI = 57854.086
P_ASTRO = 454.360
PHI_SEC = 0.4345
T_PRI = [57854.3542, 58311.2250, 58769.7036]
T_SEC = 57595.2527


def load_astrometry():
    df = pd.read_csv(LC_DIR / f"gaia_epoch_astrometry_{SID}.csv")
    t_list, al_list, err_list, psi_list, pf_list = [], [], [], [], []
    for _, r in df.iterrows():
        used = [x.strip().lower() == "true" for x in str(r["used_by_agis_al"]).strip("()").split(",")]
        al_vals = [float(x) for x in str(r["centroid_pos_al"]).strip("()").split(",")]
        er_vals = [float(x) for x in str(r["centroid_pos_error_al"]).strip("()").split(",")]
        ps_vals = [float(x) for x in str(r["scan_pos_angle"]).strip("()").split(",")]
        tm_vals = [float(x) for x in str(r["obs_time_tcb"]).strip("()").split(",")]
        idx = [i for i, u in enumerate(used) if u and i < len(al_vals) and not math.isnan(al_vals[i]) and er_vals[i] > 0]
        if not idx:
            continue
        w = np.array([1.0 / (er_vals[i] ** 2) for i in idx])
        t_list.append(np.mean([tm_vals[i] for i in idx]))
        al_list.append(np.sum(w * np.array([al_vals[i] for i in idx])) / np.sum(w))
        err_list.append(1.0 / math.sqrt(np.sum(w)))
        psi_list.append(np.mean([ps_vals[i] for i in idx]))
        pf_list.append(float(r["parallax_factor_al"]))

    mjd = np.array(t_list) / 86400e9 + 55197.0
    dt_yr = (mjd - 57936.375) / 365.25
    psi = np.radians(np.array(psi_list))
    sp_a, cp_a = np.sin(psi), np.cos(psi)
    pf, y, sig = np.array(pf_list), np.array(al_list), np.array(err_list)
    W = 1.0 / (sig ** 2)

    X5 = np.column_stack([sp_a, cp_a, sp_a * dt_yr, cp_a * dt_yr, pf])
    b5 = np.linalg.lstsq(X5 * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
    res5 = y - X5 @ b5
    chi2_5 = float(np.sum((res5 / sig) ** 2))

    th = 2.0 * np.pi * (mjd - T0_PRI) / P_ECL
    X9 = np.column_stack([X5, sp_a * np.cos(th), sp_a * np.sin(th), cp_a * np.cos(th), cp_a * np.sin(th)])
    b9 = np.linalg.lstsq(X9 * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
    res9 = y - X9 @ b9
    chi2_9 = float(np.sum((res9 / sig) ** 2))

    p_grid = np.linspace(50.0, 1000.0, 951)
    dchi2 = []
    for pt in p_grid:
        tht = 2.0 * np.pi * (mjd - T0_PRI) / pt
        Xt = np.column_stack([X5, sp_a * np.cos(tht), sp_a * np.sin(tht), cp_a * np.cos(tht), cp_a * np.sin(tht)])
        bt = np.linalg.lstsq(Xt * np.sqrt(W)[:, None], y * np.sqrt(W), rcond=None)[0]
        rt = y - Xt @ bt
        dchi2.append(chi2_5 - float(np.sum((rt / sig) ** 2)))
    return mjd, sig, res5, res9, chi2_5, chi2_9, p_grid, np.array(dchi2)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    df_g = pd.read_csv(LC_DIR / f"gaia_{SID}.csv")
    g_ok = df_g[df_g["g_mag"].notna() & (df_g["g_flux_over_error"] > 5)].copy()
    bp_ok = df_g[df_g["bp_mag"].notna() & (df_g["bp_flux_over_error"] > 3)].copy()
    rp_ok = df_g[df_g["rp_mag"].notna() & (df_g["rp_flux_over_error"] > 3)].copy()
    g_ok["mjd"] = g_ok["g_obs_time"] + 55197.0
    bp_ok["mjd"] = bp_ok["bp_obs_time"] + 55197.0
    rp_ok["mjd"] = rp_ok["rp_obs_time"] + 55197.0
    g_med = float(g_ok["g_mag"].median())
    bp_med = float(bp_ok["bp_mag"].median())
    rp_med = float(rp_ok["rp_mag"].median())

    df_as = pd.read_csv(LC_DIR / f"asassn_{SID}.csv")
    v_med = float(df_as["mag"].median())

    mjd_a, sig_a, res5, res9, chi2_5, chi2_9, p_grid, dchi2 = load_astrometry()

    fig = plt.figure(figsize=(11.2, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.30, wspace=0.25)

    # Panel (a): Dual-survey time-aligned relative light curves (shifted to Δmag for compact, crystal-clear comparison)
    ax_a = fig.add_subplot(gs[0, 0])
    mjd_lo, mjd_hi = 56900.0, 58860.0
    t0_sec = T0_PRI + PHI_SEC * P_ECL
    for k in range(-2, 4):
        tp = T0_PRI + k * P_ECL
        ts = t0_sec + k * P_ECL
        if mjd_lo <= tp <= mjd_hi:
            ax_a.axvline(tp, color="#c0392b", ls="--", lw=0.95, alpha=0.65, label="Primary ephemeris" if k == 0 else None)
        if mjd_lo <= ts <= mjd_hi:
            ax_a.axvline(ts, color="#2980b9", ls=":", lw=0.95, alpha=0.65, label="Secondary (φ=0.434)" if k == 0 else None)

    be = df_as[df_as["camera"] == "be"]
    bg = df_as[df_as["camera"] == "bg"]
    ax_a.errorbar(be["mjd"], be["mag"] - v_med, yerr=be["mag_err"], fmt="o", ms=2.6, lw=0.45, color="#27ae60", alpha=0.75, label="ASAS-SN V (be)")
    ax_a.errorbar(bg["mjd"], bg["mag"] - v_med, yerr=bg["mag_err"], fmt="s", ms=2.6, lw=0.45, color="#8e44ad", alpha=0.75, label="ASAS-SN V (bg)")
    ax_a.scatter(g_ok["mjd"], g_ok["g_mag"] - g_med, s=13, color="#111111", zorder=5, label="Gaia DR4 ΔG")
    ax_a.scatter(bp_ok["mjd"], bp_ok["bp_mag"] - bp_med, s=9, color="#2980b9", marker="^", alpha=0.7, zorder=4, label="Gaia ΔBP")
    ax_a.scatter(rp_ok["mjd"], rp_ok["rp_mag"] - rp_med, s=9, color="#e67e22", marker="v", alpha=0.7, zorder=4, label="Gaia ΔRP")

    ax_a.text(T_SEC - 10, 0.255, "Sec #1\n+0.18m", fontsize=6.9, color="#2471a3", fontweight="bold", ha="center")
    ax_a.text(T_PRI[0] + 155, 0.495, "Pri #1\n+0.46m", fontsize=6.9, color="#a93226", fontweight="bold", ha="center")
    ax_a.text(T_PRI[1] + 150, 0.365, "Pri #2\n+0.39m", fontsize=6.9, color="#a93226", fontweight="bold", ha="center")
    ax_a.annotate("Pri #3 (Gaia)\n+0.47m", xy=(T_PRI[2], 0.465), xytext=(58535, 0.52),
                  arrowprops=dict(arrowstyle="->", color="#111111", lw=0.85),
                  fontsize=6.9, color="#111111", fontweight="bold", ha="center")
    ax_a.invert_yaxis()
    ax_a.set_xlim(mjd_lo, mjd_hi)
    ax_a.set_ylim(0.58, -0.14)
    ax_a.set_xlabel("Modified Julian Date (MJD)")
    ax_a.set_ylabel("Δ Magnitude from Baseline [mag]")
    ax_a.set_title("(a) Gaia DR4 & ASAS-SN V Light Curves (2014–2019)", fontsize=9.2, fontweight="bold", loc="left")
    ax_a.legend(loc="lower left", ncol=1, fontsize=6.3, frameon=True, framealpha=0.92)
    ax_a.grid(alpha=0.22, lw=0.5)

    # Panel (b): Phase-folded eclipse stack on P_ecl = 457.675 d
    ax_b = fig.add_subplot(gs[0, 1])
    ph_g = (((g_ok["mjd"].to_numpy() - T0_PRI) / P_ECL) + 0.18) % 1.0 - 0.18
    ph_a = (((df_as["mjd"].to_numpy() - T0_PRI) / P_ECL) + 0.18) % 1.0 - 0.18
    ax_b.scatter(ph_a, df_as["mag"].to_numpy() - v_med, s=12, color="#27ae60", alpha=0.72, label="ASAS-SN ΔV (305 obs / 174 nights)")
    ax_b.scatter(ph_g, g_ok["g_mag"].to_numpy() - g_med, s=16, color="#111111", zorder=5, label="Gaia DR4 ΔG (n=87)")
    ax_b.axvline(0.0, color="#c0392b", ls="--", lw=1.05, label="Primary φ = 0.000")
    ax_b.axvline(PHI_SEC, color="#2980b9", ls=":", lw=1.05, label=f"Secondary φ = {PHI_SEC:.3f}")
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.18, 0.82)
    ax_b.set_ylim(0.54, -0.10)
    ax_b.set_xlabel(f"Orbital Phase (prelim. P ≈ {P_ECL:.2f} d, T0 = MJD {T0_PRI:.2f})")
    ax_b.set_ylabel("Δ Magnitude [mag]")
    ax_b.set_title("(b) Phase-Folded Primary & Eccentric Secondary Eclipses", fontsize=9.2, fontweight="bold", loc="left")
    ax_b.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)
    ax_b.grid(alpha=0.22, lw=0.5)

    # Panel (c): Blind astrometric periodogram (50-1000 d)
    ax_c = fig.add_subplot(gs[1, 0])
    p_best = float(p_grid[int(np.argmax(dchi2))])
    dc_best = float(dchi2.max())
    ax_c.plot(p_grid, dchi2, color="#111111", lw=1.15, label="Raw AL centroid Δχ²(P)")
    ax_c.axvline(P_ECL, color="#c0392b", ls="--", lw=1.15, label=f"Photometric P_ecl = {P_ECL:.2f} d")
    ax_c.axvline(P_ASTRO, color="#2980b9", ls=":", lw=1.15, label=f"Gaia NSS P_astro = {P_ASTRO:.2f} d")
    ax_c.annotate(f"Peak: {p_best:.1f} d\n(Δχ² = {dc_best:.1f})", xy=(p_best, dc_best), xytext=(620, 125),
                  arrowprops=dict(arrowstyle="->", color="#111111", lw=0.9), fontsize=7.6, fontweight="bold")
    ax_c.set_xlim(50, 1000)
    ax_c.set_ylim(0, 228)
    ax_c.set_xlabel("Trial Orbital Period [days]")
    ax_c.set_ylabel("Δχ² over 5-Param Single-Star Fit")
    ax_c.set_title("(c) Astrometric Period-Consistency Check (84 Raw AL Transits)", fontsize=9.2, fontweight="bold", loc="left")
    ax_c.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)
    ax_c.grid(alpha=0.22, lw=0.5)

    # Panel (d): Raw AL residuals before vs after 457.7 d orbit
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.errorbar(mjd_a, res5, yerr=sig_a, fmt="o", ms=3.0, lw=0.5, color="#c0392b", alpha=0.68,
                  label=f"5-param single star (RMS={res5.std():.4f} mas, χ²={chi2_5:.0f})")
    ax_d.errorbar(mjd_a, res9, yerr=sig_a, fmt="s", ms=2.6, lw=0.45, color="#2980b9", alpha=0.82,
                  label=f"9-param + 457.7d orbit (RMS={res9.std():.4f} mas, χ²={chi2_9:.0f})")
    ax_d.axhline(0.0, color="#444444", ls="--", lw=0.75)
    ax_d.text(0.03, 0.94, "a₀ = 0.1028 mas (Gaia NSS: 0.1030 mas, sig = 7.59)\nRVS ΔRV = 34.4 km/s (n = 14; vbroad n = 12)",
              transform=ax_d.transAxes, fontsize=7.0, va="top",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92))
    ax_d.set_xlabel("Modified Julian Date (MJD)")
    ax_d.set_ylabel("Along-Scan Residual [mas]")
    ax_d.set_title("(d) Raw AL Residuals (formal Δχ²=206.3; w/ jitter: 79.6)", fontsize=9.2, fontweight="bold", loc="left")
    ax_d.legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.92)
    ax_d.grid(alpha=0.22, lw=0.5)

    fig.suptitle(
        f"Gaia DR4 {SID} (TIC 193778040): Uncataloged 457.7-Day Edge-On Eclipsing Red Giant Binary",
        fontsize=10.6, fontweight="bold", y=0.98,
    )
    out_png = TRACK_DIR / f"RNAAS_Figure1_{SID}.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 300-DPI composite Figure 1: {out_png}")


if __name__ == "__main__":
    main()
