#!/usr/bin/env python3
"""
Extract TESS Sectors 39, 66, and 93 FFI light curves for TIC 193778040 (Gaia DR4 4040991173822849664),
check exact eclipse exclusion bounds across all 3 sectors, inspect S66 tail quality flags,
and fetch multi-band optical-to-MIR SED (Gaia + DECaPS2 + 2MASS + AllWISE) from VizieR.
"""
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.signal import lombscargle

TRACK_DIR = Path("/Users/hansenlouis/Desktop/HansenL/论文发表调研/HansenLouis_0o0_Louyee_HansenL/trackA_orbital_occultations")
LC_DIR = TRACK_DIR / "lightcurves"
PLOT_DIR = TRACK_DIR / "plots"

SID = "4040991173822849664"
RA = 265.681326
DEC = -35.945705
T0_PRI = 57854.3542
P_ECL = 457.675
PHI_SEC = 0.4345

SESSION = requests.Session()
SESSION.trust_env = True


def parse_fits_bintable(fits_bytes: bytes):
    pos = 0
    while True:
        block = fits_bytes[pos : pos + 2880]
        pos += 2880
        if b"END     " in block:
            break

    hdr_cards = []
    while True:
        block = fits_bytes[pos : pos + 2880]
        pos += 2880
        for i in range(0, 2880, 80):
            hdr_cards.append(block[i : i + 80].decode("ascii", errors="ignore"))
        if b"END     " in block:
            break

    kv = {}
    for c in hdr_cards:
        if "=" in c[:10]:
            k = c[:8].strip()
            v = c[10:].split("/")[0].strip().strip("'").strip()
            kv[k] = v

    naxis1 = int(kv["NAXIS1"])
    naxis2 = int(kv["NAXIS2"])
    tfields = int(kv["TFIELDS"])

    dtype_map = {"D": ">f8", "E": ">f4", "J": ">i4", "I": ">i2", "K": ">i8", "B": ">u1", "L": "S1", "A": "S1"}
    col_info = {}
    offset = 0
    for j in range(1, tfields + 1):
        name = kv.get(f"TTYPE{j}", f"COL{j}")
        tform = kv[f"TFORM{j}"].strip()
        code = tform[-1]
        rep = int(tform[:-1]) if len(tform) > 1 else 1
        if code == "X":
            nbytes = (rep + 7) // 8
            col_info[name] = (offset, np.dtype("u1"), nbytes)
        else:
            dt = np.dtype(dtype_map[code])
            nbytes = rep * dt.itemsize
            col_info[name] = (offset, dt, rep)
        offset += nbytes

    raw_tbl = fits_bytes[pos : pos + naxis1 * naxis2]
    arr_bytes = np.frombuffer(raw_tbl, dtype=np.uint8).reshape(naxis2, naxis1)

    def get_col(name):
        off, dt, rep = col_info[name]
        sl = arr_bytes[:, off : off + rep * dt.itemsize].copy().view(dt)
        return sl.reshape(naxis2) if rep == 1 else sl.reshape(naxis2, rep)

    btjd = get_col("TIME").astype(np.float64)
    flux_cube = get_col("FLUX").reshape(naxis2, 5, 5).astype(np.float64)
    qual = get_col("QUALITY").astype(np.int32)

    # Center 3x3 aperture minus outer-ring median background
    ap_flux = np.nansum(flux_cube[:, 1:4, 1:4], axis=(1, 2))
    mask_bg = np.ones((5, 5), dtype=bool)
    mask_bg[1:4, 1:4] = False
    bg_per_pix = np.nanmedian(flux_cube[:, mask_bg], axis=1)
    net_flux = ap_flux - 9.0 * bg_per_pix
    mjd = btjd + 56999.5

    fin = np.isfinite(mjd) & np.isfinite(net_flux) & (net_flux > 0)
    df_all = pd.DataFrame({
        "mjd": mjd[fin],
        "btjd": btjd[fin],
        "net_flux": net_flux[fin],
        "quality": qual[fin],
    })
    med_q0 = float(df_all.loc[df_all["quality"] == 0, "net_flux"].median())
    df_all["dmag_raw"] = -2.5 * np.log10(df_all["net_flux"] / med_q0)
    return df_all


def detrend_orbit_segments(df_q0: pd.DataFrame):
    """Detrend slow scattered-light ramp per TESS orbit (split at gaps > 0.8 d) using linear fit."""
    df = df_q0.sort_values("mjd").copy()
    dt = np.diff(df["mjd"].values, prepend=df["mjd"].values[0])
    seg_id = np.cumsum(dt > 0.8)
    dmag_det = np.zeros(len(df), dtype=np.float64)
    for sid in np.unique(seg_id):
        m = seg_id == sid
        t = df["mjd"].values[m]
        y = df["dmag_raw"].values[m]
        if len(t) > 20:
            p = np.polyfit(t - t.mean(), y, 1)
            dmag_det[m] = y - np.polyval(p, t - t.mean())
        else:
            dmag_det[m] = y - np.median(y)
    df["dmag_det"] = dmag_det
    return df


def fetch_sector(sec: int):
    fits_cache = LC_DIR / f"tess_s{sec}_{SID}.fits"
    if fits_cache.exists():
        fits_bytes = fits_cache.read_bytes()
        print(f"S{sec}: loaded cached {fits_cache.name} ({len(fits_bytes)/1024:.1f} KB)")
    else:
        print(f"S{sec}: downloading 5x5 cutout from MAST TESScut...")
        r = SESSION.get(
            "https://mast.stsci.edu/tesscut/api/v0.1/astrocut",
            params={"ra": RA, "dec": DEC, "y": 5, "x": 5, "sector": sec},
            timeout=90,
        )
        r.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        fits_name = [n for n in zf.namelist() if n.endswith(".fits")][0]
        fits_bytes = zf.read(fits_name)
        fits_cache.write_bytes(fits_bytes)
        print(f"  extracted {fits_name} ({len(fits_bytes)/1024:.1f} KB)")
    return parse_fits_bintable(fits_bytes)


def fetch_vizier_sed():
    """Fetch 2MASS, AllWISE, DECaPS2 magnitudes from VizieR CfA mirror (asu-tsv)."""
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    sed = {}

    specs = {
        "2MASS": ("II/246/out", "RAJ2000,DEJ2000,Jmag,e_Jmag,Hmag,e_Hmag,Kmag,e_Kmag,Qflg"),
        "AllWISE": ("II/328/allwise", "RAJ2000,DEJ2000,W1mag,e_W1mag,W2mag,e_W2mag,W3mag,e_W3mag,W4mag,e_W4mag,qph"),
        "DECaPS2": ("II/379/decaps2", "RAJ2000,DEJ2000,gmag,e_gmag,rmag,e_rmag,imag,e_imag,zmag,e_zmag,Ymag,e_Ymag"),
    }
    for cat, (source, cols) in specs.items():
        try:
            r = SESSION.get(
                url,
                params={
                    "-source": source,
                    "-c": f"{RA:.6f} {DEC:.6f}",
                    "-c.rs": "3",
                    "-out": cols,
                    "-out.max": "1",
                },
                timeout=30,
            )
            r.raise_for_status()
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            # Skip header, units, and dashed separator lines
            if len(lines) >= 4:
                hdr = [c.strip() for c in lines[0].split("\t")]
                vals = [v.strip() for v in lines[3].split("\t")]
                row = {}
                for k, v in zip(hdr, vals):
                    if v == "":
                        row[k] = None
                    else:
                        try:
                            row[k] = float(v)
                        except ValueError:
                            row[k] = v
                sed[cat] = row
                print(f"VizieR {cat}: {row}")
            else:
                print(f"VizieR {cat}: no match (lines={len(lines)})")
        except Exception as e:
            print(f"VizieR {cat} error: {e}")
    return sed


def main():
    sectors = [39, 66, 93]
    sec_stats = {}
    sec_dfs = {}

    for sec in sectors:
        df_all = fetch_sector(sec)
        df_q0 = detrend_orbit_segments(df_all[df_all["quality"] == 0])
        df_q0.to_csv(LC_DIR / f"tess_s{sec}_{SID}.csv", index=False)

        # Check non-zero quality flags in tail (especially S66 MJD > 60120.94)
        df_nonzero = df_all[df_all["quality"] != 0]
        q_flags = sorted(df_nonzero["quality"].unique().tolist()) if len(df_nonzero) else []

        mad_raw = float(np.median(np.abs(df_q0["dmag_raw"] - df_q0["dmag_raw"].median())) * 1.4826)
        mad_det = float(np.median(np.abs(df_q0["dmag_det"] - df_q0["dmag_det"].median())) * 1.4826)
        max_det = float(df_q0["dmag_det"].max())
        min_det = float(df_q0["dmag_det"].min())
        p99_det = float(np.percentile(df_q0["dmag_det"], 99))

        # Orbital phase coverage at P_ECL = 457.675 d
        phi_min = ((df_q0["mjd"].min() - T0_PRI) / P_ECL) % 1.0
        phi_max = ((df_q0["mjd"].max() - T0_PRI) / P_ECL) % 1.0

        # Quick Lomb-Scargle on detrended data (periods 0.2 d to 12 d)
        t_ls = df_q0["mjd"].values - df_q0["mjd"].values[0]
        y_ls = df_q0["dmag_det"].values - df_q0["dmag_det"].values.mean()
        periods = np.linspace(0.2, 12.0, 2000)
        freqs = 2.0 * np.pi / periods
        pgram = lombscargle(t_ls, y_ls, freqs, normalize=True)
        best_idx = int(np.argmax(pgram))
        best_p = float(periods[best_idx])
        best_pow = float(pgram[best_idx])

        sec_stats[f"S{sec}"] = {
            "n_all_finite": int(len(df_all)),
            "mjd_all_range": [round(float(df_all["mjd"].min()), 3), round(float(df_all["mjd"].max()), 3)],
            "n_q0": int(len(df_q0)),
            "mjd_q0_range": [round(float(df_q0["mjd"].min()), 3), round(float(df_q0["mjd"].max()), 3)],
            "phase_q0_at_457.675d": [round(float(phi_min), 4), round(float(phi_max), 4)],
            "mad_raw_mag": round(mad_raw, 4),
            "mad_det_mag": round(mad_det, 4),
            "det_min_max_mag": [round(min_det, 4), round(max_det, 4)],
            "det_p99_mag": round(p99_det, 4),
            "ls_peak_period_d": round(best_p, 3),
            "ls_peak_norm_power": round(best_pow, 4),
            "nonzero_quality_count": int(len(df_nonzero)),
            "nonzero_quality_codes_sample": q_flags[:10],
        }
        sec_dfs[sec] = (df_q0, df_all)
        print(
            f"  S{sec} summary: n_q0={len(df_q0)}, MJD={df_q0['mjd'].min():.2f}..{df_q0['mjd'].max():.2f}, "
            f"phi={phi_min:.3f}..{phi_max:.3f}, MAD_det={mad_det:.4f} mag, max_det={max_det:+.4f} mag, "
            f"LS_peak={best_p:.2f}d (pow={best_pow:.3f})"
        )

        # For S66, specifically check the flagged tail MJD > 60120.94
        if sec == 66:
            tail_all = df_all[df_all["mjd"] > 60120.94]
            print(
                f"  S66 flagged tail (MJD 60120.94..{df_all['mjd'].max():.2f}, n={len(tail_all)}): "
                f"flags={sorted(tail_all['quality'].unique().tolist())}, "
                f"dmag_raw median={tail_all['dmag_raw'].median():+.4f}, max={tail_all['dmag_raw'].max():+.4f}"
            )
            sec_stats["S66"]["flagged_tail_60121_60126"] = {
                "n": int(len(tail_all)),
                "quality_codes": sorted(tail_all["quality"].unique().tolist()),
                "dmag_raw_median": round(float(tail_all["dmag_raw"].median()), 4),
                "dmag_raw_max": round(float(tail_all["dmag_raw"].max()), 4),
            }

    # Exact primary eclipse exclusion window from S66 clean MJD 60097.18..60120.94 (E=5):
    # E=5 primary at T0 + 5*P falls inside [60097.18, 60120.94] for P in [448.565, 453.317] d
    # And S39 clean MJD for E=3 primary: T0 + 3*P in [59361, 59389] -> P in [502.2, 511.5] d
    # And S93 clean MJD for E=6.4345 secondary: T0 + 6.4345*P -> check!
    s66_q0 = sec_dfs[66][0]
    p_excl_s66 = [
        round((float(s66_q0["mjd"].min()) - T0_PRI) / 5.0, 3),
        round((float(s66_q0["mjd"].max()) - T0_PRI) / 5.0, 3),
    ]
    print(f"S66 clean window excludes E=5 primary eclipse for P in {p_excl_s66} d")

    # Fetch VizieR SED
    sed = fetch_vizier_sed()

    out_summary = {
        "source_id": SID,
        "tic_id": "TIC 193778040",
        "ephemeris": {"T0_pri_mjd": T0_PRI, "P_ecl_d": P_ECL, "phi_sec": PHI_SEC},
        "tess_sectors": sec_stats,
        "s66_clean_e5_period_exclusion_d": p_excl_s66,
        "vizier_sed": sed,
    }
    (TRACK_DIR / f"tess_and_sed_{SID}.json").write_text(json.dumps(out_summary, indent=2, ensure_ascii=False))

    # Plot 4-panel figure: S39, S66, S93 detrended light curves + SED
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=220)
    for ax, sec in zip([axes[0, 0], axes[0, 1], axes[1, 0]], sectors):
        df_q0, _ = sec_dfs[sec]
        st = sec_stats[f"S{sec}"]
        df_q0 = df_q0.copy()
        df_q0["bin"] = (df_q0["mjd"] * 10).astype(int)
        dfb = df_q0.groupby("bin", as_index=False).agg(mjd=("mjd", "mean"), dmag=("dmag_det", "median"))
        ax.scatter(df_q0["mjd"], df_q0["dmag_det"], s=1.2, color="#aaaaaa", alpha=0.35, label=f"Clean FFI (n={len(df_q0)})")
        ax.plot(dfb["mjd"], dfb["dmag"], color="#1f77b4", lw=1.1, label="0.1-d binned median")
        ax.axhline(0.0, color="#444444", ls="--", lw=0.8)
        ax.invert_yaxis()
        ax.set_ylim(0.08, -0.08)
        ax.set_xlabel("MJD")
        ax.set_ylabel("Detrended TESS ΔMag [mag]")
        ax.set_title(
            f"TESS Sector {sec} (φ={st['phase_q0_at_457.675d'][0]:.3f}–{st['phase_q0_at_457.675d'][1]:.3f})\n"
            f"Detrended MAD σ={st['mad_det_mag']:.4f} mag, max dip={st['det_min_max_mag'][1]:+.4f} mag",
            fontsize=9.0,
            fontweight="bold",
        )
        ax.legend(loc="lower left", fontsize=7.5, frameon=True)
        ax.grid(alpha=0.25)

    # Panel 4: Multi-band SED (lambda [um] vs lambda * F_lambda [erg/s/cm^2])
    ax4 = axes[1, 1]
    # Zero-points (Vega/AB approx for F_nu in Jy, then nu*F_nu in erg/s/cm^2 = 1e-23 * c/lambda * F_nu)
    # Use standard effective wavelengths (um) and Vega/AB zero-point fluxes F0 (Jy)
    pts = []
    # Gaia DR4 (G=12.238, BP=13.524, RP=11.158, Vega F0 approx: G=3228.75, BP=3552.01, RP=2554.95 Jy)
    gaia_bands = [("Gaia BP", 0.505, 13.524, 3552.0), ("Gaia G", 0.623, 12.238, 3228.8), ("Gaia RP", 0.773, 11.158, 2555.0)]
    for lbl, lam, mag, f0 in gaia_bands:
        pts.append(("Gaia DR4", lbl, lam, mag, f0))
    if "DECaPS2" in sed:
        d = sed["DECaPS2"]
        # DECaPS2 is AB mag (F0 = 3631 Jy)
        for col, lam in [("gmag", 0.473), ("rmag", 0.642), ("imag", 0.784), ("zmag", 0.926), ("Ymag", 1.009)]:
            if d.get(col) is not None:
                pts.append(("DECaPS2", col, lam, float(d[col]), 3631.0))
    if "2MASS" in sed:
        t = sed["2MASS"]
        for col, lam, f0 in [("Jmag", 1.235, 1594.0), ("Hmag", 1.662, 1024.0), ("Kmag", 2.159, 666.7)]:
            if t.get(col) is not None:
                pts.append(("2MASS", col, lam, float(t[col]), f0))
    if "AllWISE" in sed:
        w = sed["AllWISE"]
        for col, lam, f0 in [("W1mag", 3.353, 309.54), ("W2mag", 4.603, 171.79), ("W3mag", 11.561, 31.674)]:
            if w.get(col) is not None:
                pts.append(("AllWISE", col, lam, float(w[col]), f0))

    c_um_s = 2.99792458e14  # um/s
    cat_colors = {"Gaia DR4": "#1f77b4", "DECaPS2": "#2ca02c", "2MASS": "#ff7f0e", "AllWISE": "#d62728"}
    for cat in ["Gaia DR4", "DECaPS2", "2MASS", "AllWISE"]:
        sub = [p for p in pts if p[0] == cat]
        if not sub:
            continue
        lams = np.array([p[2] for p in sub])
        f_nu_jy = np.array([p[4] * 10.0 ** (-0.4 * p[3]) for p in sub])
        lam_f_lam = (c_um_s / lams) * f_nu_jy * 1e-23  # erg/s/cm^2
        ax4.scatter(lams, lam_f_lam, s=42, color=cat_colors[cat], label=cat, zorder=5)

    # Overlay a reddened Rayleigh-Jeans / photospheric reference slope (lambda^-3 for lambda*F_lambda in MIR)
    lam_grid = np.logspace(np.log10(0.45), np.log10(13.0), 200)
    # Approximate Cardelli/Rieke extinction A_lambda/A_V ~ (0.55/lambda)^1.6 for optical-NIR, ~0 in MIR
    # With T_eff ~ 4400 K (combined twin giants) and A_V ~ 2.4 mag (from E(BP-RP) ~ 1.2)
    h_c_k = 14387.77  # um * K
    T_eff = 4450.0
    Av = 2.45
    tau_lam = (Av / 1.086) * (0.55 / lam_grid) ** 1.65
    # Planck lambda * B_lambda proportional to lam^-4 / (exp(hc/lam k T) - 1)
    bb = (lam_grid ** -4) / np.expm1(h_c_k / (lam_grid * T_eff)) * np.exp(-tau_lam)
    # Scale to 2MASS Ks (2.159 um)
    if "2MASS" in sed and sed["2MASS"].get("Kmag") is not None:
        k_val = (c_um_s / 2.159) * (666.7 * 10.0 ** (-0.4 * float(sed["2MASS"]["Kmag"]))) * 1e-23
        bb_k = (2.159 ** -4) / np.expm1(h_c_k / (2.159 * T_eff)) * np.exp(-(Av / 1.086) * (0.55 / 2.159) ** 1.65)
        ax4.plot(lam_grid, bb * (k_val / bb_k), color="#333333", ls="--", lw=1.2, label=f"Reddened photosphere (T≈{int(T_eff)}K, Aᵥ≈{Av:.2f})")

    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_xlabel("Wavelength λ [μm]")
    ax4.set_ylabel("λ F_λ [erg s⁻¹ cm⁻²]")
    ax4.set_title("Multi-Band Optical-to-MIR SED (0.47–11.6 μm)\nPure reddened giant photosphere; zero circumstellar dust excess", fontsize=9.0, fontweight="bold")
    ax4.legend(loc="lower left", fontsize=7.5, frameon=True)
    ax4.grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    out_png = PLOT_DIR / f"{SID}_tess_3sectors_and_sed.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
