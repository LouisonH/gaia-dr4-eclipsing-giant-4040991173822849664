#!/usr/bin/env python3
"""
Track A & B Step 2: Verify NSS Conjunction Phases / VIM Dippers, Cross-Match ZTF & NEOWISE, Generate Cutouts & 4-Panel Cards.
Reads step1b_v3_firewall_survivors.csv and trackA_calibration.json.
"""

import io
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.signal import lombscargle

TRACK_DIR = Path(__file__).resolve().parent
LC_DIR = TRACK_DIR / "lightcurves"
CUT_DIR = TRACK_DIR / "cutouts"
PLOT_DIR = TRACK_DIR / "plots"
for d in (LC_DIR, CUT_DIR, PLOT_DIR):
    d.mkdir(parents=True, exist_ok=True)

GAIA_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DL = "https://gea.esac.esa.int/data-server/data"
ZTF_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
SNAD_URL = "https://ztf.snad.space/api/v3/data/latest/circle/full/json"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"

MJD_EPOCH = datetime(1858, 11, 17)
MJD_NOW = 61389.0  # 2026-12-15

SESSION = requests.Session()
SESSION.trust_env = False


def mjd_to_iso(mjd: float) -> str:
    if np.isnan(mjd):
        return ""
    return (MJD_EPOCH + timedelta(days=float(mjd))).strftime("%Y-%m-%d")


def run_adql(endpoint: str, query: str, timeout: int = 60) -> pd.DataFrame:
    r = SESSION.post(
        endpoint,
        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query},
        timeout=timeout,
    )
    r.raise_for_status()
    d = r.json()
    return pd.DataFrame(d["data"], columns=[m["name"] for m in d["metadata"]])


def kepler_conjunctions(mjd_ref: float, period: float, ecc: float, t_per: float, arg_deg: float) -> dict:
    if any(pd.isna(x) for x in (period, ecc, t_per, arg_deg)) or period <= 0:
        return {"phi_conj1": np.nan, "phi_conj2": np.nan, "tp_mjd": np.nan}
    e = float(np.clip(ecc, 0.0, 0.98))
    w = math.radians(float(arg_deg))
    tp_mjd = float(mjd_ref) + float(t_per)
    phis = []
    for nu in (math.pi / 2.0 - w, 1.5 * math.pi - w):
        E = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(nu / 2.0), math.sqrt(1.0 + e) * math.cos(nu / 2.0))
        M = E - e * math.sin(E)
        phis.append((M / (2.0 * math.pi)) % 1.0)
    return {"phi_conj1": phis[0], "phi_conj2": phis[1], "tp_mjd": tp_mjd}


def cyclic_phase_dist(p1: float, p2: float) -> float:
    d = abs((p1 - p2) % 1.0)
    return min(d, 1.0 - d)


def next_event_after(t_anchor: float, period: float, mjd_min: float = MJD_NOW) -> float:
    if any(np.isnan(x) for x in (t_anchor, period)) or period <= 0:
        return np.nan
    k = math.ceil((mjd_min - t_anchor) / period)
    return t_anchor + k * period


def fetch_ir_and_ap(sid: int, ra: float, dec: float) -> dict:
    info = {
        "teff_gspphot": np.nan, "logg_gspphot": np.nan, "mass_gspphot": np.nan,
        "radius_flame": np.nan, "age_gspphot": np.nan, "ag_gspphot": np.nan,
        "spectraltype_espels": "",
        "wise_id": "", "w1": np.nan, "w2": np.nan, "w3": np.nan, "wise_qual": "",
        "w1_minus_w2": np.nan, "w1_w2_valid": False,
        "tmass_id": "", "j_m": np.nan, "ks_m": np.nan, "j_minus_ks": np.nan, "tmass_qual": "",
    }
    try:
        df_ap = run_adql(
            GAIA_SYNC,
            f"""SELECT teff_gspphot, logg_gspphot, mass_gspphot, radius_flame, age_gspphot, ag_gspphot, spectraltype_espels
                FROM gaiadr4.ap_xp WHERE source_id = {sid}""",
            timeout=30,
        )
        if len(df_ap):
            a = df_ap.iloc[0]
            info.update({
                "teff_gspphot": round(float(a["teff_gspphot"]), 1) if pd.notna(a["teff_gspphot"]) else np.nan,
                "logg_gspphot": round(float(a["logg_gspphot"]), 2) if pd.notna(a["logg_gspphot"]) else np.nan,
                "mass_gspphot": round(float(a["mass_gspphot"]), 3) if pd.notna(a["mass_gspphot"]) else np.nan,
                "radius_flame": round(float(a["radius_flame"]), 3) if pd.notna(a["radius_flame"]) else np.nan,
                "age_gspphot": round(float(a["age_gspphot"]), 2) if pd.notna(a["age_gspphot"]) else np.nan,
                "ag_gspphot": round(float(a["ag_gspphot"]), 3) if pd.notna(a["ag_gspphot"]) else np.nan,
                "spectraltype_espels": str(a["spectraltype_espels"] or ""),
            })
    except Exception:
        pass

    try:
        w_df = run_adql(
            GAIA_SYNC,
            f"""SELECT TOP 1 designation AS wise_id, w1mpro, w2mpro, w3mpro, ph_qual,
                       DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep
                FROM gaiadr1.allwise_original_valid
                WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {3.0/3600.0:.8f})) = 1
                ORDER BY sep ASC""",
            timeout=30,
        )
        if len(w_df):
            w = w_df.iloc[0]
            qual = str(w["ph_qual"] or "")
            w1 = float(w["w1mpro"]) if pd.notna(w["w1mpro"]) else np.nan
            w2 = float(w["w2mpro"]) if pd.notna(w["w2mpro"]) else np.nan
            w3 = float(w["w3mpro"]) if pd.notna(w["w3mpro"]) else np.nan
            v12 = len(qual) >= 2 and qual[0] in ("A", "B", "C") and qual[1] in ("A", "B", "C") and not (np.isnan(w1) or np.isnan(w2))
            info.update({
                "wise_id": str(w["wise_id"]),
                "w1": round(w1, 3) if not np.isnan(w1) else np.nan,
                "w2": round(w2, 3) if not np.isnan(w2) else np.nan,
                "w3": round(w3, 3) if not np.isnan(w3) else np.nan,
                "wise_qual": qual,
                "w1_minus_w2": round(w1 - w2, 3) if not (np.isnan(w1) or np.isnan(w2)) else np.nan,
                "w1_w2_valid": v12,
            })
    except Exception:
        pass

    try:
        t_df = run_adql(
            GAIA_SYNC,
            f"""SELECT TOP 1 designation AS tmass_id, j_m, ks_m, ph_qual,
                       DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep
                FROM gaiadr1.tmass_original_valid
                WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {3.0/3600.0:.8f})) = 1
                ORDER BY sep ASC""",
            timeout=30,
        )
        if len(t_df):
            t = t_df.iloc[0]
            jm = float(t["j_m"]) if pd.notna(t["j_m"]) else np.nan
            km = float(t["ks_m"]) if pd.notna(t["ks_m"]) else np.nan
            info.update({
                "tmass_id": str(t["tmass_id"]),
                "j_m": round(jm, 3) if not np.isnan(jm) else np.nan,
                "ks_m": round(km, 3) if not np.isnan(km) else np.nan,
                "j_minus_ks": round(jm - km, 3) if not (np.isnan(jm) or np.isnan(km)) else np.nan,
                "tmass_qual": str(t["ph_qual"] or ""),
            })
    except Exception:
        pass
    return info


def fetch_ztf_irsa_or_snad(sid: int, ra: float, dec: float) -> tuple[pd.DataFrame, str]:
    try:
        r = SESSION.get(
            ZTF_URL,
            params={"POS": f"CIRCLE {ra:.6f} {dec:.6f} 0.00055", "BAD_CATFLAGS_MASK": "32768", "FORMAT": "CSV"},
            timeout=90,
        )
        if r.status_code == 200 and "\n" in r.text.strip():
            df_z = pd.read_csv(io.StringIO(r.text.strip()))
            if len(df_z) > 0 and "catflags" in df_z.columns:
                clean = df_z[(df_z["catflags"] == 0) & (df_z["filtercode"].isin(["zg", "zr", "zi"]))].copy()
                if len(clean) >= 10:
                    clean.to_csv(LC_DIR / f"ztf_{sid}.csv", index=False)
                    return clean, "irsa_ok"
                irsa_err = "irsa_sparse"
            else:
                irsa_err = "irsa_empty"
        else:
            irsa_err = f"irsa_http_{r.status_code}"
    except Exception as exc:
        irsa_err = type(exc).__name__

    try:
        rs = SESSION.get(SNAD_URL, params={"ra": ra, "dec": dec, "radius_arcsec": 2.0}, timeout=25)
        if rs.status_code == 200:
            js = rs.json()
            rows = []
            for oid, obj in js.items():
                fc = obj.get("meta", {}).get("filter", "")
                for pt in obj.get("lc", []):
                    rows.append({
                        "oid": oid, "mjd": pt.get("mjd"), "mag": pt.get("mag"),
                        "magerr": pt.get("magerr"), "filtercode": fc, "catflags": 0,
                    })
            if rows:
                df_s = pd.DataFrame(rows)
                df_s = df_s[df_s["filtercode"].isin(["zg", "zr", "zi"])].copy()
                if len(df_s) >= 10:
                    df_s.to_csv(LC_DIR / f"ztf_{sid}.csv", index=False)
                    return df_s, "snad_ok"
    except Exception:
        pass
    return pd.DataFrame(), irsa_err


def fetch_neowise(sid: int, ra: float, dec: float) -> tuple[pd.DataFrame, str]:
    q = f"""
    SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, qi_fact, saa_sep
    FROM neowiser_p1bs_psd
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {2.0/3600.0:.8f})) = 1
      AND qual_frame > 0 AND qi_fact > 0 AND saa_sep > 5
    """
    try:
        df = run_adql(IRSA_TAP, q, timeout=60)
        if len(df) >= 10:
            df = df.sort_values("mjd").reset_index(drop=True)
            df.to_csv(LC_DIR / f"neowise_{sid}.csv", index=False)
            return df, "neowise_ok"
        return pd.DataFrame(), "neowise_sparse"
    except Exception as exc:
        return pd.DataFrame(), f"neowise_{type(exc).__name__}"


def save_annotated_cutout(img: np.ndarray, lname: str, sid: int, ra: float, dec: float, pscale: float, out_png: Path) -> str:
    fig, ax = plt.subplots(figsize=(4.8, 4.8), dpi=170)
    ax.imshow(img, origin="upper")
    cx, cy = img.shape[1] / 2.0, img.shape[0] / 2.0
    for rad_as, col, ls in [(2.0, "#00ff88", "-"), (5.0, "#ffdd00", "--")]:
        ax.add_patch(patches.Circle((cx, cy), rad_as / pscale, fill=False, edgecolor=col, lw=1.3, ls=ls, label=f'{rad_as:.0f}" radius'))
    ax.plot([cx - 6, cx + 6], [cy, cy], color="white", lw=0.8, alpha=0.85)
    ax.plot([cx, cx], [cy - 6, cy + 6], color="white", lw=0.8, alpha=0.85)
    ax.set_title(f"{lname} | Gaia DR4 {sid}\n(RA={ra:.5f}, Dec={dec:+.5f})", fontsize=8.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def fetch_optical_cutout(sid: int, ra: float, dec: float) -> tuple[str, str]:
    out_png = CUT_DIR / f"{sid}_optical.png"
    if dec > -30.0:
        try:
            rt = SESSION.get(
                "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py",
                params={"ra": ra, "dec": dec, "filters": "gri", "sep": "comma"},
                timeout=20,
            )
            if rt.status_code == 200 and "filename" in rt.text:
                df_ps = pd.read_csv(io.StringIO(rt.text))
                fmap = dict(zip(df_ps["filter"], df_ps["filename"]))
                if all(k in fmap for k in ("g", "r", "i")):
                    rc = SESSION.get(
                        "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi",
                        params={"ra": ra, "dec": dec, "size": 136, "format": "jpg",
                                "red": fmap["i"], "green": fmap["r"], "blue": fmap["g"]},
                        timeout=25,
                    )
                    if rc.status_code == 200 and len(rc.content) > 1500:
                        img = mpimg.imread(io.BytesIO(rc.content), format="jpeg")
                        if np.std(img) >= 3.0:
                            return "PanSTARRS_PS1_gri", save_annotated_cutout(img, "PanSTARRS_PS1_gri", sid, ra, dec, 0.25, out_png)
        except Exception:
            pass

    for lname, layer in [("LegacySurveys_DR10", "ls-dr10"), ("LegacySurveys_DR9", "ls-dr9")]:
        try:
            r = SESSION.get(
                "https://www.legacysurvey.org/viewer/jpeg-cutout",
                params={"ra": ra, "dec": dec, "layer": layer, "pixscale": 0.262, "size": 128},
                timeout=20,
            )
            if r.status_code == 200 and len(r.content) > 1500:
                img = mpimg.imread(io.BytesIO(r.content), format="jpeg")
                if np.std(img) >= 3.0:
                    return lname, save_annotated_cutout(img, lname, sid, ra, dec, 0.262, out_png)
        except Exception:
            pass
    return "unavailable", ""


def plot_nss_card(row: dict, df_g: pd.DataFrame, df_ztf: pd.DataFrame, df_nw: pd.DataFrame) -> str:
    sid = int(row["source_id"])
    g_ok = df_g[df_g["g_mag"].notna() & (df_g["g_flux_over_error"] > 5)].copy()
    bp_ok = df_g[df_g["bp_mag"].notna() & (df_g["bp_flux_over_error"] > 3)].copy()
    rp_ok = df_g[df_g["rp_mag"].notna() & (df_g["rp_flux_over_error"] > 3)].copy()
    g_ok["mjd"] = g_ok["g_obs_time"] + 55197.0
    bp_ok["mjd"] = bp_ok["bp_obs_time"] + 55197.0
    rp_ok["mjd"] = rp_ok["rp_obs_time"] + 55197.0

    # Pick primary external panel: ZTF if available else NEOWISE
    df_ext = df_ztf if len(df_ztf) > 0 else df_nw
    ext_kind = "ZTF" if len(df_ztf) > 0 else ("NEOWISE" if len(df_nw) > 0 else "NONE")

    mjd_min, mjd_max = float(g_ok["mjd"].min()), float(g_ok["mjd"].max())
    if len(df_ext) > 0:
        mjd_min = min(mjd_min, float(df_ext["mjd"].min()))
        mjd_max = max(mjd_max, float(df_ext["mjd"].max()))
    pad = max(30.0, 0.03 * (mjd_max - mjd_min))
    xlim = (mjd_min - pad, mjd_max + pad)

    fig = plt.figure(figsize=(12.6, 9.8), dpi=200)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.15, 1.08], hspace=0.35, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])

    # Conjunction vertical lines if orbital solution exists
    P = row.get("period", np.nan)
    tp_mjd = row.get("tp_mjd", np.nan)
    phi1 = row.get("phi_conj1", np.nan)
    phi2 = row.get("phi_conj2", np.nan)
    conj_mjds_1, conj_mjds_2 = [], []
    if pd.notna(P) and P > 0 and pd.notna(tp_mjd):
        for phi_c, lst in [(phi1, conj_mjds_1), (phi2, conj_mjds_2)]:
            if pd.notna(phi_c):
                t0_c = tp_mjd + phi_c * P
                k0 = math.floor((xlim[0] - t0_c) / P)
                k1 = math.ceil((xlim[1] - t0_c) / P)
                for k in range(k0, k1 + 1):
                    tm = t0_c + k * P
                    if xlim[0] <= tm <= xlim[1]:
                        lst.append(tm)
        for i, tm in enumerate(conj_mjds_1):
            ax1.axvline(tm, color="#9467bd", ls="--", lw=1.0, alpha=0.65, label="Predicted Conj. 1" if i == 0 else None)
            ax2.axvline(tm, color="#9467bd", ls="--", lw=1.0, alpha=0.65)
        for i, tm in enumerate(conj_mjds_2):
            ax1.axvline(tm, color="#17becf", ls=":", lw=1.0, alpha=0.65, label="Predicted Conj. 2" if i == 0 else None)
            ax2.axvline(tm, color="#17becf", ls=":", lw=1.0, alpha=0.65)

    ax1.scatter(bp_ok["mjd"], bp_ok["bp_mag"], s=14, color="#1f77b4", alpha=0.8, label=f"Gaia BP (n={len(bp_ok)})")
    ax1.scatter(g_ok["mjd"], g_ok["g_mag"], s=16, color="#111111", alpha=0.9, label=f"Gaia G (n={len(g_ok)})")
    ax1.scatter(rp_ok["mjd"], rp_ok["rp_mag"], s=14, color="#d62728", alpha=0.8, label=f"Gaia RP (n={len(rp_ok)})")
    g_med = float(g_ok["g_mag"].median())
    ax1.axhline(g_med, color="#555555", ls="--", lw=0.8, alpha=0.6)
    ax1.invert_yaxis()
    ax1.set_ylabel("Gaia Mag")
    ax1.set_xlim(xlim)
    ax1.grid(alpha=0.25, lw=0.6)
    ax1.legend(loc="lower left", ncol=5, fontsize=7.6, frameon=True)
    ax1.set_title(
        f"[{row['nss_track']} | {row['solution_type']}] Gaia DR4 {sid} (RA={row['ra']:.4f}, Dec={row['dec']:+.4f}, b={row['b']:+.1f}°) | {row['verdict_en']}",
        fontsize=9.8, fontweight="bold", pad=8,
    )

    if ext_kind == "ZTF":
        zg = df_ext[df_ext["filtercode"] == "zg"]
        zr = df_ext[df_ext["filtercode"] == "zr"]
        if len(zg):
            ax2.errorbar(zg["mjd"], zg["mag"], yerr=zg["magerr"], fmt="o", ms=3.0, lw=0.5, color="#2ca02c", alpha=0.75, label=f"ZTF zg (n={len(zg)})")
        if len(zr):
            ax2.errorbar(zr["mjd"], zr["mag"], yerr=zr["magerr"], fmt="s", ms=3.0, lw=0.5, color="#e6550d", alpha=0.75, label=f"ZTF zr (n={len(zr)})")
        ax2.invert_yaxis()
        ax2.set_ylabel("ZTF Mag")
        ax2.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True)
    elif ext_kind == "NEOWISE":
        w1 = df_ext[df_ext["w1mpro"].notna()]
        w2 = df_ext[df_ext["w2mpro"].notna()]
        ax2.scatter(w1["mjd"], w1["w1mpro"], s=10, color="#8c564b", alpha=0.75, label=f"NEOWISE W1 (n={len(w1)})")
        ax2.scatter(w2["mjd"], w2["w2mpro"], s=10, color="#9467bd", alpha=0.75, label=f"NEOWISE W2 (n={len(w2)})")
        ax2.invert_yaxis()
        ax2.set_ylabel("NEOWISE Mag")
        ax2.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True)
    else:
        ax2.text(0.5, 0.5, f"No ZTF / NEOWISE data ({row.get('ztf_status')} / {row.get('nw_status')})", transform=ax2.transAxes, ha="center", va="center", color="#aa2222")
        ax2.set_ylabel("External Mag")
    ax2.set_xlabel("Modified Julian Date (MJD)")
    ax2.grid(alpha=0.25, lw=0.6)

    # Panel 3: Orbital phase-folded light curve (Track A) OR LS periodogram (Track B)
    if pd.notna(P) and P > 0 and pd.notna(tp_mjd):
        ph_g = ((g_ok["mjd"].to_numpy() - tp_mjd) / P) % 1.0
        dg_rel = g_ok["g_mag"].to_numpy() - g_med
        ax3.scatter(ph_g, dg_rel, s=18, color="#111111", alpha=0.85, label="Gaia ΔG")
        if len(df_ztf):
            sub_z = df_ztf[df_ztf["filtercode"] == ("zr" if (df_ztf["filtercode"] == "zr").sum() >= 15 else "zg")]
            if len(sub_z):
                ph_z = ((sub_z["mjd"].to_numpy() - tp_mjd) / P) % 1.0
                dz_rel = sub_z["mag"].to_numpy() - float(sub_z["mag"].median())
                ax3.scatter(ph_z, dz_rel, s=8, color="#e6550d", alpha=0.55, label=f"ZTF Δ{sub_z['filtercode'].iloc[0]}")
        if pd.notna(phi1):
            ax3.axvline(phi1, color="#9467bd", ls="--", lw=1.3, label=f"Conj1 φ={phi1:.3f}")
        if pd.notna(phi2):
            ax3.axvline(phi2, color="#17becf", ls=":", lw=1.3, label=f"Conj2 φ={phi2:.3f}")
        ax3.invert_yaxis()
        ax3.set_xlim(0.0, 1.0)
        ax3.set_xlabel(f"Orbital Phase (P = {P:.2f} d, T0 = {tp_mjd:.1f})")
        ax3.set_ylabel("Δ Mag from Median")
        ax3.set_title(f"Phase-Folded on Gaia DR4 Orbit (Δφ_conj={row.get('delta_phi_conj')})", fontsize=9.2)
        ax3.legend(loc="lower left", fontsize=7.3, ncol=2)
        ax3.grid(alpha=0.25, lw=0.6)
    else:
        periods = np.geomspace(0.5, 500.0, 10000)
        freqs = 2.0 * np.pi / periods
        tg = g_ok["mjd"].to_numpy() - float(g_ok["mjd"].min())
        yg = g_ok["g_mag"].to_numpy() - g_med
        pgg = lombscargle(tg, yg, freqs, precenter=True, normalize=True)
        ax3.semilogx(periods, pgg, color="#111111", lw=0.9, label=f"Gaia G (P={row.get('gaia_ls_period_d')}d)")
        ax3.set_ylim(0, 1.05)
        ax3.set_xlabel("Period [days]")
        ax3.set_ylabel("LS Norm Power")
        ax3.set_title(f"Periodogram (VIM amp={row.get('vim_amp_mas')} mas, SNR={row.get('vim_snr')})", fontsize=9.2)
        ax3.legend(loc="upper left", fontsize=7.8)
        ax3.grid(alpha=0.25, lw=0.6)

    # Panel 4: Color-Magnitude Reddening + NSS Summary Box
    both = df_g[
        df_g["g_mag"].notna() & df_g["bp_mag"].notna() & df_g["rp_mag"].notna()
        & (df_g["g_flux_over_error"] > 5) & (df_g["bp_flux_over_error"] > 3) & (df_g["rp_flux_over_error"] > 3)
    ].copy()
    if len(both) >= 5:
        col = (both["bp_mag"] - both["rp_mag"]).to_numpy()
        gm = both["g_mag"].to_numpy()
        sc = ax4.scatter(col, gm, c=both["g_obs_time"] + 55197.0, cmap="viridis", s=16, alpha=0.85)
        cb = fig.colorbar(sc, ax=ax4, pad=0.02)
        cb.set_label("MJD", fontsize=8)
        if np.std(col) > 0.02:
            m, b_int = np.polyfit(col, gm, 1)
            xs = np.linspace(col.min(), col.max(), 50)
            ax4.plot(xs, m * xs + b_int, "k--", lw=1.1, label=f"R_G={m:.2f} (r={row.get('gaia_color_corr')})")
            ax4.legend(loc="upper left", fontsize=7.6)
        ax4.invert_yaxis()
    ax4.set_xlabel("Gaia (BP - RP) [mag]")
    ax4.set_ylabel("Gaia G [mag]")
    ax4.set_title("Color-Magnitude Track & NSS Summary", fontsize=9.2)
    ax4.grid(alpha=0.25, lw=0.6)

    info_lines = [
        f"NSS: {row.get('solution_type')} P={row.get('period'):.2f}d e={row.get('eccentricity')} i={row.get('inclination')}° | sig={row.get('significance'):.1f}" if pd.notna(P) else f"VIM: amp={row.get('vim_amp_mas')}mas sig={row.get('significance'):.1f}",
        f"Masses: m1={row.get('m1')} Msun, m2={row.get('m2')} Msun | Teff={row.get('teff_gspphot')}K d={row.get('dist_pc')}pc",
        f"Gaia dips: G={row.get('gaia_max_dip')} BP={row.get('gaia_bp_dip')} RP={row.get('gaia_rp_dip')} ({row.get('gaia_dip_days')}d)",
        f"ZTF dip={row.get('ztf_max_dip')} (n={row.get('ztf_n_pts')}) | NW dip={row.get('nw_max_dip')} (n={row.get('nw_n_pts')})",
        f"WISE W1-W2={row.get('w1_minus_w2')} ({row.get('wise_qual')}) | Next occ: {row.get('next_obs_utc')} / conj {row.get('next_conj_utc')}",
    ]
    ax4.text(
        0.02, 0.03, "\n".join(info_lines),
        transform=ax4.transAxes, fontsize=6.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92),
        verticalalignment="bottom",
    )

    out_png = PLOT_DIR / f"{sid}_nss_card.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def main() -> None:
    t0 = time.time()
    cal = json.loads((TRACK_DIR / "trackA_calibration.json").read_text())
    mjd_ref = float(cal["verified_mjd_ref"])

    df_surv = pd.read_csv(TRACK_DIR / "step1b_v3_firewall_survivors.csv")
    print(f"[Step 2] Loaded {len(df_surv)} v3 firewall survivors (MJD_REF={mjd_ref}).")
    if len(df_surv) == 0:
        (TRACK_DIR / "trackAB_verify_stats.json").write_text(json.dumps({"verified_count": 0}, indent=2))
        return

    targets = df_surv.head(30).copy()
    periods = np.geomspace(0.5, 500.0, 15000)
    freqs = 2.0 * np.pi / periods

    results = []
    gaia_gate_passed = 0

    for _, r in targets.iterrows():
        sid = int(r["source_id"])
        ra, dec = float(r["ra"]), float(r["dec"])
        rec = r.to_dict()

        plx = float(r["parallax"]) if pd.notna(r.get("parallax")) else np.nan
        plxe = float(r["parallax_error"]) if pd.notna(r.get("parallax_error")) else np.nan
        rec["dist_pc"] = round(1000.0 / plx, 1) if (not np.isnan(plx) and plx > 0 and plx / max(plxe, 1e-9) > 3.0) else np.nan

        # VIM diagnostics if present
        if pd.notna(r.get("vim_d_ra")) and pd.notna(r.get("vim_d_dec")):
            vra, vdec = float(r["vim_d_ra"]), float(r["vim_d_dec"])
            vra_e = float(r.get("vim_d_ra_error") or 1e9)
            vdec_e = float(r.get("vim_d_dec_error") or 1e9)
            amp = math.hypot(vra, vdec)
            err = math.sqrt((vra * vra_e) ** 2 + (vdec * vdec_e) ** 2) / max(amp, 1e-9)
            rec["vim_amp_mas"] = round(amp, 3)
            rec["vim_snr"] = round(amp / max(err, 1e-9), 2)
        else:
            rec["vim_amp_mas"] = np.nan
            rec["vim_snr"] = np.nan

        # 1. Gaia DR4 Epoch Photometry FIRST
        rg = SESSION.get(
            GAIA_DL,
            params={"RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY", "ID": f"Gaia DR4 {sid}", "DATA_STRUCTURE": "DATAMODEL_GAIA", "FORMAT": "csv"},
            timeout=60,
        )
        if rg.status_code != 200 or len(rg.text.strip()) < 50:
            rec["verdict"] = "淘汰"
            rec["verdict_en"] = "REJECT_GAIA_DL"
            rec["verdict_reason"] = f"Gaia历元测光下载失败(HTTP {rg.status_code})"
            results.append(rec)
            continue

        df_g = pd.read_csv(io.StringIO(rg.text))
        df_g.to_csv(LC_DIR / f"gaia_{sid}.csv", index=False)
        g_ok = df_g[df_g["g_mag"].notna() & (df_g["g_flux_over_error"] > 5)].copy()
        bp_ok = df_g[df_g["bp_mag"].notna() & (df_g["bp_flux_over_error"] > 3)].copy()
        rp_ok = df_g[df_g["rp_mag"].notna() & (df_g["rp_flux_over_error"] > 3)].copy()
        g_ok["mjd"] = g_ok["g_obs_time"] + 55197.0

        g_med = float(g_ok["g_mag"].median())
        g_dips = g_ok[(g_ok["g_mag"] - g_med) > 0.30]
        gaia_dip_days = int(g_dips["mjd"].round(0).nunique()) if len(g_dips) > 0 else 0
        gaia_max_dip = round(float(g_ok["g_mag"].max() - g_med), 3)
        gaia_max_bright = round(float(g_med - g_ok["g_mag"].min()), 3)
        mjd_deepest = float(g_ok.loc[g_ok["g_mag"].idxmax(), "mjd"])
        bp_dip = round(float(bp_ok["bp_mag"].max() - bp_ok["bp_mag"].median()), 3) if len(bp_ok) >= 5 else np.nan
        rp_dip = round(float(rp_ok["rp_mag"].max() - rp_ok["rp_mag"].median()), 3) if len(rp_ok) >= 5 else np.nan

        both = df_g[
            df_g["g_mag"].notna() & df_g["bp_mag"].notna() & df_g["rp_mag"].notna()
            & (df_g["g_flux_over_error"] > 5) & (df_g["bp_flux_over_error"] > 3) & (df_g["rp_flux_over_error"] > 3)
        ].copy()
        slope_rg, corr_rg = np.nan, np.nan
        if len(both) >= 15:
            col = (both["bp_mag"] - both["rp_mag"]).to_numpy()
            gm = both["g_mag"].to_numpy()
            if np.std(col) > 0.02:
                slope_rg = float(np.polyfit(col, gm, 1)[0])
                corr_rg = float(np.corrcoef(col, gm)[0, 1])

        tg = g_ok["mjd"].to_numpy() - float(g_ok["mjd"].min())
        yg = g_ok["g_mag"].to_numpy() - g_med
        pgg = lombscargle(tg, yg, freqs, precenter=True, normalize=True)
        bg = int(np.argmax(pgg))

        rec.update({
            "gaia_n_g": len(g_ok), "gaia_g_med": round(g_med, 3),
            "gaia_max_dip": gaia_max_dip, "gaia_max_bright": gaia_max_bright,
            "gaia_bp_dip": bp_dip, "gaia_rp_dip": rp_dip,
            "gaia_dip_days": gaia_dip_days, "gaia_dip_mjd_deepest": round(mjd_deepest, 3),
            "gaia_slope_rg": round(slope_rg, 3) if not np.isnan(slope_rg) else np.nan,
            "gaia_color_corr": round(corr_rg, 3) if not np.isnan(corr_rg) else np.nan,
            "gaia_ls_period_d": round(float(periods[bg]), 3),
            "gaia_ls_power": round(float(pgg[bg]), 3),
        })

        # Conjunction geometry if orbital solution exists
        P = float(r["period"]) if pd.notna(r.get("period")) else np.nan
        conj = kepler_conjunctions(mjd_ref, P, float(r.get("eccentricity") or 0.0), r.get("t_periastron"), r.get("arg_periastron"))
        rec.update(conj)
        if pd.notna(P) and P > 0 and pd.notna(conj["tp_mjd"]):
            phi_dip = ((mjd_deepest - conj["tp_mjd"]) / P) % 1.0
            d1 = cyclic_phase_dist(phi_dip, conj["phi_conj1"])
            d2 = cyclic_phase_dist(phi_dip, conj["phi_conj2"])
            d_min = min(d1, d2)
            nearest_phi_c = conj["phi_conj1"] if d1 <= d2 else conj["phi_conj2"]
            t_conj_next = next_event_after(conj["tp_mjd"] + nearest_phi_c * P, P)
            t_obs_next = next_event_after(mjd_deepest, P)
            rec.update({
                "phi_dip": round(phi_dip, 4),
                "delta_phi_conj": round(d_min, 4),
                "conjunction_aligned": d_min <= 0.08,
                "near_1yr_alias": abs(P - 365.25) < 15.0,
                "next_obs_mjd": round(t_obs_next, 2),
                "next_obs_utc": mjd_to_iso(t_obs_next),
                "next_conj_mjd": round(t_conj_next, 2),
                "next_conj_utc": mjd_to_iso(t_conj_next),
            })
        else:
            rec.update({
                "phi_dip": np.nan, "delta_phi_conj": np.nan, "conjunction_aligned": False,
                "near_1yr_alias": False, "next_obs_mjd": np.nan, "next_obs_utc": "",
                "next_conj_mjd": np.nan, "next_conj_utc": "",
            })

        # Fast physical gate on Gaia epoch photometry
        gate_reasons = []
        if gaia_dip_days < 2:
            gate_reasons.append(f"Gaia仅{gaia_dip_days}天变暗(单次噪点)")
        if gaia_max_dip < 0.35:
            gate_reasons.append(f"Gaia偏离中值降幅仅{gaia_max_dip}mag(<0.35)")
        if gaia_max_bright > gaia_max_dip * 1.25:
            gate_reasons.append(f"增亮({gaia_max_bright}mag)大于变暗({gaia_max_dip}mag)")
        # Catch G-only scan-angle PSF window artifact on high-RUWE close pairs (where BP and RP stay flat < 0.12)
        if (pd.notna(bp_dip) and bp_dip < 0.12) and (pd.notna(rp_dip) and rp_dip < 0.12):
            gate_reasons.append(f"仅G波段跳变而BP/RP平直(BP={bp_dip},RP={rp_dip}),疑似近距双星扫描角窗效应伪影")

        if gate_reasons:
            rec["verdict"] = "淘汰"
            rec["verdict_en"] = "REJECT_GAIA_GATE"
            rec["verdict_reason"] = "；".join(gate_reasons)
            rec.update({"ztf_status": "skipped", "ztf_n_pts": 0, "ztf_max_dip": np.nan, "ztf_n_dip03": 0,
                        "nw_status": "skipped", "nw_n_pts": 0, "nw_max_dip": np.nan, "nw_n_dip03": 0,
                        "ext_phase_synced": False, "simultaneous_overlap_dip": False,
                        "cutout_source": "", "cutout_path": "", "plot_path": ""})
            print(f"  [{len(results)+1}/{len(targets)}] {sid} ({rec['nss_track']}/{rec['solution_type']}) -> GAIA GATE REJECT ({rec['verdict_reason']})")
            results.append(rec)
            continue

        gaia_gate_passed += 1
        rec.update(fetch_ir_and_ap(sid, ra, dec))

        df_ztf, ztf_status = (fetch_ztf_irsa_or_snad(sid, ra, dec) if dec > -28.0 else (pd.DataFrame(), "south_dec_lt_-28"))
        df_nw, nw_status = fetch_neowise(sid, ra, dec)

        rec["ztf_status"] = ztf_status
        rec["ztf_n_pts"] = len(df_ztf)
        rec["ztf_max_dip"] = np.nan
        rec["ztf_n_dip03"] = 0
        rec["nw_status"] = nw_status
        rec["nw_n_pts"] = len(df_nw)
        rec["nw_max_dip"] = np.nan
        rec["nw_n_dip03"] = 0
        rec["ext_phase_synced"] = False
        rec["simultaneous_overlap_dip"] = False

        dip_mjds_ext = []
        if len(df_ztf) > 0:
            max_zd, n_z03 = 0.0, 0
            for band in ["zg", "zr"]:
                sub = df_ztf[df_ztf["filtercode"] == band]
                if len(sub) >= 5:
                    med = float(sub["mag"].median())
                    max_zd = max(max_zd, float(sub["mag"].max() - med))
                    dr = sub[(sub["mag"] - med) > 0.30]
                    n_z03 += len(dr)
                    dip_mjds_ext.extend(dr["mjd"].tolist())
            rec["ztf_max_dip"] = round(max_zd, 3)
            rec["ztf_n_dip03"] = n_z03

        if len(df_nw) > 0:
            w1s = df_nw["w1mpro"].dropna()
            if len(w1s) >= 10:
                m1 = float(w1s.median())
                nw_dip = float(w1s.max() - m1)
                n_nw03 = int(((w1s - m1) > 0.30).sum())
                rec["nw_max_dip"] = round(nw_dip, 3)
                rec["nw_n_dip03"] = n_nw03
                if n_nw03 > 0:
                    dip_mjds_ext.extend(df_nw[(df_nw["w1mpro"] - m1) > 0.30]["mjd"].tolist())

        # Check overlap or phase alignment of external dips
        if dip_mjds_ext:
            em = np.array(dip_mjds_ext)
            for gm in g_ok[(g_ok["g_mag"] - g_med) > 0.30]["mjd"].to_numpy():
                if np.min(np.abs(em - gm)) <= 15.0:
                    rec["simultaneous_overlap_dip"] = True
            if pd.notna(P) and P > 0 and pd.notna(rec.get("phi_dip")):
                for tm in dip_mjds_ext:
                    ph_e = ((tm - rec["tp_mjd"]) / P) % 1.0
                    if cyclic_phase_dist(ph_e, rec["phi_dip"]) <= 0.08:
                        rec["ext_phase_synced"] = True

        ztf_conf = pd.notna(rec["ztf_max_dip"]) and rec["ztf_max_dip"] >= 0.30 and rec["ztf_n_dip03"] >= 2
        nw_conf = pd.notna(rec["nw_max_dip"]) and rec["nw_max_dip"] >= 0.30 and rec["nw_n_dip03"] >= 2
        ztf_flat = len(df_ztf) >= 50 and pd.notna(rec["ztf_max_dip"]) and rec["ztf_max_dip"] < 0.25

        if ztf_flat and not nw_conf:
            rec["verdict"] = "复核淘汰"
            rec["verdict_en"] = "REJECT_ZTF_FLAT"
            rec["verdict_reason"] = f"ZTF充分采样(n={len(df_ztf)})未复现>=0.25mag变暗(ztf_max={rec['ztf_max_dip']})"
        elif ztf_conf or nw_conf:
            src_tag = "+".join([s for s, flag in [("ZTF", ztf_conf), ("NEOWISE", nw_conf)] if flag])
            rec["verdict"] = "双望远镜铁证NSS纯新发现"
            rec["verdict_en"] = "CONFIRMED_NSS_NEW"
            rec["verdict_reason"] = f"v3全网排重零编目 + Gaia三波段深变暗({gaia_max_dip}mag) + {src_tag}复现(ZTF={rec['ztf_max_dip']}, NW={rec['nw_max_dip']})"
        else:
            rec["verdict"] = "仅Gaia_NSS高纯度候选(缺外部复核)"
            rec["verdict_en"] = "GAIA_NSS_CAND"
            rec["verdict_reason"] = f"Gaia三波段真实变暗({gaia_max_dip}mag)但无ZTF/NEOWISE复现({ztf_status}, {nw_status})"

        cut_src, cut_path = fetch_optical_cutout(sid, ra, dec)
        rec["cutout_source"] = cut_src
        rec["cutout_path"] = cut_path
        rec["plot_path"] = plot_nss_card(rec, df_g, df_ztf, df_nw)

        print(
            f"  [{len(results)+1}/{len(targets)}] {sid} ({rec['nss_track']}/{rec['solution_type']}, P={rec.get('period')}) "
            f"Gaia(G={gaia_max_dip}, BP={bp_dip}, RP={rp_dip}) ZTF(n={rec['ztf_n_pts']}, d={rec['ztf_max_dip']}) "
            f"NW(n={rec['nw_n_pts']}, d={rec['nw_max_dip']}) -> {rec['verdict']}"
        )
        results.append(rec)
        time.sleep(0.15)

    df_out = pd.DataFrame(results).sort_values(
        by=["verdict_en", "gaia_max_dip"], ascending=[True, False]
    ).reset_index(drop=True)
    df_out.to_csv(TRACK_DIR / "trackAB_verified_candidates.csv", index=False)

    vstats = {
        "verified_count": len(df_out),
        "gaia_gate_passed": gaia_gate_passed,
        "confirmed_nss_new": int((df_out["verdict_en"] == "CONFIRMED_NSS_NEW").sum()),
        "gaia_nss_cand": int((df_out["verdict_en"] == "GAIA_NSS_CAND").sum()),
        "rejected_in_step2": int(df_out["verdict_en"].str.startswith("REJECT").sum()),
        "total_verify_sec": round(time.time() - t0, 2),
    }
    (TRACK_DIR / "trackAB_verify_stats.json").write_text(json.dumps(vstats, indent=2, ensure_ascii=False))
    print("Step 2 done:", json.dumps(vstats, ensure_ascii=False))


if __name__ == "__main__":
    main()
