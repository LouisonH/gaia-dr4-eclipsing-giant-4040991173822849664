#!/usr/bin/env python3
"""
Track A: Gaia DR4 Orbital-Conjunction Occultation & Disk-Dimming Binaries
Stage 1: Two-Stage Timeout-Proof Extraction (gaiadr4.vari_summary -> gaiadr4.nss_two_body_orbit)
         + v3 6-Layer Anti-Collision & Contamination Firewall (with OpenAlex + GitHub + rpinho + DR3/DR4 + SIMBAD/VSX + VizieR + Neighbors).
"""

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TRACK_DIR = Path(__file__).resolve().parent
TRACK_DIR.mkdir(parents=True, exist_ok=True)
BLITZ_BLOCKLIST = TRACK_DIR.parent / "allsky_blitz" / "blocklist_rpinho_ids.json"

GAIA_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
SIMBAD_TAP = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync"
VSX_URL = "https://www.aavso.org/vsx/index.php"

SESSION = requests.Session()
SESSION.trust_env = False  # Direct HTTPS

SOL_PRIORITY = {
    "AstroSpectroSB1": 1,
    "AstroSpectroSB2": 2,
    "VIMO": 3,
    "Orbital": 4,
    "SB1": 5,
    "OrbitalAlternative": 6,
    "SB2": 7,
}

VAR_DISQUALIFY = {
    "V*", "EB*", "E*", "Algol", "betaLyr", "WU*Ma", "BY*", "RS*", "UV*", "Orion_V*",
    "Y*O", "Y*?", "TT*", "Ae*", "Be*", "RC*", "R*", "Mira", "LP*", "SR*", "RR*",
    "Cep*", "cC*", "dS*", "PulsV*", "Er*", "CV*", "No*", "DN*", "AM*", "XB*", "Sym*",
    "AGN", "QSO", "Sy1", "Sy2", "BLLac", "Blazar", "SN*", "AG?", "Pec*", "EllipVar",
    "RotV*", "WR*", "SB*V", "El*",
}

VIZIER_VAR_CATS = [
    ("Chen2020_ZTF", "J/ApJS/249/18/table2"),
    ("ASAS-SN", "II/366/catalog"),
    ("ATLAS", "J/AJ/156/241/table4"),
    ("CRTS", "J/ApJS/213/9/table3"),
    ("SDSS_S82", "J/ApJ/708/717/table2"),
    ("VSX_VizieR", "B/vsx/vsx"),
    ("TNS_VizieR", "B/tns/tns"),
]


def run_adql_sync(endpoint: str, query: str, timeout: int = 90, retries: int = 3) -> pd.DataFrame:
    last_exc = None
    for attempt in range(retries):
        try:
            r = SESSION.post(
                endpoint,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query},
                timeout=timeout,
            )
            r.raise_for_status()
            d = r.json()
            return pd.DataFrame(d["data"], columns=[m["name"] for m in d["metadata"]])
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise last_exc


def fetch_vari_pool() -> pd.DataFrame:
    cache_path = TRACK_DIR / "step1_vari6000_cache.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    def make_q(top_n: int, mag_lo: float, mag_hi: float) -> str:
        return f"""
        SELECT TOP {top_n}
            source_id, median_mag_g_fov, num_selected_g_fov, num_selected_bp, num_selected_rp,
            range_mag_g_fov, range_mag_bp, range_mag_rp, trimmed_range_mag_g_fov,
            skewness_mag_g_fov, iqr_mag_g_fov, abbe_mag_g_fov, pearson_mag_bp_rp, spearman_bp_rp
        FROM gaiadr4.vari_summary
        WHERE median_mag_g_fov BETWEEN {mag_lo} AND {mag_hi}
          AND num_selected_g_fov >= 30
          AND range_mag_g_fov > 0.35
          AND trimmed_range_mag_g_fov > 0.12
          AND skewness_mag_g_fov > 1.0
          AND abbe_mag_g_fov < 0.75
          AND in_vari_eclipsing_binary = 'false'
          AND in_vari_long_period_variable = 'false'
          AND in_vari_rrlyrae = 'false'
          AND in_vari_cepheid = 'false'
          AND in_vari_agn = 'false'
          AND in_vari_yso = 'false'
        ORDER BY trimmed_range_mag_g_fov DESC
        """

    try:
        df = run_adql_sync(GAIA_SYNC, make_q(6000, 7.0, 16.5), timeout=75, retries=2)
    except Exception as exc:
        print(f"  Single TOP 6000 timed out/failed ({type(exc).__name__}), splitting into two magnitude slices (7..14 and 14..16.5)...")
        df1 = run_adql_sync(GAIA_SYNC, make_q(3000, 7.0, 14.0), timeout=75, retries=3)
        df2 = run_adql_sync(GAIA_SYNC, make_q(3000, 14.0, 16.5), timeout=75, retries=3)
        df = pd.concat([df1, df2], ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)

    df.to_csv(cache_path, index=False)
    return df


def query_openalex(sid: int) -> tuple[bool, str]:
    try:
        r = SESSION.get("https://api.openalex.org/works", params={"search": f'"{sid}"', "per-page": 3}, timeout=15)
        if r.status_code == 200:
            d = r.json()
            cnt = int(d.get("meta", {}).get("count") or 0)
            if cnt > 0:
                w = d.get("results", [{}])[0]
                info = f"{w.get('publication_date','')}: {w.get('title','')[:80]} ({w.get('doi','')})"
                return True, info
            return False, ""
        return False, f"HTTP_{r.status_code}"
    except Exception as exc:
        return False, f"ERR_{type(exc).__name__}"


def query_github_repo(sid: int) -> tuple[bool | None, str]:
    try:
        r = SESSION.get("https://api.github.com/search/repositories", params={"q": str(sid)}, timeout=12)
        if r.status_code == 200:
            d = r.json()
            cnt = int(d.get("total_count") or 0)
            if cnt > 0:
                names = [it.get("full_name", "") for it in d.get("items", [])[:3]]
                # Ignore user's own previous single-star repo if encountered
                ext_names = [n for n in names if not n.startswith("LouisonH/")]
                return len(ext_names) > 0, ";".join(ext_names)
            return False, ""
        return None, f"HTTP_{r.status_code}"
    except Exception as exc:
        return None, f"ERR_{type(exc).__name__}"


def query_simbad(ra: float, dec: float, radius_arcsec: float = 5.0) -> dict:
    q = f"""
    SELECT TOP 5 main_id, otype,
           DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep_arcsec
    FROM basic
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.8f})) = 1
    ORDER BY sep_arcsec ASC
    """
    try:
        df = run_adql_sync(SIMBAD_TAP, q, timeout=20)
        if len(df) == 0:
            return {"simbad_hit": False, "simbad_id": "", "simbad_otype": "", "simbad_sep": np.nan}
        row = df.iloc[0]
        return {
            "simbad_hit": True,
            "simbad_id": str(row["main_id"]).strip(),
            "simbad_otype": str(row["otype"]).strip(),
            "simbad_sep": round(float(row["sep_arcsec"]), 2),
        }
    except Exception as exc:
        return {"simbad_hit": None, "simbad_id": f"ERR:{type(exc).__name__}", "simbad_otype": "", "simbad_sep": np.nan}


def query_vsx(ra: float, dec: float, radius_arcsec: float = 5.0) -> dict:
    try:
        r = SESSION.get(
            VSX_URL,
            params={"view": "query.votable", "coords": f"{ra:.6f} {dec:+.6f}", "size": radius_arcsec, "unit": 3},
            timeout=20,
        )
        r.raise_for_status()
        root = ET.fromstring(r.text)
        fields = [el.attrib.get("name", "") for el in root.findall(".//FIELD")]
        trs = root.findall(".//TABLEDATA/TR")
        if not trs:
            return {"vsx_hit": False, "vsx_name": "", "vsx_type": "", "vsx_period": ""}
        vals = [td.text or "" for td in trs[0].findall("TD")]
        row = dict(zip(fields, vals))
        return {"vsx_hit": True, "vsx_name": row.get("Name", ""), "vsx_type": row.get("VarType", ""), "vsx_period": row.get("Period", "")}
    except Exception as exc:
        return {"vsx_hit": None, "vsx_name": f"ERR:{type(exc).__name__}", "vsx_type": "", "vsx_period": ""}


def check_vizier_and_alerce(ra: float, dec: float) -> dict:
    hits = []
    for label, cat in VIZIER_VAR_CATS:
        try:
            r = SESSION.get(
                f"https://vizier.cfa.harvard.edu/viz-bin/conesearch/{cat}",
                params={"RA": ra, "DEC": dec, "SR": 0.0028},
                timeout=15,
            )
            if r.status_code == 200 and r.text.count("<TR>") > 0:
                hits.append(f"{label}({r.text.count('<TR>')})")
        except Exception:
            pass
    ztf_oid = ""
    ztf_ndet = 0
    try:
        ra_al = SESSION.get("https://api.alerce.online/ztf/v1/objects/", params={"ra": ra, "dec": dec, "radius": 3.0}, timeout=12)
        if ra_al.status_code == 200:
            items = ra_al.json().get("items", [])
            if items:
                ztf_oid = items[0].get("oid", "")
                ztf_ndet = int(items[0].get("ndet") or 0)
    except Exception:
        pass
    return {
        "vizier_var_hits": "; ".join(hits),
        "vizier_clean": len(hits) == 0,
        "alerce_ztf_oid": ztf_oid,
        "alerce_ndet": ztf_ndet,
    }


def main() -> None:
    t0 = time.time()
    stats = {}

    bl_data = json.loads(BLITZ_BLOCKLIST.read_text()) if BLITZ_BLOCKLIST.exists() else {"source_ids": []}
    blocklist = set(int(x) for x in bl_data.get("source_ids", []))
    stats["rpinho_blocklist_ids"] = len(blocklist)

    print("[1/3] Fetching Gaia DR4 vari_summary bright/moderate dipper pool (TOP 6000)...")
    df_v = fetch_vari_pool()
    stats["step1a_vari_pool"] = len(df_v)
    print(f"  vari_summary pool: {len(df_v)} rows")

    print("[2/3] Intersecting with gaiadr4.nss_two_body_orbit (P > 30d, non-Eclipsing/Pulsation)...")
    ids_v = [int(x) for x in df_v["source_id"].tolist()]
    orb_parts = []
    for i in range(0, len(ids_v), 250):
        batch = ",".join(str(x) for x in ids_v[i : i + 250])
        q_orb = f"""
        SELECT source_id, solution_type, subtype, period, period_error,
               eccentricity, eccentricity_error, t_periastron, t_periastron_error,
               arg_periastron, arg_periastron_error, inclination, inclination_error,
               semi_major_axis, mass_function, semi_amplitude_primary,
               a_thiele_innes, b_thiele_innes, f_thiele_innes, g_thiele_innes,
               significance, gof
        FROM gaiadr4.nss_two_body_orbit
        WHERE source_id IN ({batch})
          AND period > 30.0
          AND significance > 5.0
          AND solution_type IN ('Orbital', 'AstroSpectroSB1', 'SB1', 'OrbitalAlternative', 'SB2', 'AstroSpectroSB2', 'VIMO')
        """
        orb_parts.append(run_adql_sync(GAIA_SYNC, q_orb, timeout=60))
    df_orb = pd.concat(orb_parts, ignore_index=True) if orb_parts else pd.DataFrame()
    stats["step1a_nss_raw_rows"] = len(df_orb)
    if len(df_orb) == 0:
        print("ZERO NSS intersections found.")
        (TRACK_DIR / "trackA_scan_stats.json").write_text(json.dumps(stats, indent=2))
        return

    df_orb["sol_prio"] = df_orb["solution_type"].map(SOL_PRIORITY).fillna(99)
    df_orb = df_orb.sort_values(["sol_prio", "significance"], ascending=[True, False]).drop_duplicates("source_id").reset_index(drop=True)
    stats["step1a_nss_unique_sources"] = len(df_orb)
    print(f"  Unique NSS x vari_summary intersections: {len(df_orb)} sources ({df_orb['solution_type'].value_counts().to_dict()})")

    ids_hit = [int(x) for x in df_orb["source_id"].tolist()]
    mass_parts, clf_parts, src_parts = [], [], []
    for i in range(0, len(ids_hit), 150):
        batch = ",".join(str(x) for x in ids_hit[i : i + 150])
        mass_parts.append(run_adql_sync(
            GAIA_SYNC,
            f"SELECT source_id, m1, m1_lower, m1_upper, m2, m2_lower, m2_upper, fluxratio FROM gaiadr4.nss_masses WHERE source_id IN ({batch})",
            timeout=60,
        ))
        clf_parts.append(run_adql_sync(
            GAIA_SYNC,
            f"""SELECT source_id, classifier_best_class_name AS dr4_class, classifier_best_class_prob AS dr4_prob,
                       prob_ecl, prob_ea_eb, prob_yso, prob_lpv, prob_rcb, prob_syst, prob_other
                FROM gaiadr4.vari_classifier_result WHERE source_id IN ({batch})""",
            timeout=60,
        ))
        src_parts.append(run_adql_sync(
            GAIA_SYNC,
            f"""SELECT source_id, ra, dec, l, b, phot_g_mean_mag, bp_rp, ruwe, parallax, parallax_error,
                       pmra, pmdec, ipd_frac_multi_peak, astrometric_excess_noise
                FROM gaiadr4.gaia_source WHERE source_id IN ({batch})""",
            timeout=60,
        ))

    df_m = pd.concat(mass_parts, ignore_index=True).drop_duplicates("source_id") if mass_parts else pd.DataFrame(columns=["source_id"])
    df_c = pd.concat(clf_parts, ignore_index=True).drop_duplicates("source_id") if clf_parts else pd.DataFrame(columns=["source_id"])
    df_s = pd.concat(src_parts, ignore_index=True).drop_duplicates("source_id") if src_parts else pd.DataFrame(columns=["source_id"])

    df_pool = (
        df_orb.merge(df_v, on="source_id", how="inner")
        .merge(df_m, on="source_id", how="left")
        .merge(df_c, on="source_id", how="left")
        .merge(df_s, on="source_id", how="inner")
    )
    mask_clf = (
        (df_pool["prob_ecl"].fillna(0.0) <= 0.4)
        & (df_pool["prob_ea_eb"].fillna(0.0) <= 0.4)
        & (df_pool["prob_syst"].fillna(0.0) <= 0.25)
        & (df_pool["prob_lpv"].fillna(0.0) <= 0.5)
    )
    df_pool = df_pool[mask_clf].sort_values(["sol_prio", "trimmed_range_mag_g_fov"], ascending=[True, False]).reset_index(drop=True)
    df_pool.to_csv(TRACK_DIR / "step1_orbital_dippers_all.csv", index=False)
    stats["step1a_after_clf_filter"] = len(df_pool)
    print(f"  After Gaia DR4 vari_classifier filter (ECL<=0.4 etc.): {len(df_pool)}")

    if len(df_pool) == 0:
        (TRACK_DIR / "trackA_scan_stats.json").write_text(json.dumps(stats, indent=2))
        return

    print("[3/3] Running v3 6-layer anti-collision & contamination firewall...")
    # Layer 1: rpinho blocklist + OpenAlex API (+ GitHub repo search throttled)
    df_pool["in_rpinho_blocklist"] = df_pool["source_id"].astype(int).isin(blocklist)
    oa_hits, oa_infos = [], []
    for _, r in df_pool.iterrows():
        sid = int(r["source_id"])
        hit, info = query_openalex(sid)
        oa_hits.append(hit)
        oa_infos.append(info)
        time.sleep(0.12)
    df_pool["in_openalex"] = oa_hits
    df_pool["openalex_info"] = oa_infos
    df_l1 = df_pool[(~df_pool["in_rpinho_blocklist"]) & (~df_pool["in_openalex"])].copy().reset_index(drop=True)
    stats["after_layer1_openalex_and_rpinho"] = len(df_l1)
    print(f"  Layer 1 (OpenAlex + rpinho blocklist): {len(df_pool)} -> {len(df_l1)}")

    # Layer 2: Gaia DR4 alerts + Gaia DR3 vari tables
    dr4_alert_ids, dr3_excl_ids, dr3_any_vari = set(), set(), set()
    ids_l1 = [int(x) for x in df_l1["source_id"].tolist()]
    for i in range(0, len(ids_l1), 100):
        batch = ",".join(str(x) for x in ids_l1[i : i + 100])
        try:
            da = run_adql_sync(
                GAIA_SYNC,
                f"SELECT mixed_in_source_id, alert_source_id FROM gaiadr4.alerts_mixedin_sourceids WHERE mixed_in_source_id IN ({batch}) OR alert_source_id IN ({batch})",
                timeout=60,
            )
            for col in ("mixed_in_source_id", "alert_source_id"):
                if col in da.columns:
                    dr4_alert_ids.update(int(x) for x in da[col].dropna().tolist())
        except Exception as exc:
            print("  DR4 alerts err:", exc)
        try:
            d3v = run_adql_sync(GAIA_SYNC, f"SELECT source_id FROM gaiadr3.vari_summary WHERE source_id IN ({batch})", timeout=60)
            dr3_any_vari.update(int(x) for x in d3v["source_id"].tolist())
            d3c = run_adql_sync(
                GAIA_SYNC,
                f"SELECT source_id, best_class_name FROM gaiadr3.vari_classifier_result WHERE source_id IN ({batch})",
                timeout=60,
            )
            for _, rc in d3c.iterrows():
                if str(rc["best_class_name"]) in {"ECL", "LPV", "RR", "CEP", "YSO", "AGN"}:
                    dr3_excl_ids.add(int(rc["source_id"]))
        except Exception as exc:
            print("  DR3 vari err:", exc)

    df_l1["in_dr4_alerts"] = df_l1["source_id"].astype(int).isin(dr4_alert_ids)
    df_l1["in_dr3_vari_any"] = df_l1["source_id"].astype(int).isin(dr3_any_vari)
    df_l1["in_dr3_excl_cls"] = df_l1["source_id"].astype(int).isin(dr3_excl_ids)
    df_l2 = df_l1[(~df_l1["in_dr4_alerts"]) & (~df_l1["in_dr3_excl_cls"]) & (~df_l1["in_dr3_vari_any"])].copy().reset_index(drop=True)
    stats["after_layer2_dr3_and_dr4alerts"] = len(df_l2)
    print(f"  Layer 2 (DR3 vari + DR4 alerts): {len(df_l1)} -> {len(df_l2)}")

    # Layer 3: SIMBAD & AAVSO VSX
    xm_rows = []
    for _, r in df_l2.iterrows():
        sim = query_simbad(float(r["ra"]), float(r["dec"]), 5.0)
        vsx = query_vsx(float(r["ra"]), float(r["dec"]), 5.0)
        xm_rows.append({**sim, **vsx})
        time.sleep(0.08)
    df_l2_xm = pd.concat([df_l2, pd.DataFrame(xm_rows)], axis=1) if len(df_l2) else df_l2
    if len(df_l2_xm):
        is_sim_var = df_l2_xm["simbad_otype"].isin(VAR_DISQUALIFY)
        df_l3 = df_l2_xm[(df_l2_xm["vsx_hit"] != True) & ((df_l2_xm["simbad_hit"] != True) | (~is_sim_var))].copy().reset_index(drop=True)
    else:
        df_l3 = df_l2_xm
    stats["after_layer3_simbad_vsx"] = len(df_l3)
    print(f"  Layer 3 (SIMBAD + VSX): {len(df_l2)} -> {len(df_l3)}")

    # Layer 4 & 5: VizieR 7 catalogs + ALeRCE
    viz_rows = []
    for _, r in df_l3.iterrows():
        viz_rows.append(check_vizier_and_alerce(float(r["ra"]), float(r["dec"])))
        time.sleep(0.08)
    df_l3_v = pd.concat([df_l3, pd.DataFrame(viz_rows)], axis=1) if len(df_l3) else df_l3
    df_l4 = df_l3_v[df_l3_v["vizier_clean"]].copy().reset_index(drop=True) if len(df_l3_v) else df_l3_v
    stats["after_layer4_vizier_7cats"] = len(df_l4)
    print(f"  Layer 4 (VizieR 7 variable/TNS catalogs): {len(df_l3)} -> {len(df_l4)}")

    # Layer 6: 5"/2" neighbor clean + GitHub repo check for clean survivors
    nb_rows = []
    for _, r in df_l4.iterrows():
        sid = int(r["source_id"])
        ra, dec, tg = float(r["ra"]), float(r["dec"]), float(r["phot_g_mean_mag"])
        qn = f"""
        SELECT source_id, phot_g_mean_mag,
               DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600.0 AS sep
        FROM gaiadr4.gaia_source
        WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {5.0/3600.0:.8f})) = 1
        """
        nb_df = run_adql_sync(GAIA_SYNC, qn, timeout=30)
        oth = nb_df[nb_df["source_id"] != sid]
        n5 = len(oth)
        n2 = int((oth["sep"] <= 2.0).sum()) if n5 > 0 else 0
        min_sep = round(float(oth["sep"].min()), 2) if n5 > 0 else np.nan
        bg = float(oth["phot_g_mean_mag"].min()) if n5 > 0 and oth["phot_g_mean_mag"].notna().any() else np.nan
        dg = round(bg - tg, 2) if not np.isnan(bg) else np.nan
        clean = not (n2 > 0 or (not np.isnan(dg) and dg < 2.0))
        gh_hit, gh_info = (False, "")
        if clean:
            gh_hit, gh_info = query_github_repo(sid)
            time.sleep(0.5)
        nb_rows.append({
            "n_nb_5arcsec": n5,
            "n_nb_2arcsec": n2,
            "nearest_nb_arcsec": min_sep,
            "delta_g_nb_minus_target": dg,
            "neighbor_clean": clean,
            "in_github_ext": gh_hit,
            "github_ext_info": gh_info,
        })
        time.sleep(0.08)

    df_l4_nb = pd.concat([df_l4, pd.DataFrame(nb_rows)], axis=1) if len(df_l4) else df_l4
    df_l6 = df_l4_nb[(df_l4_nb["neighbor_clean"]) & (df_l4_nb["in_github_ext"] != True)].copy().reset_index(drop=True) if len(df_l4_nb) else df_l4_nb
    stats["after_layer6_neighbor_and_github"] = len(df_l6)
    stats["total_scan_sec"] = round(time.time() - t0, 2)

    if len(df_l2_xm):
        df_l2_xm.to_csv(TRACK_DIR / "step1_pre_vizier_log.csv", index=False)
    df_l6.to_csv(TRACK_DIR / "step1_v3_firewall_survivors.csv", index=False)
    (TRACK_DIR / "trackA_scan_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"  Layer 6 (neighbor + GitHub clean): {len(df_l4)} -> {len(df_l6)} survivors! Done in {stats['total_scan_sec']}s.")


if __name__ == "__main__":
    main()
