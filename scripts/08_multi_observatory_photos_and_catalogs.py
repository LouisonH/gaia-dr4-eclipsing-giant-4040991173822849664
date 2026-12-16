#!/usr/bin/env python3
"""
Fetch multi-observatory, multi-wavelength telescope images (photographs/cutouts)
and cross-match additional international/space observatory catalogs for
Gaia DR4 4040991173822849664 (RA=265.681326, Dec=-35.945705).
"""
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import requests

TRACK = Path("/Users/hansenlouis/Desktop/HansenL/论文发表调研/HansenLouis_0o0_Louyee_HansenL/trackA_orbital_occultations")
CUTOUT_DIR = TRACK / "cutouts"
PLOT_DIR = TRACK / "plots"
CUTOUT_DIR.mkdir(exist_ok=True)

SID = "4040991173822849664"
RA = 265.681326
DEC = -35.945705

SESSION = requests.Session()
SESSION.trust_env = True


def fetch_cutouts():
    """Fetch 60x60 arcsec cutouts from multiple observatories via Legacy Surveys & CDS HiPS2FITS."""
    targets = [
        (
            "decaps2",
            "DECaPS2 Optical (g/r/i)\nCTIO Blanco 4m (Chile)",
            f"https://www.legacysurveys.org/viewer/cutout.jpg?ra={RA}&dec={DEC}&size=240&layer=decaps2&pixscale=0.25",
            None,
        ),
        (
            "dss2",
            "DSS2 Color Optical (1990s)\nUK Schmidt 1.2m (Australia)",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
            {"hips": "CDS/P/DSS2/color", "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
        ),
        (
            "vvv",
            "ESO VVV Near-IR (J/H/Ks)\nParanal VISTA 4.1m (Chile)",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
            {"hips": "CDS/P/VISTA/VVV/DR4/ColorJYZ", "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
        ),
        (
            "2mass",
            "2MASS Near-IR (J/H/Ks)\nCTIO 1.3m (1998–2001)",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
            {"hips": "CDS/P/2MASS/color", "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
        ),
        (
            "unwise",
            "unWISE Mid-IR (W1/W2)\nNASA WISE Space Telescope",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
            {"hips": "CDS/P/unWISE/color-W2-W1W2-W1", "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
        ),
        (
            "skymapper",
            "SkyMapper Optical (g/r/i)\nANU Siding Spring 1.35m",
            "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
            {"hips": "CDS/P/Skymapper-color-IRG", "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
        ),
    ]

    fetched = []
    for key, title, url, params in targets:
        out_file = CUTOUT_DIR / f"{SID}_{key}_60arcsec.jpg"
        ok = False
        # Try primary URL, and fallback to alaskybis if alasky fails
        urls_to_try = [url]
        if "alasky.cds.unistra.fr" in url:
            urls_to_try.append(url.replace("alasky.cds.unistra.fr", "alaskybis.cds.unistra.fr"))
            if key == "vvv":
                # Also try standard VVV DR4 Ks or color HIPS if ColorJYZ is unavailable
                pass

        for u in urls_to_try:
            try:
                r = SESSION.get(u, params=params, timeout=25)
                if r.status_code == 200 and len(r.content) > 1500:
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    # Reject all-black images
                    if np.array(img).mean() > 2.0:
                        img.save(out_file, quality=95)
                        print(f"  PHOTO OK  {key:10s}: {out_file.name} ({len(r.content)/1024:.1f} KB, mean={np.array(img).mean():.1f})")
                        fetched.append((key, title, out_file))
                        ok = True
                        break
                    else:
                        print(f"  PHOTO BLANK {key}: mean={np.array(img).mean():.2f}")
                else:
                    print(f"  PHOTO HTTP {r.status_code} {key} ({u[:45]}), len={len(r.content)}")
            except Exception as e:
                print(f"  PHOTO ERR {key} ({u[:45]}): {type(e).__name__}")
        if not ok and key == "vvv":
            # Fallback VVV HIPS ID
            for alt_hips in ["CDS/P/VISTA/VVV/DR4/Ks", "CDS/P/allWISE/color"]:
                try:
                    r = SESSION.get(
                        "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
                        params={"hips": alt_hips, "ra": RA, "dec": DEC, "fov": 1.0 / 60.0, "width": 240, "height": 240, "format": "jpg"},
                        timeout=25,
                    )
                    if r.status_code == 200 and len(r.content) > 1500:
                        img = Image.open(io.BytesIO(r.content)).convert("RGB")
                        if np.array(img).mean() > 2.0:
                            img.save(out_file, quality=95)
                            print(f"  PHOTO OK  {key:10s} (fallback {alt_hips}): {out_file.name}")
                            fetched.append((key, f"ESO VVV Near-IR (Ks)\nParanal VISTA 4.1m (Chile)", out_file))
                            ok = True
                            break
                except Exception:
                    pass
    return fetched


def query_multi_observatory_catalogs():
    """Query additional international & space observatory catalogs via VizieR CfA mirror."""
    VIZ = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    catalogs = [
        ("ESO_VISTA_VVV_DR2", "II/348/vvv2", "3"),
        ("ESO_VISTA_VVV_DR4", "II/376/vvv4", "3"),
        ("ESO_VST_VPHAS_DR2", "II/341/vphasp", "3"),
        ("ESO_DENIS_NIR", "B/denis/denis", "3"),
        ("NASA_Spitzer_GLIMPSE", "II/293/glimpse", "3"),
        ("NASA_CatWISE2020", "II/365/catwise", "3"),
        ("JAXA_AKARI_IRC", "II/297/irc", "5"),
        ("AAVSO_APASS_DR9", "II/336/apass9", "3"),
        ("NASA_GALEX_AIS", "II/335/galex_ais", "5"),
        ("ASKAP_RACS_Radio", "J/PASA/38/e058/racs", "5"),
        ("NRAO_NVSS_Radio", "VIII/65/nvss", "10"),
        ("USNO_UCAC4", "I/322A/out", "3"),
        ("VizieR_TESS_TIC82", "IV/39/tic82", "2"),
        ("Gaia_DR3_BailerJones", "I/352/gedr3dis", "2"),
    ]
    results = {}
    for label, src, rad in catalogs:
        try:
            r = SESSION.get(
                VIZ,
                params={"-source": src, "-c": f"{RA:.6f} {DEC:.6f}", "-c.rs": rad, "-out.max": "2"},
                timeout=18,
            )
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) >= 4:
                hdr = [c.strip() for c in lines[0].split("\t")]
                vals = [v.strip() for v in lines[3].split("\t")]
                row = {k: v for k, v in zip(hdr, vals) if v}
                results[label] = {"catalog": src, "status": "HIT", "row": row}
                # Print compact summary
                short = {k: row[k] for k in list(row.keys())[:10]}
                print(f"  HIT {label:22s} ({src}): {short}")
            else:
                results[label] = {"catalog": src, "status": "0_HITS"}
                print(f"  0   {label:22s} ({src})")
        except Exception as e:
            results[label] = {"catalog": src, "status": f"ERR:{type(e).__name__}"}
            print(f"  ERR {label:22s} ({src}): {type(e).__name__}")

    # Also query SkyMapper DR4 directly from ANU TAP/cone API
    try:
        r = SESSION.get(
            "https://api.skymapper.nci.org.au/public/tap/sync",
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "json",
                "QUERY": f"SELECT TOP 1 object_id, raj2000, dej2000, u_psf, e_u_psf, v_psf, e_v_psf, g_psf, e_g_psf, r_psf, e_r_psf, i_psf, e_i_psf, z_psf, e_z_psf, ngood FROM dr4.master WHERE 1=CONTAINS(POINT('ICRS', raj2000, dej2000), CIRCLE('ICRS', {RA}, {DEC}, 0.001))",
            },
            timeout=25,
        )
        if r.status_code == 200:
            js = r.json()
            rows = js.get("data", [])
            if rows:
                cols = [m["name"] for m in js["metadata"]]
                row = {k: v for k, v in zip(cols, rows[0]) if v is not None}
                results["ANU_SkyMapper_DR4"] = {"catalog": "dr4.master", "status": "HIT", "row": row}
                print(f"  HIT ANU_SkyMapper_DR4      (dr4.master): {row}")
            else:
                results["ANU_SkyMapper_DR4"] = {"catalog": "dr4.master", "status": "0_HITS"}
                print("  0   ANU_SkyMapper_DR4")
        else:
            print(f"  ERR ANU_SkyMapper_DR4: HTTP {r.status_code}")
    except Exception as e:
        print(f"  ERR ANU_SkyMapper_DR4: {type(e).__name__}")

    return results


def make_gallery(fetched):
    if not fetched:
        print("No cutouts fetched; skipping gallery.")
        return
    n = len(fetched)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.4, 4.0 * nrows), dpi=220)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")

    for ax, (key, title, path) in zip(axes, fetched):
        img = np.array(Image.open(path))
        ax.imshow(img)
        h, w = img.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        # Open crosshair so the star itself is completely unobstructed!
        gap, arm = 10, 24
        kw = dict(color="#00ff88", lw=1.3, alpha=0.95)
        ax.plot([cx - arm, cx - gap], [cy, cy], **kw)
        ax.plot([cx + gap, cx + arm], [cy, cy], **kw)
        ax.plot([cx, cx], [cy - arm, cy - gap], **kw)
        ax.plot([cx, cx], [cy + gap, cy + arm], **kw)
        # 10 arcsec scale bar (60" FOV -> 10" = w/6 px)
        bar_len = w / 6.0
        ax.plot([14, 14 + bar_len], [h - 16, h - 16], color="white", lw=2.2)
        ax.text(14 + bar_len / 2.0, h - 24, '10"', color="white", fontsize=8.5, ha="center", va="bottom", fontweight="bold")
        # N / E compass in top-left
        ax.text(12, 20, "N ↑  E ←", color="white", fontsize=8.0, fontweight="bold", bbox=dict(facecolor="black", alpha=0.45, pad=1.5, edgecolor="none"))
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Gaia DR4 {SID} (TIC 193778040) — Multi-Observatory 60\"×60\" Sky Photographs (Optical → Near-IR → Mid-IR)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = PLOT_DIR / f"{SID}_multi_observatory_photos.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("Saved gallery:", out_png)


def main():
    print("=== 1. Fetching Multi-Observatory Photographs (60x60 arcsec) ===")
    fetched = fetch_cutouts()
    make_gallery(fetched)

    print("\n=== 2. Cross-Matching Additional International & Space Observatories ===")
    cat_results = query_multi_observatory_catalogs()

    out_json = TRACK / f"multi_observatory_crossmatch_{SID}.json"
    out_json.write_text(json.dumps({"source_id": SID, "photos": [k for k, _, _ in fetched], "catalogs": cat_results}, indent=2, ensure_ascii=False))
    print("Saved:", out_json)


if __name__ == "__main__":
    main()
