# Gaia DR4 4040991173822849664 (TIC 193778040): An Uncataloged ~457.7-Day Edge-On Eclipsing Red Giant Binary

- **Author:** Yuze Luo (ORCID: [0009-0004-9034-089X](https://orcid.org/0009-0004-9034-089X))
- **Affiliation:** School of Automation Science and Engineering, South China University of Technology, Guangzhou, China
- **Zenodo Archive (v2.1.0):** [10.5281/zenodo.25270274](https://doi.org/10.5281/zenodo.25270274) | **Concept DOI (Always Latest):** [10.5281/zenodo.25236895](https://doi.org/10.5281/zenodo.25236895)
- **Skydex Live Index:** [skydex.org/gaia-dr4-4040991173822849664-eclipsing-giant](https://skydex.org/gaia-dr4-4040991173822849664-eclipsing-giant) (Update PR: [#1850](https://github.com/macrogrants/skydex/pull/1850))
- **Archive Version:** `v2.1.0` (2026-12-16, peer-review-audited)

## Key Verified Parameters

| Parameter | Value | Source / Method |
| :--- | :--- | :--- |
| Identifiers | Gaia DR4 `4040991173822849664`, TIC `193778040`, 2MASS `J17424351-3556445`, AllWISE `J174243.51-355644.4`, VVV `J174243.52-355644.46`, UCAC4 `271-111122` | Multi-archive cross-match |
| Coordinates (ICRS, J2017.5) | `RA = 265.681326°`, `Dec = -35.945705°` (`l = 353.703°`, `b = -3.146°`) | Gaia DR4 `gaia_source` |
| Parallax / Distance | `0.6065 ± 0.0121 mas` / `1648.9 pc` | Gaia DR4 `gaia_source` |
| Gaia DR4 3D Astrometric Orbit | `P_astro = 454.36 ± 8.08 d`, `i = 88.35° ± 6.15°`, `a0 = 0.1030 mas`, `significance = 7.59` | Gaia DR4 `nss_two_body_orbit` |
| Photometric Eclipse Ephemeris | Preliminary `P_ecl ≈ 457.7 d` (`457.68 d`, `T0 = MJD 57854.09`, `φ_sec ≈ 0.435`; sparse single-night sampling leaves mid-eclipse centers uncertain within `~±2–3 d`) | ASAS-SN `V` (`305` measurements across `174` nights) + Gaia DR4 (`n_G = 87`) |
| Eclipse Depths | Primary: `ΔG = 0.465`, `ΔV = 0.459 mag`; Secondary: `ΔV = 0.183 mag` | Gaia DR4 & ASAS-SN |
| Raw AL Period-Consistency Check | `P_best = 457.0 d`, `a0 = 0.1028 mas` (`Δχ² = 206.3` formal CCD errors / `Δχ² = 79.6` adding `agis_source_excess_noise = 0.033 mas` in quadrature, 84 transits) | Gaia DR4 `EPOCH_ASTROMETRY` |
| Gaia RVS Radial Velocity | `-51.96` to `-17.58 km/s` (`ΔRV = 34.4 km/s`, `n = 14` RV transits over `1283.3 d`, `rv_chisq_pvalue = 0.0`, `scan_angle_signal_significance = 0.91`); variable `vbroad = 17.35–52.07 km/s` (`n = 12` transits) | Gaia DR4 `all_source_rvs` |
| TESS FFI Verification | Sectors 39, 66, 93 (`21,428` clean cadences, `MAD σ = 5.0–6.7 mmag`, zero eclipses); Sector 66 excludes `E = 5` primary eclipses for `P ∈ [448.57, 453.32] d` | MAST `TESScut` |
| Multi-Band Photometry & Extinction | `V = 13.150` (APASS) / `13.156` (Gaia GSPC) / `13.173` (ASAS-SN); `W1 - W2 = -0.049`, `W2 - W3 = +0.026`, `W3 - W4 = +0.048` (dust-free); NAOC Bai et al. (2019, 2020) `Teff = 4585 ± 207 K`, `E(BP-RP) = 0.954 ± 0.028` -> `A_V = 2.31 mag`, `M_G = -0.67 mag` (Wang & Chen 2019) | APASS / GSPC / 2MASS / AllWISE / NAOC |
| Physical Nature | Detached double-luminous red giant binary (`m1 ≈ 1.153 M☉`, `m2 ≥ 1.04 M☉`, `R_L1 = 125 R☉ >> R1 = 18.74 R☉`); photocenter dilution (`a0/α_rel = 0.110`) is compatible with `L2/L1 ≈ 0.64` and strongly disfavors a dark compact companion | Coupled RV + astrometry + photometry |
| Next Primary Eclipse Window (`E = 8`) | **2027 April (`MJD 61515 ± 15 d`)** (observable from southern facilities, Lijiang 2.4m at `27.4°`, and Antarctic AST3 at `45.5°`) | Propagated linear ephemeris |

## Repository Structure

- `manuscript/`: RNAAS Research Note (`.md`, `.tex`, `.pdf`, 300-DPI Figure 1), AAVSO VSX / outreach notes, and full Chinese evidence dossier.
- `data/`: Verified JSON parameter summaries (`discovery`, `all_source_rvs`, `binary_physics_model`, `tess_and_sed`, `chinese_obs_and_catalogs`, `multi_observatory_crossmatch`) and `data/lightcurves/` (Gaia DR4 photometry & raw `EPOCH_ASTROMETRY`, ASAS-SN `V`, NEOWISE-R, TESS Sectors 39/66/93).
- `plots/` & `cutouts/`: 300-DPI RNAAS Figure 1, 6-observatory sky photograph gallery (DECaPS2, DSS2, SkyMapper, ESO VISTA VVV, 2MASS, unWISE), TESS 3-sector & SED plot, astrometry refit plot, and raw cutouts.
- `scripts/`: End-to-end reproducible Python scripts (`01b`–`08` and standalone `verify_binary.py`).
