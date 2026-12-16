# Gaia DR4 4040991173822849664 (TIC 193778040): A Near-Edge-On ~457.7-Day Eclipsing Red Giant Binary Candidate

- **Author:** Yuze Luo (ORCID: [0009-0004-9034-089X](https://orcid.org/0009-0004-9034-089X))
- **Affiliation:** School of Automation Science and Engineering, South China University of Technology, Guangzhou, China
- **Zenodo Archive (v2.1.0):** [10.5281/zenodo.25270274](https://doi.org/10.5281/zenodo.25270274) | **Concept DOI:** [10.5281/zenodo.25236895](https://doi.org/10.5281/zenodo.25236895)
- **Skydex Live Index:** [skydex.org/gaia-dr4-4040991173822849664-eclipsing-giant](https://skydex.org/gaia-dr4-4040991173822849664-eclipsing-giant)

## Key Verified Parameters

| Parameter | Value | Source / Method |
| :--- | :--- | :--- |
| Identifiers | Gaia DR4 `4040991173822849664`, TIC `193778040`, 2MASS `J17424351-3556445`, AllWISE `J174243.51-355644.4`, VVV `J174243.52-355644.46`, UCAC4 `271-111122` | Multi-archive cross-match |
| Coordinates (ICRS, J2017.5) | `RA = 265.681326°`, `Dec = -35.945705°` (`l = 353.703°`, `b = -3.146°`) | Gaia DR4 `gaia_source` |
| Parallax / Distance | `0.6065 ± 0.0121 mas` / `1648.9 pc` | Gaia DR4 `gaia_source` |
| Gaia DR4 3D Astrometric Orbit | `P_astro = 454.36 ± 8.08 d`, `i = 88.35° ± 6.15°` (near-edge-on, consistent with `i = 90°`), `e = 0.149 ± 0.279` (compatible with circular), `a0 = 0.1030 mas`, `significance = 7.59` | Gaia DR4 `nss_two_body_orbit` |
| Photometric Eclipse Ephemeris | Preliminary `P_ecl ≈ 457.7 d` (`457.68 d`, `T0 = MJD 57854.09`; sparse single-night sampling leaves mid-eclipse centers uncertain within `~±2–3 d`); single-night secondary-eclipse candidate at `φ ≈ 0.435` (possibly eccentric) | ASAS-SN `V` (`305` measurements across `174` nights) + Gaia DR4 (`n_G = 87`) |
| Eclipse Depths | Primary: `ΔG = 0.465`, `ΔV = 0.459 mag`; Candidate secondary: `ΔV = 0.183 mag` | Gaia DR4 & ASAS-SN |
| Raw AL Period-Consistency Check | `P_best = 457.0 d`, `a0 = 0.1028 mas` (`Δχ² = 206.3` formal / `Δχ² = 79.6` adding `agis_source_excess_noise = 0.033 mas` in quadrature, 84 transits) | Gaia DR4 `EPOCH_ASTROMETRY` |
| Gaia RVS Radial Velocity | `-51.96` to `-17.58 km/s` (`ΔRV = 34.4 km/s`, `n = 14` RV transits over `1283.3 d`, `rv_chisq_pvalue = 0.0`, `scan_angle_signal_significance = 0.91`); variable `vbroad = 17.35–52.07 km/s` (`n = 12` transits) | Gaia DR4 `all_source_rvs` |
| TESS FFI Consistency Check | Sectors 39, 66, 93 (`21,428` clean cadences, `MAD σ = 5.0–6.7 mmag`, no eclipses) — consistent with preliminary ephemeris; Sector 66 excludes `E = 5` primary eclipses for `P ∈ [448.57, 453.32] d` | MAST `TESScut` |
| Multi-Band Photometry & Extinction | `V = 13.150` (APASS) / `13.156` (Gaia GSPC) / `13.173` (ASAS-SN) — no evidence for significant blending; `W1 - W2 = -0.049`, `W2 - W3 = +0.026`, `W3 - W4 = +0.048` — no evidence for significant dust excess; NAOC Bai et al. (2019, 2020) `Teff = 4585 ± 207 K`, `E(BP-RP) = 0.954 ± 0.028` -> `A_V = 2.31 mag`, `M_G = -0.67 mag` (Wang & Chen 2019) | APASS / GSPC / 2MASS / AllWISE / NAOC |
| Physical Nature (Candidate) | Strong multi-modal, likely detached eclipsing red giant binary candidate with a luminous (likely evolved) companion (`m2 ≳ 1.04 M☉` assuming `m1 = 1.153 M☉, i = 88°, e = 0.15`, or `≳ 0.99 M☉` at `e = 0.3`); photocenter dilution (`a0/α_rel = 0.110`) is compatible with `L2/L1 ≈ 0.64` and strongly disfavors a dark compact companion | Model-dependent coupled estimate |
| Next Primary Planning Window (`E = 8`) | **2027 April (`MJD 61515 ± 15 d`)** (planning window under assumed `±2–3 d` timing uncertainty, not a formal measured confidence interval) | Linear projection |
