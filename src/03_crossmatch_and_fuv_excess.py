"""
Step 3: Propagate Gaia DR4 (`J2017.5`) coordinates to the AstroSat UVIT DR1
observation epoch (`J2017.0`), perform exact 3D unit-sphere cKDTree
cross-matching (<= 2.0"), compute Astrometric Mass Ratio Function (AMRF) &
implied dark-companion mass M2_dark (using exact Thiele-Innes fallback when
semi_major_axis is NULL), and compute physical Far-UV excess (`fuv_excess_mag`)
relative to cool main-sequence photospheric limits.

Saves:
  - `outputs/03_all_uvit_gaia_matches.csv`
  - `outputs/03_fuv_excess_candidates.csv`
  - `outputs/03_match_summary.json`
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.spatial import cKDTree

OUT_DIR = Path("outputs")
CACHE_DIR = Path("data_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_UVIT_EPOCH = 2017.0
DEFAULT_GAIA_EPOCH = 2017.5

# Conservative single main-sequence star lower envelope for (FUV_AB - G_Vega) vs (BP - RP)
MS_BPRP_GRID = np.array([0.40, 0.60, 0.70, 0.82, 1.05, 1.40, 1.80, 2.20, 3.00, 4.50])
MS_FUV_MINUS_G_FLOOR = np.array([4.0, 6.5, 8.0, 9.5, 11.8, 13.5, 14.2, 14.6, 15.0, 15.2])

# Empirical Pecaut & Mamajek main-sequence M_G -> primary mass M1 (Msun)
MG_GRID = np.array([1.0, 2.0, 3.0, 4.0, 4.67, 5.5, 6.5, 7.5, 8.5, 9.5, 11.0, 13.0])
M1_GRID = np.array([2.1, 1.7, 1.4, 1.15, 1.00, 0.88, 0.75, 0.64, 0.54, 0.43, 0.28, 0.14])


def estimate_m1_from_mg(mg: float) -> float:
    if not np.isfinite(mg):
        return 1.0
    return float(np.interp(mg, MG_GRID, M1_GRID))


def thiele_innes_to_a0(A, B, F, G) -> float:
    if not all(np.isfinite(x) for x in (A, B, F, G)):
        return np.nan
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = max(0.0, u * u - v * v)
    return float(math.sqrt(max(0.0, u + math.sqrt(disc))))


def solve_q_from_amrf(amrf: float) -> float:
    """Solve q / (1 + q)^(2/3) = amrf for dark companion mass ratio q = M2 / M1."""
    if not np.isfinite(amrf) or amrf <= 0.0:
        return np.nan
    f = lambda q: q / ((1.0 + q) ** (2.0 / 3.0)) - amrf
    try:
        if f(50.0) < 0:
            return np.nan
        return float(brentq(f, 1e-6, 50.0, maxiter=100))
    except Exception:
        return np.nan


def compute_sb1_mass_func(period_d: float, k1_kms: float, ecc: float) -> float:
    """Spectroscopic binary mass function f(M) in solar masses."""
    if not (np.isfinite(period_d) and np.isfinite(k1_kms) and period_d > 0 and k1_kms > 0):
        return np.nan
    e = ecc if (np.isfinite(ecc) and 0.0 <= ecc < 0.99) else 0.0
    return float(1.0361e-7 * ((1.0 - e * e) ** 1.5) * (k1_kms ** 3) * period_d)


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    return np.column_stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])


def main():
    uvit_df = pd.read_csv(CACHE_DIR / "uvit_dr1_fuv.csv.gz", low_memory=False)
    gaia_df = pd.read_csv(CACHE_DIR / "gaia_dr4_nss_in_uvit.csv.gz", low_memory=False)
    print(f"[STEP 3] Cross-matching {len(gaia_df)} Gaia DR4 orbits against {len(uvit_df)} AstroSat UVIT FUV sources...")

    ra = pd.to_numeric(gaia_df["gs_ra"] if "gs_ra" in gaia_df.columns else gaia_df["ra"], errors="coerce")
    dec = pd.to_numeric(gaia_df["gs_dec"] if "gs_dec" in gaia_df.columns else gaia_df["dec"], errors="coerce")
    plx = pd.to_numeric(gaia_df["parallax"] if "parallax" in gaia_df.columns else gaia_df.get("gs_parallax"), errors="coerce")
    plx_err = pd.to_numeric(gaia_df["parallax_error"] if "parallax_error" in gaia_df.columns else gaia_df.get("gs_parallax_error"), errors="coerce")
    pmra = pd.to_numeric(gaia_df["pmra"] if "pmra" in gaia_df.columns else gaia_df.get("gs_pmra"), errors="coerce").fillna(0.0)
    pmdec = pd.to_numeric(gaia_df["pmdec"] if "pmdec" in gaia_df.columns else gaia_df.get("gs_pmdec"), errors="coerce").fillna(0.0)
    ref_ep = pd.to_numeric(gaia_df.get("ref_epoch", DEFAULT_GAIA_EPOCH), errors="coerce").fillna(DEFAULT_GAIA_EPOCH)

    dt_yr = DEFAULT_UVIT_EPOCH - ref_ep
    cos_dec = np.clip(np.cos(np.deg2rad(dec.fillna(0.0))), 0.05, 1.0)
    ra_prop = (ra + (pmra * dt_yr) / (3600000.0 * cos_dec)) % 360.0
    dec_prop = np.clip(dec + (pmdec * dt_yr) / 3600000.0, -90.0, 90.0)

    gaia_df["ra_gaia"] = ra
    gaia_df["dec_gaia"] = dec
    gaia_df["ra_uvit_epoch"] = ra_prop
    gaia_df["dec_uvit_epoch"] = dec_prop
    gaia_df["plx_use"] = plx
    gaia_df["plx_err_use"] = plx_err
    gaia_df["pm_tot_mas_yr"] = np.hypot(pmra, pmdec)

    valid_g = gaia_df["ra_uvit_epoch"].notna() & gaia_df["dec_uvit_epoch"].notna()
    gaia_df = gaia_df[valid_g].reset_index(drop=True)

    xyz_uvit = radec_to_xyz(uvit_df["uvit_ra"].to_numpy(float), uvit_df["uvit_dec"].to_numpy(float))
    xyz_gaia = radec_to_xyz(gaia_df["ra_uvit_epoch"].to_numpy(float), gaia_df["dec_uvit_epoch"].to_numpy(float))

    tree = cKDTree(xyz_uvit)
    max_arcsec = 2.0
    max_chord = 2.0 * math.sin(math.radians(max_arcsec / 3600.0) / 2.0)

    dists, idxs = tree.query(xyz_gaia, k=1, distance_upper_bound=max_chord)
    matched_mask = np.isfinite(dists) & (idxs < len(uvit_df))
    n_matched = int(matched_mask.sum())
    print(f"[MATCH] Found {n_matched} Gaia DR4 NSS binary orbits matched to AstroSat UVIT FUV within {max_arcsec}\"!")

    if n_matched == 0:
        raise RuntimeError("Zero cross-matches found; inspect coordinate columns in outputs/01_uvit_schema.json and 02_gaia_dr4_schema.json.")

    g_sub = gaia_df.loc[matched_mask].reset_index(drop=True)
    u_sub = uvit_df.iloc[idxs[matched_mask]].reset_index(drop=True)
    sep_arcsec = np.rad2deg(2.0 * np.arcsin(np.clip(dists[matched_mask] / 2.0, 0.0, 1.0))) * 3600.0

    rows = []
    for i in range(n_matched):
        g = g_sub.iloc[i]
        u = u_sub.iloc[i]

        g_mag = float(g["phot_g_mean_mag"]) if pd.notna(g.get("phot_g_mean_mag")) else np.nan
        bp_mag = float(g["phot_bp_mean_mag"]) if pd.notna(g.get("phot_bp_mean_mag")) else np.nan
        rp_mag = float(g["phot_rp_mean_mag"]) if pd.notna(g.get("phot_rp_mean_mag")) else np.nan
        bp_rp = float(g["bp_rp"]) if pd.notna(g.get("bp_rp")) else np.nan
        if not np.isfinite(bp_rp) and np.isfinite(bp_mag) and np.isfinite(rp_mag):
            bp_rp = bp_mag - rp_mag

        teff = float(g["teff_gspphot"]) if pd.notna(g.get("teff_gspphot")) else np.nan
        ag = float(g["ag_gspphot"]) if pd.notna(g.get("ag_gspphot")) else 0.0
        ebprp = float(g["ebpminrp_gspphot"]) if pd.notna(g.get("ebpminrp_gspphot")) else 0.0
        bp_rp_0 = bp_rp - ebprp if np.isfinite(bp_rp) else np.nan

        plx_i = float(g["plx_use"]) if pd.notna(g.get("plx_use")) else np.nan
        plx_e = float(g["plx_err_use"]) if pd.notna(g.get("plx_err_use")) else np.nan
        dist_pc = (1000.0 / plx_i) if (np.isfinite(plx_i) and plx_i > 0.1) else np.nan
        mg_abs = (g_mag - 5.0 * math.log10(dist_pc) + 5.0 - ag) if (np.isfinite(g_mag) and np.isfinite(dist_pc) and dist_pc > 0) else np.nan

        fuv_mag = float(u["best_fuv_mag"])
        fuv_err = float(u["best_fuv_err"]) if pd.notna(u.get("best_fuv_err")) else np.nan
        nuv_mag = float(u["best_nuv_mag"]) if pd.notna(u.get("best_nuv_mag")) else np.nan
        fuv_minus_g = fuv_mag - g_mag if np.isfinite(g_mag) else np.nan
        fuv_minus_nuv = (fuv_mag - nuv_mag) if np.isfinite(nuv_mag) else np.nan

        color_for_model = bp_rp_0 if (np.isfinite(bp_rp_0) and bp_rp_0 > 0.2) else bp_rp
        expected_fuv_minus_g = float(np.interp(color_for_model, MS_BPRP_GRID, MS_FUV_MINUS_G_FLOOR)) if np.isfinite(color_for_model) else np.nan
        fuv_excess_mag = (expected_fuv_minus_g - fuv_minus_g) if (np.isfinite(expected_fuv_minus_g) and np.isfinite(fuv_minus_g)) else np.nan

        period_d = float(g["period"]) if pd.notna(g.get("period")) else np.nan
        ecc = float(g["eccentricity"]) if pd.notna(g.get("eccentricity")) else np.nan
        sig = float(g["significance"]) if pd.notna(g.get("significance")) else np.nan

        a0_mas = float(g["semi_major_axis"]) if pd.notna(g.get("semi_major_axis")) else np.nan
        if not np.isfinite(a0_mas):
            a0_mas = thiele_innes_to_a0(
                g.get("a_thiele_innes", np.nan),
                g.get("b_thiele_innes", np.nan),
                g.get("f_thiele_innes", np.nan),
                g.get("g_thiele_innes", np.nan),
            )

        m1_est = estimate_m1_from_mg(mg_abs)
        amrf = np.nan
        q_dark = np.nan
        m2_dark = np.nan
        if np.isfinite(a0_mas) and np.isfinite(plx_i) and plx_i > 0.2 and np.isfinite(period_d) and period_d > 0:
            amrf = (a0_mas / plx_i) * (m1_est ** (-1.0 / 3.0)) * ((period_d / 365.25) ** (-2.0 / 3.0))
            q_dark = solve_q_from_amrf(amrf)
            if np.isfinite(q_dark):
                m2_dark = q_dark * m1_est

        k1 = float(g["semi_amplitude_primary"]) if pd.notna(g.get("semi_amplitude_primary")) else np.nan
        fm_sb1 = compute_sb1_mass_func(period_d, k1, ecc)

        is_cool_primary = bool(
            (np.isfinite(bp_rp) and bp_rp >= 0.72)
            and (not np.isfinite(teff) or teff <= 6250.0)
        )
        fuv_snr_ok = bool(not np.isfinite(fuv_err) or fuv_err <= 0.25)
        orbit_ok = bool(not np.isfinite(sig) or sig >= 5.0)
        plx_ok = bool(np.isfinite(plx_i) and plx_i > 0.1 and (not np.isfinite(plx_e) or (plx_i / max(plx_e, 1e-6)) >= 3.0))

        is_fuv_excess_cand = bool(
            is_cool_primary
            and np.isfinite(fuv_excess_mag)
            and fuv_excess_mag >= 3.0
            and fuv_snr_ok
            and orbit_ok
        )

        rows.append({
            "source_id": int(g["source_id"]),
            "ra_gaia": round(float(g["ra_gaia"]), 6),
            "dec_gaia": round(float(g["dec_gaia"]), 6),
            "uvit_ra": round(float(u["uvit_ra"]), 6),
            "uvit_dec": round(float(u["uvit_dec"]), 6),
            "sep_arcsec": round(float(sep_arcsec[i]), 3),
            "pm_tot_mas_yr": round(float(g["pm_tot_mas_yr"]), 2),
            "solution_type": str(g.get("solution_type", "")),
            "significance": round(sig, 2) if np.isfinite(sig) else None,
            "gof": round(float(g["gof"]), 2) if pd.notna(g.get("gof")) else None,
            "period_d": round(period_d, 3) if np.isfinite(period_d) else None,
            "eccentricity": round(ecc, 3) if np.isfinite(ecc) else None,
            "parallax_mas": round(plx_i, 4) if np.isfinite(plx_i) else None,
            "parallax_snr": round(plx_i / plx_e, 1) if (np.isfinite(plx_i) and np.isfinite(plx_e) and plx_e > 0) else None,
            "dist_pc": round(dist_pc, 1) if np.isfinite(dist_pc) else None,
            "phot_g_mean_mag": round(g_mag, 3) if np.isfinite(g_mag) else None,
            "phot_bp_mean_mag": round(bp_mag, 3) if np.isfinite(bp_mag) else None,
            "phot_rp_mean_mag": round(rp_mag, 3) if np.isfinite(rp_mag) else None,
            "bp_rp": round(bp_rp, 3) if np.isfinite(bp_rp) else None,
            "bp_rp_0": round(bp_rp_0, 3) if np.isfinite(bp_rp_0) else None,
            "mg_abs": round(mg_abs, 2) if np.isfinite(mg_abs) else None,
            "teff_gspphot": round(teff, 0) if np.isfinite(teff) else None,
            "ag_gspphot": round(ag, 3),
            "ruwe": round(float(g["ruwe"]), 2) if pd.notna(g.get("ruwe")) else None,
            "fuv_band": str(u["best_fuv_band"]),
            "fuv_mag": round(fuv_mag, 3),
            "fuv_err": round(fuv_err, 3) if np.isfinite(fuv_err) else None,
            "nuv_band": str(u.get("best_nuv_band", "")),
            "nuv_mag": round(nuv_mag, 3) if np.isfinite(nuv_mag) else None,
            "fuv_minus_g": round(fuv_minus_g, 3) if np.isfinite(fuv_minus_g) else None,
            "fuv_minus_nuv": round(fuv_minus_nuv, 3) if np.isfinite(fuv_minus_nuv) else None,
            "expected_ms_fuv_minus_g": round(expected_fuv_minus_g, 2) if np.isfinite(expected_fuv_minus_g) else None,
            "fuv_excess_mag": round(fuv_excess_mag, 3) if np.isfinite(fuv_excess_mag) else None,
            "a0_mas": round(a0_mas, 4) if np.isfinite(a0_mas) else None,
            "m1_est_msun": round(m1_est, 2),
            "amrf": round(amrf, 4) if np.isfinite(amrf) else None,
            "m2_dark_msun": round(m2_dark, 3) if np.isfinite(m2_dark) else None,
            "fm_sb1_msun": round(fm_sb1, 5) if np.isfinite(fm_sb1) else None,
            "is_cool_primary": is_cool_primary,
            "plx_ok": plx_ok,
            "is_fuv_excess_candidate": is_fuv_excess_cand,
        })

    all_df = pd.DataFrame(rows).sort_values("fuv_excess_mag", ascending=False, na_position="last").reset_index(drop=True)
    all_df.to_csv(OUT_DIR / "03_all_uvit_gaia_matches.csv", index=False)

    cand_df = all_df[all_df["is_fuv_excess_candidate"]].copy().reset_index(drop=True)
    cand_df.to_csv(OUT_DIR / "03_fuv_excess_candidates.csv", index=False)

    n_tight = int((all_df["sep_arcsec"] <= 1.5).sum())
    n_cand_tight = int((cand_df["sep_arcsec"] <= 1.5).sum())

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_matches_2arcsec": int(len(all_df)),
        "total_matches_1p5arcsec": n_tight,
        "fuv_excess_candidates_total": int(len(cand_df)),
        "fuv_excess_candidates_1p5arcsec": n_cand_tight,
        "median_sep_arcsec_all": round(float(all_df["sep_arcsec"].median()), 3),
        "median_fuv_excess_candidates_mag": round(float(cand_df["fuv_excess_mag"].median()), 2) if not cand_df.empty else None,
    }
    (OUT_DIR / "03_match_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Step 3 complete!")
    print(json.dumps(summary, indent=2))
    if not cand_df.empty:
        cols_show = ["source_id", "sep_arcsec", "bp_rp", "phot_g_mean_mag", "fuv_mag", "fuv_excess_mag", "period_d", "m2_dark_msun"]
        print("\nTop 10 FUV-Excess Binary Candidates (Pre-Falsification):")
        print(cand_df[cols_show].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
