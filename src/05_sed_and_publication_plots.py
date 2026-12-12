"""
Step 5: Pull 2MASS (J, H, Ks) and AllWISE (W1, W2) photometry via VizieR
for main candidates, secondary flagged candidates, and known WD binaries, fit a
dereddened 2-component blackbody Spectral Energy Distribution (cool primary + hot WD
companion) using Gaia DR4 G/BP/RP + AstroSat UVIT + GALEX + IR photometry, and
save summary and SED figures:
  - `outputs/plots/fig1_fuv_cmd_discovery.png`
  - `outputs/plots/fig2_amrf_mass_period.png`
  - `outputs/seds/sed_<source_id>.png`
  - `outputs/05_sed_fits.csv`
"""

import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from tap_utils import run_vizier_cone_tsv

OUT_DIR = Path("outputs")
PLOT_DIR = OUT_DIR / "plots"
SED_DIR = OUT_DIR / "seds"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
SED_DIR.mkdir(parents=True, exist_ok=True)

H_PLANCK = 6.62607015e-27
C_LIGHT = 2.99792458e10
K_BOLTZ = 1.380649e-16
RSUN_CM = 6.957e10
PC_CM = 3.085677581e18

BAND_PROPS = {
    "F148W": (1481.0, "AB"),
    "F154W": (1541.0, "AB"),
    "F169M": (1608.0, "AB"),
    "F172M": (1717.0, "AB"),
    "N219M": (2196.0, "AB"),
    "N242W": (2418.0, "AB"),
    "N245M": (2447.0, "AB"),
    "N263M": (2632.0, "AB"),
    "N279N": (2792.0, "AB"),
    "GALEX_FUV": (1538.6, "AB"),
    "GALEX_NUV": (2315.7, "AB"),
    "G": (6220.0, 2.50e-9),
    "BP": (5110.0, 4.08e-9),
    "RP": (7769.0, 1.27e-9),
    "J": (12350.0, 3.129e-10),
    "H": (16620.0, 1.133e-10),
    "K": (21590.0, 4.283e-11),
    "W1": (33526.0, 8.1787e-12),
    "W2": (46028.0, 2.4150e-12),
}

# Approximate Fitzpatrick (1999) / Wyder (2007) R_lambda = A_lambda / E(B-V)
EXT_R_BAND = {
    "F148W": 8.24,
    "F154W": 8.20,
    "F169M": 8.05,
    "F172M": 7.95,
    "N219M": 9.30,
    "N242W": 8.00,
    "N245M": 7.80,
    "N263M": 6.80,
    "N279N": 6.10,
    "GALEX_FUV": 8.24,
    "GALEX_NUV": 8.20,
    "BP": 3.30,
    "G": 2.60,
    "RP": 1.99,
    "J": 0.87,
    "H": 0.55,
    "K": 0.35,
    "W1": 0.18,
    "W2": 0.12,
}


def mag_to_flam(mag: float, band: str, ebv: float = 0.0, ag: float | None = None) -> float:
    """Convert AB or Vega magnitude (dereddened by E(B-V) / A_G) to f_lambda in erg/s/cm^2/A."""
    if band not in BAND_PROPS or not np.isfinite(mag):
        return np.nan
    lam_a, zp = BAND_PROPS[band]
    if band == "G" and ag is not None and np.isfinite(ag) and ag > 0:
        a_band = float(ag)
    else:
        a_band = EXT_R_BAND.get(band, 0.0) * max(0.0, float(ebv))
    mag_dered = float(mag) - a_band
    if zp == "AB":
        f_nu = 10.0 ** (-0.4 * (mag_dered + 48.60))
        return float(f_nu * (C_LIGHT * 1e8) / (lam_a ** 2))
    return float(zp * (10.0 ** (-0.4 * mag_dered)))


def planck_flam(lam_a: np.ndarray, temp_k: float, r_rsun: float, dist_pc: float) -> np.ndarray:
    """Blackbody f_lambda (erg/s/cm^2/A) received at distance dist_pc from star of radius r_rsun."""
    lam_cm = np.asarray(lam_a, dtype=float) * 1e-8
    x = np.clip((H_PLANCK * C_LIGHT) / (lam_cm * K_BOLTZ * max(temp_k, 1000.0)), 1e-6, 700.0)
    b_lam_cm = (2.0 * H_PLANCK * (C_LIGHT ** 2)) / ((lam_cm ** 5) * np.expm1(x))
    dil = ((r_rsun * RSUN_CM) / (dist_pc * PC_CM)) ** 2
    return np.pi * b_lam_cm * 1e-8 * dil


def query_2mass_wise(ra: float, dec: float) -> dict:
    out = {}
    for cat, cols, rad_arcsec in [
        ("II/246/out", "Jmag,Hmag,Kmag", 3.0),
        ("II/328/allwise", "W1mag,W2mag", 4.0),
    ]:
        try:
            df = run_vizier_cone_tsv(cat, ra, dec, radius_arcsec=rad_arcsec, cols=cols, max_rows=1, timeout=25)
            if not df.empty:
                r = df.iloc[0]
                for c in cols.split(","):
                    val = pd.to_numeric(r.get(c), errors="coerce")
                    if np.isfinite(val):
                        out[c.replace("mag", "")] = float(val)
        except Exception:
            continue
    return out


def nauenberg_wd_radius(m2_msun: float | None) -> float:
    """
    Zero-temperature Nauenberg (1972, ApJ, 175, 417) White Dwarf mass-radius relation
    (mu_e = 2, M_Ch = 1.454 Msun), defaulting to 0.013 Rsun for a canonical 0.6 Msun WD.
    """
    if m2_msun is None or not np.isfinite(m2_msun) or m2_msun <= 0.15:
        return 0.013
    m_ch = 1.454
    m = min(float(m2_msun), 1.38)
    ratio = m / m_ch
    term = max(1e-4, (ratio ** (-2.0 / 3.0)) - (ratio ** (2.0 / 3.0)))
    return float(max(0.004, 0.0112 * math.sqrt(term)))


def fit_two_component_sed(row: pd.Series, ir_mags: dict) -> dict:
    dist_pc = float(row["dist_pc"]) if pd.notna(row.get("dist_pc")) and float(row["dist_pc"]) > 1.0 else 500.0
    t1_init = float(row["teff_gspphot"]) if pd.notna(row.get("teff_gspphot")) else 5200.0
    t1_init = float(np.clip(t1_init, 3200.0, 6800.0))

    ag = float(row["ag_gspphot"]) if pd.notna(row.get("ag_gspphot")) else 0.0
    ebv = float(row["ebminv_gspphot"]) if pd.notna(row.get("ebminv_gspphot")) else (ag / 2.60 if ag > 0 else 0.0)

    pts = []
    fb = str(row.get("fuv_band", "F148W"))
    if fb not in BAND_PROPS:
        fb = "F148W"
    if pd.notna(row.get("fuv_mag")):
        pts.append((fb, BAND_PROPS[fb][0], mag_to_flam(float(row["fuv_mag"]), fb, ebv=ebv, ag=ag), "UVIT"))
    nb = str(row.get("nuv_band", "N242W"))
    if nb not in BAND_PROPS:
        nb = "N242W"
    if pd.notna(row.get("nuv_mag")):
        pts.append((nb, BAND_PROPS[nb][0], mag_to_flam(float(row["nuv_mag"]), nb, ebv=ebv, ag=ag), "UVIT"))
    if pd.notna(row.get("galex_fuv")):
        pts.append(("GALEX_FUV", BAND_PROPS["GALEX_FUV"][0], mag_to_flam(float(row["galex_fuv"]), "GALEX_FUV", ebv=ebv, ag=ag), "GALEX"))
    if pd.notna(row.get("galex_nuv")):
        pts.append(("GALEX_NUV", BAND_PROPS["GALEX_NUV"][0], mag_to_flam(float(row["galex_nuv"]), "GALEX_NUV", ebv=ebv, ag=ag), "GALEX"))

    # Use exact Gaia DR4 G, BP, RP magnitudes (dereddened)
    for b, col in [("G", "phot_g_mean_mag"), ("BP", "phot_bp_mean_mag"), ("RP", "phot_rp_mean_mag")]:
        if pd.notna(row.get(col)):
            pts.append((b, BAND_PROPS[b][0], mag_to_flam(float(row[col]), b, ebv=ebv, ag=ag), "Gaia"))

    for b in ("J", "H", "K", "W1", "W2"):
        if b in ir_mags and np.isfinite(ir_mags[b]):
            pts.append((b, BAND_PROPS[b][0], mag_to_flam(ir_mags[b], b, ebv=ebv, ag=ag), "IR"))

    opt_ir = [p for p in pts if p[1] >= 4500.0 and np.isfinite(p[2]) and p[2] > 0]
    uv_pts = [p for p in pts if p[1] < 3200.0 and np.isfinite(p[2]) and p[2] > 0]
    if len(opt_ir) < 2 or len(uv_pts) < 1:
        return {"t1_fit_k": None, "r1_fit_rsun": None, "t_wd_k": None, "r_wd_rsun": None, "r_wd_fixed": False, "n_uv_excess_bands": 0, "sed_pts": pts, "dist_pc": dist_pc}

    lam_opt = np.array([p[1] for p in opt_ir])
    logf_opt = np.log10(np.array([p[2] for p in opt_ir]))

    def model_primary(lam, t1, log_r1):
        return np.log10(np.maximum(planck_flam(lam, t1, 10.0 ** log_r1, dist_pc), 1e-30))

    try:
        popt1, _ = curve_fit(
            model_primary, lam_opt, logf_opt,
            p0=[t1_init, 0.0],
            bounds=([2800.0, -1.0], [7200.0, 1.8]),
            maxfev=3000,
        )
        t1_fit, r1_fit = float(popt1[0]), float(10.0 ** popt1[1])
    except Exception:
        t1_fit, r1_fit = t1_init, 1.0

    lam_uv = np.array([p[1] for p in uv_pts])
    f_uv_obs = np.array([p[2] for p in uv_pts])
    f_prim_uv = planck_flam(lam_uv, t1_fit, r1_fit, dist_pc)

    # Only retain UV bands with clear excess (> 1.5x primary photospheric blackbody flux)
    excess_mask = f_uv_obs > (1.5 * f_prim_uv)
    if not np.any(excess_mask):
        return {"t1_fit_k": round(t1_fit, 0), "r1_fit_rsun": round(r1_fit, 2), "t_wd_k": None, "r_wd_rsun": None, "r_wd_fixed": False, "n_uv_excess_bands": 0, "sed_pts": pts, "dist_pc": dist_pc}

    lam_ex = lam_uv[excess_mask]
    f_uv_res = f_uv_obs[excess_mask] - f_prim_uv[excess_mask]
    has_fuv_ex = bool(np.any(lam_ex < 1900.0))
    has_nuv_ex = bool(np.any((lam_ex >= 1900.0) & (lam_ex < 3200.0)))

    t_wd, r_wd = np.nan, np.nan
    r_wd_fixed = False
    try:
        if has_fuv_ex and has_nuv_ex:
            def model_wd(lam, t2, log_r2):
                return np.log10(np.maximum(planck_flam(lam, t2, 10.0 ** log_r2, dist_pc), 1e-30))

            popt2, _ = curve_fit(
                model_wd, lam_ex, np.log10(f_uv_res),
                p0=[22000.0, math.log10(0.013)],
                bounds=([8500.0, math.log10(0.006)], [120000.0, math.log10(0.15)]),
                maxfev=4000,
            )
            t_wd, r_wd = float(popt2[0]), float(10.0 ** popt2[1])
            r_wd_fixed = False
        else:
            m2_val = float(row["m2_dark_msun"]) if pd.notna(row.get("m2_dark_msun")) else None
            r_wd = nauenberg_wd_radius(m2_val)
            r_wd_fixed = True

            def model_wd_1d(lam, t2):
                return np.log10(np.maximum(planck_flam(lam, t2, r_wd, dist_pc), 1e-30))

            popt2, _ = curve_fit(
                model_wd_1d, lam_ex, np.log10(f_uv_res),
                p0=[18000.0],
                bounds=([8500.0], [120000.0]),
                maxfev=3000,
            )
            t_wd = float(popt2[0])
    except Exception:
        pass

    return {
        "t1_fit_k": round(t1_fit, 0),
        "r1_fit_rsun": round(r1_fit, 2),
        "t_wd_k": round(t_wd, 0) if np.isfinite(t_wd) else None,
        "r_wd_rsun": round(r_wd, 4) if np.isfinite(r_wd) else None,
        "r_wd_fixed": bool(r_wd_fixed),
        "n_uv_excess_bands": int(excess_mask.sum()),
        "sed_pts": pts,
        "dist_pc": dist_pc,
    }


TIER_DISPLAY = {
    "TIER_1_GOLD_CANDIDATE": "Main Candidate",
    "TIER_2_SILVER_CANDIDATE": "Secondary Candidate",
    "KNOWN_BENCHMARK_RECOVERY": "Known Benchmark",
}


def save_sed_plot(row: pd.Series, fit: dict, out_path: Path):
    if not fit.get("t1_fit_k") or not fit.get("t_wd_k"):
        return
    lam_grid = np.geomspace(1200.0, 55000.0, 400)
    d = fit["dist_pc"]
    f1 = planck_flam(lam_grid, fit["t1_fit_k"], fit["r1_fit_rsun"], d)
    f2 = planck_flam(lam_grid, fit["t_wd_k"], fit["r_wd_rsun"], d)
    ftot = f1 + f2

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    ax.loglog(lam_grid, f1, "--", color="#d97706", lw=1.4, label=f"Cool Primary (T={fit['t1_fit_k']:.0f} K, R={fit['r1_fit_rsun']:.2f} $R_\\odot$)")
    mr_tag = " fixed Nauenberg M-R" if fit.get("r_wd_fixed") else ""
    ax.loglog(lam_grid, f2, ":", color="#2563eb", lw=1.6, label=f"Hot Companion (T={fit['t_wd_k']:.0f} K, R={fit['r_wd_rsun']:.3f} $R_\\odot${mr_tag})")
    ax.loglog(lam_grid, ftot, "-", color="#0f172a", lw=1.8, alpha=0.85, label="Composite Model")

    styles = {
        "UVIT": ("*", "#dc2626", 120, "ISRO AstroSat UVIT"),
        "GALEX": ("D", "#7c3aed", 45, "NASA GALEX"),
        "Gaia": ("o", "#059669", 45, "ESA Gaia DR4"),
        "IR": ("s", "#475569", 40, "2MASS / AllWISE"),
    }
    seen = set()
    valid_fls = []
    for _, lam, fl, src in fit["sed_pts"]:
        if not (np.isfinite(fl) and fl > 0):
            continue
        valid_fls.append(fl)
        mk, col, sz, lbl = styles[src]
        ax.scatter([lam], [fl], marker=mk, color=col, s=sz, zorder=6, label=(lbl if src not in seen else None))
        seen.add(src)

    ax.set_xlabel("Wavelength ($\\AA$)")
    ax.set_ylabel("$f_\\lambda$ (erg s$^{-1}$ cm$^{-2}$ $\\AA^{-1}$)")
    m2_str = f" | $M_{{2,dark}}={row['m2_dark_msun']:.2f}\\,M_\\odot$" if pd.notna(row.get("m2_dark_msun")) else ""
    tier_lbl = TIER_DISPLAY.get(str(row.get("vetting_tier", "")), str(row.get("vetting_tier", "")))
    ax.set_title(f"Gaia DR4 {int(row['source_id'])} ({tier_lbl})\nP={row['period_d']} d{m2_str} | d={d:.0f} pc", fontsize=10, fontweight="bold")
    if valid_fls:
        ax.set_ylim(max(1e-19, min(valid_fls) * 0.1), max(valid_fls) * 5.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_summary_plots(all_df: pd.DataFrame, vet_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.6, 5.8), dpi=200)
    bg = all_df[all_df["bp_rp"].notna() & all_df["fuv_minus_g"].notna()]
    ax.scatter(bg["bp_rp"], bg["fuv_minus_g"], s=14, color="#94a3b8", alpha=0.45, label=f"All UVIT x Gaia DR4 NSS Matches (n={len(bg)})")

    grid_x = np.linspace(0.4, 3.2, 200)
    ms_x = np.array([0.40, 0.60, 0.70, 0.82, 1.05, 1.40, 1.80, 2.20, 3.00, 4.50])
    ms_y = np.array([4.0, 6.5, 8.0, 9.5, 11.8, 13.5, 14.2, 14.6, 15.0, 15.2])
    ax.plot(grid_x, np.interp(grid_x, ms_x, ms_y), "--", color="#111827", lw=1.6, label="Single Main-Sequence FUV Envelope")
    ax.plot(grid_x, np.interp(grid_x, ms_x, ms_y) - 3.0, ":", color="#dc2626", lw=1.4, label="3.0 mag FUV-Excess Threshold")

    bench = vet_df[vet_df["vetting_tier"] == "KNOWN_BENCHMARK_RECOVERY"]
    silver = vet_df[vet_df["vetting_tier"] == "TIER_2_SILVER_CANDIDATE"]
    gold = vet_df[vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE"]

    if not bench.empty:
        ax.scatter(bench["bp_rp"], bench["fuv_minus_g"], s=55, marker="s", color="#2563eb", edgecolor="black", lw=0.6, zorder=5, label=f"Known Benchmarks Recovered (n={len(bench)})")
    if not silver.empty:
        ax.scatter(silver["bp_rp"], silver["fuv_minus_g"], s=45, marker="^", color="#f59e0b", edgecolor="black", lw=0.5, zorder=6, label=f"Secondary Candidates (n={len(silver)})")
    if not gold.empty:
        ax.scatter(gold["bp_rp"], gold["fuv_minus_g"], s=115, marker="*", color="#dc2626", edgecolor="black", lw=0.7, zorder=7, label=f"Main Candidates (n={len(gold)})")

    ax.invert_yaxis()
    ax.set_xlim(0.2, 3.2)
    ax.set_xlabel("Gaia DR4 Color $BP - RP$ (mag)")
    ax.set_ylabel("ISRO AstroSat UVIT $FUV - G$ (mag, brighter UV upward)")
    ax.set_title("Direct ISRO AstroSat UVIT Far-UV Discovery of Hot Companions in Gaia DR4 Binary Orbits", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig1_fuv_cmd_discovery.png")
    plt.close(fig)

    m_df = vet_df[vet_df["period_d"].notna() & vet_df["m2_dark_msun"].notna()].copy()
    if not m_df.empty:
        fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=200)
        ax.axhspan(0.45, 1.38, color="#dbeafe", alpha=0.45, label="Canonical White Dwarf Mass Regime (0.45-1.38 $M_\\odot$)")
        for tier, col, mk, sz, lbl in [
            ("KNOWN_BENCHMARK_RECOVERY", "#2563eb", "s", 60, "Known Benchmarks"),
            ("TIER_2_SILVER_CANDIDATE", "#f59e0b", "^", 55, "Secondary Candidates"),
            ("TIER_1_GOLD_CANDIDATE", "#dc2626", "*", 135, "Main Candidates"),
        ]:
            sub = m_df[m_df["vetting_tier"] == tier]
            if not sub.empty:
                ax.scatter(sub["period_d"], sub["m2_dark_msun"], c=col, marker=mk, s=sz, edgecolor="black", lw=0.6, zorder=5, label=f"{lbl} (n={len(sub)})")
        ax.set_xscale("log")
        ax.set_xlabel("Gaia DR4 Orbital Period (days)")
        ax.set_ylabel("Astrometric Dark-Companion Mass $M_{2,\\mathrm{dark}}$ ($M_\\odot$)")
        ax.set_title("Gaia DR4 Orbital Period vs. AMRF Companion Mass for AstroSat UVIT FUV-Excess Systems", fontsize=10.5, fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / "fig2_amrf_mass_period.png")
        plt.close(fig)


def main():
    all_df = pd.read_csv(OUT_DIR / "03_all_uvit_gaia_matches.csv")
    vet_df = pd.read_csv(OUT_DIR / "04_vetted_candidates.csv")

    make_summary_plots(all_df, vet_df)
    print(f"[PLOTS] Saved summary figures to {PLOT_DIR}")

    gold_sub = vet_df[vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE"]
    silver_sub = vet_df[vet_df["vetting_tier"] == "TIER_2_SILVER_CANDIDATE"].head(10)
    bench_sub = vet_df[vet_df["vetting_tier"] == "KNOWN_BENCHMARK_RECOVERY"].head(6)
    target_df = pd.concat([gold_sub, silver_sub, bench_sub], ignore_index=True).drop_duplicates(subset=["source_id"])

    print(f"[STEP 5] Fitting 2-component SEDs for {len(target_df)} priority systems...")
    q_cols = ["source_id", "vetting_tier", "solution_type", "significance", "gof", "parallax_snr", "ruwe"]
    print("\nGaia DR4 Astrometric/Orbital Quality for Priority Systems:")
    print(target_df[[c for c in q_cols if c in target_df.columns]].to_string(index=False))
    print()

    fit_rows = []
    for i, row in target_df.iterrows():
        sid = int(row["source_id"])
        ir = query_2mass_wise(float(row["ra_gaia"]), float(row["dec_gaia"]))
        fit = fit_two_component_sed(row, ir)
        save_sed_plot(row, fit, SED_DIR / f"sed_{sid}.png")

        rec = row.to_dict()
        rec["t1_fit_k"] = fit.get("t1_fit_k")
        rec["r1_fit_rsun"] = fit.get("r1_fit_rsun")
        rec["t_wd_k"] = fit.get("t_wd_k")
        rec["r_wd_rsun"] = fit.get("r_wd_rsun")
        rec["r_wd_fixed"] = fit.get("r_wd_fixed", False)
        rec["n_uv_excess_bands"] = fit.get("n_uv_excess_bands", 0)
        rec["n_sed_bands"] = len(fit.get("sed_pts", []))
        fit_rows.append(rec)
        fix_str = " (fixed Nauenberg M-R)" if fit.get("r_wd_fixed") else ""
        print(f"  [{i+1:02d}/{len(target_df)}] {sid} ({row['vetting_tier']}) -> T1={fit.get('t1_fit_k')} K | T_WD={fit.get('t_wd_k')} K, R_WD={fit.get('r_wd_rsun')} Rsun{fix_str}")
        time.sleep(0.15)

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(OUT_DIR / "05_sed_fits.csv", index=False)
    print(f"[DONE] Step 5 complete: saved {len(fit_df)} SED fits -> outputs/05_sed_fits.csv and {SED_DIR}")


if __name__ == "__main__":
    main()
