"""
Step 4: Candidate selection and contamination checks.
First checks SIMBAD TAP on Sirius (via CfA/IDIA/CDS mirrors) and inspects the
live `gaiadr4.ap_xp` schema, then runs six checks:
  1. Gaia DR4 10" neighbor crowding check (reject blends <= 3.5" or blue star <= 8")
  2. SIMBAD literature check (`basic` + `otypes` tables)
  3. GALEX AIS FUV confirmation (`II/335/galex_ais` via CfA VizieR) + variability check
  4. X-ray check (2SXPS / eRASS1 / 2RXS via CfA VizieR) & M-dwarf flare check
  5. Evidence classification (`TIER_1_GOLD_CANDIDATE`, `TIER_2_SILVER_CANDIDATE`, `KNOWN_BENCHMARK_RECOVERY`, `REJECTED_*`)
  6. Dust-reddened hot-star check (`gaiadr4.ap_xp` / DR3 fallback, Galactic latitude `|b|`, `(BP-RP)_0`, and `fuv_excess_dered`)

Saves `outputs/04_vetted_candidates.csv` and `outputs/04_vetting_summary.json`.
"""

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tap_utils import (
    GAIA_TAP_ENDPOINTS,
    SIMBAD_TAP_ENDPOINTS,
    inspect_table_columns,
    run_tap_csv,
    run_vizier_cone_tsv,
)

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_VET = 120

# Same conservative single main-sequence FUV-G floor as Step 3
MS_BPRP_GRID = np.array([0.40, 0.60, 0.70, 0.82, 1.05, 1.40, 1.80, 2.20, 3.00, 4.50])
MS_FUV_MINUS_G_FLOOR = np.array([4.0, 6.5, 8.0, 9.5, 11.8, 13.5, 14.2, 14.6, 15.0, 15.2])

KNOWN_COMPACT_OTYPES = {
    "WD*", "WD?", "CV*", "No*", "DN*", "NL*", "AM*", "DQ*", "Sy*", "Sy?",
    "sdB", "sdO", "HotSubdwarf", "HS*", "HS?", "XB*", "LMX", "HMX", "Pulsar", "Psr", "NS*",
    "WhiteDwarf", "CataclysmicV*", "Symbiotic*", "Nova", "DwarfNova",
}
PN_OTYPES = {"PN", "PN?", "PlanetaryNeb"}
CONTAMINANT_OTYPES = {
    "QSO", "AGN", "Seyfert", "Sy1", "Sy2", "BLL", "Blazar", "Galaxy", "G", "GiG", "BiC",
    "Y*O", "YSO", "TT*", "Or*", "Ae*", "HII",
}
ACTIVE_STAR_OTYPES = {
    "BY*", "RS*", "Fl*", "Er*", "UV*", "RotV*", "V*?", "BYDra", "RSCVn", "Eruptive*",
}


def icrs_to_galactic(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    """Convert ICRS (RA, Dec) in degrees to Galactic (l_deg, b_deg)."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    ra_ngp = math.radians(192.85948)
    dec_ngp = math.radians(27.12825)
    l_ncp = 122.93192
    sin_b = math.sin(dec) * math.sin(dec_ngp) + math.cos(dec) * math.cos(dec_ngp) * math.cos(ra - ra_ngp)
    b_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_b))))
    y = math.cos(dec) * math.sin(ra - ra_ngp)
    x = math.sin(dec) * math.cos(dec_ngp) - math.cos(dec) * math.sin(dec_ngp) * math.cos(ra - ra_ngp)
    l_deg = (l_ncp - math.degrees(math.atan2(y, x))) % 360.0
    return round(l_deg, 4), round(b_deg, 4)


def fetch_ap_xp_params(source_ids: list[int], endpoints: list[str]) -> dict[int, dict]:
    """Inspect live gaiadr4.ap_xp schema and fetch Teff/extinction for all candidates (+ DR3 fallback)."""
    ap_schema, ap_url = inspect_table_columns("gaiadr4.ap_xp", endpoints)
    avail = set(ap_schema["column_name"].astype(str).str.lower()) if not ap_schema.empty else set()
    wanted = ["teff_gspphot", "ag_gspphot", "ebpminrp_gspphot", "ebminv_gspphot", "logg_gspphot", "mh_gspphot", "spectraltype_espels"]
    use_cols = [c for c in wanted if c in avail]
    (OUT_DIR / "04_ap_xp_schema.json").write_text(
        json.dumps({"endpoint": ap_url, "table": "gaiadr4.ap_xp", "selected_cols": use_cols}, indent=2),
        encoding="utf-8",
    )

    out: dict[int, dict] = {}
    if use_cols and source_ids:
        sel = ", ".join(["source_id"] + use_cols)
        for i in range(0, len(source_ids), 100):
            chunk_ids = ",".join(str(x) for x in source_ids[i : i + 100])
            adql = f"SELECT {sel} FROM gaiadr4.ap_xp WHERE source_id IN ({chunk_ids})"
            df_ap, _ = run_tap_csv(adql, endpoints, timeout=60, max_retries_per_endpoint=2, maxrec=500)
            for _, r in df_ap.iterrows():
                sid = int(r["source_id"])
                out[sid] = {c: (None if pd.isna(r.get(c)) else r.get(c)) for c in use_cols}

    # Fall back to gaiadr3.gaia_source for any candidate missing teff_gspphot or ebpminrp_gspphot
    missing = [
        sid for sid in source_ids
        if sid not in out or out[sid].get("teff_gspphot") is None or out[sid].get("ebpminrp_gspphot") is None
    ]
    if missing:
        for i in range(0, len(missing), 100):
            chunk_ids = ",".join(str(x) for x in missing[i : i + 100])
            adql_dr3 = f"""
            SELECT source_id, teff_gspphot, ag_gspphot, ebpminrp_gspphot, logg_gspphot, mh_gspphot
            FROM gaiadr3.gaia_source
            WHERE source_id IN ({chunk_ids})
            """
            try:
                df_dr3, _ = run_tap_csv(adql_dr3, endpoints, timeout=60, max_retries_per_endpoint=2, maxrec=500)
                for _, r in df_dr3.iterrows():
                    sid = int(r["source_id"])
                    cur = out.setdefault(sid, {})
                    for c in ("teff_gspphot", "ag_gspphot", "ebpminrp_gspphot", "logg_gspphot", "mh_gspphot"):
                        if cur.get(c) is None and pd.notna(r.get(c)):
                            cur[c] = float(r[c])
            except Exception as exc:
                print(f"    [WARN] gaiadr3.gaia_source fallback failed: {exc}")
    return out


def verify_simbad_health():
    """Verify SIMBAD TAP is live and returning valid rows on Sirius before vetting."""
    adql = """
    SELECT TOP 1 main_id, otype, otype_txt, sp_type
    FROM basic
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 101.287155, -16.716116, 0.01)) = 1
    """
    df, url = run_tap_csv(adql, SIMBAD_TAP_ENDPOINTS, timeout=30, max_retries_per_endpoint=2, maxrec=5)
    if df.empty:
        raise RuntimeError(f"SIMBAD TAP health check returned 0 rows for Sirius on {url}!")
    print(f"[HEALTH] SIMBAD TAP verified OK ({url}): {df.iloc[0]['main_id']} ({df.iloc[0]['otype']})")


def query_gaia_neighbors(ra: float, dec: float, target_id: int, endpoints: list[str]) -> dict:
    adql = f"""
    SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp,
           DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) * 3600.0 AS sep_arcsec
    FROM gaiadr4.gaia_source
    WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.0028))
    """
    try:
        df, _ = run_tap_csv(adql, endpoints, timeout=45, max_retries_per_endpoint=2, maxrec=100)
    except Exception as exc:
        print(f"    [WARN] Gaia neighbor check failed for {target_id}: {exc}")
        return {"nbr_checked": False, "nbr_error": str(exc)[:120], "n_nbr_3p5": None, "min_nbr_sep_arcsec": None, "has_blue_nbr_8arcsec": None}

    if df.empty:
        return {"nbr_checked": True, "nbr_error": "", "n_nbr_3p5": 0, "min_nbr_sep_arcsec": 99.0, "has_blue_nbr_8arcsec": False}

    others = df[df["source_id"].astype(str) != str(target_id)].copy()
    if others.empty:
        return {"nbr_checked": True, "nbr_error": "", "n_nbr_3p5": 0, "min_nbr_sep_arcsec": 99.0, "has_blue_nbr_8arcsec": False}

    others["sep_arcsec"] = pd.to_numeric(others["sep_arcsec"], errors="coerce")
    others["bp_rp"] = pd.to_numeric(others["bp_rp"], errors="coerce")
    n_3p5 = int((others["sep_arcsec"] <= 3.5).sum())
    min_sep = float(others["sep_arcsec"].min())
    blue_8 = bool(((others["sep_arcsec"] <= 8.0) & (others["bp_rp"] < 0.65)).any())
    return {
        "nbr_checked": True,
        "nbr_error": "",
        "n_nbr_3p5": n_3p5,
        "min_nbr_sep_arcsec": round(min_sep, 2),
        "has_blue_nbr_8arcsec": blue_8,
    }


def query_simbad(ra: float, dec: float) -> dict:
    # Query `basic` first without JOIN/ORDER BY (avoids SIMBAD spatial-join timeouts), then fetch `otypes` by oidref
    adql_basic = f"""
    SELECT TOP 10 oid, main_id, otype, otype_txt, sp_type,
           DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) * 3600.0 AS sep_arcsec
    FROM basic
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.00167)) = 1
    """
    try:
        df, used_url = run_tap_csv(adql_basic, SIMBAD_TAP_ENDPOINTS, timeout=25, max_retries_per_endpoint=2, maxrec=20)
    except Exception as exc:
        print(f"    [WARN] SIMBAD query failed at ({ra:.4f}, {dec:.4f}): {exc}")
        return {"simbad_checked": False, "simbad_id": "", "simbad_otype": "", "simbad_all_otypes": "", "simbad_sptype": "", "simbad_sep": None}

    if df.empty:
        return {"simbad_checked": True, "simbad_id": "", "simbad_otype": "", "simbad_all_otypes": "", "simbad_sptype": "", "simbad_sep": None}

    df["sep_arcsec"] = pd.to_numeric(df["sep_arcsec"], errors="coerce")
    df = df.sort_values("sep_arcsec", ascending=True, na_position="last").reset_index(drop=True)
    r = df.iloc[0]
    first_id = str(r["main_id"])
    oid = r.get("oid")

    extra_otypes = []
    if pd.notna(oid):
        try:
            df_ot, _ = run_tap_csv(
                f"SELECT otype FROM otypes WHERE oidref = {int(oid)}",
                [used_url] + [u for u in SIMBAD_TAP_ENDPOINTS if u != used_url],
                timeout=15,
                max_retries_per_endpoint=1,
                maxrec=50,
            )
            if not df_ot.empty and "otype" in df_ot.columns:
                extra_otypes = df_ot["otype"].dropna().tolist()
        except Exception:
            pass

    all_ots = sorted({
        str(x).strip()
        for x in [r.get("otype"), r.get("otype_txt")] + extra_otypes
        if x is not None and pd.notna(x) and str(x).strip()
    })
    return {
        "simbad_checked": True,
        "simbad_id": first_id,
        "simbad_otype": str(r.get("otype", "")),
        "simbad_all_otypes": "|".join(all_ots),
        "simbad_sptype": str(r.get("sp_type", "")) if pd.notna(r.get("sp_type")) else "",
        "simbad_sep": round(float(r["sep_arcsec"]), 2) if pd.notna(r.get("sep_arcsec")) else None,
    }


def query_galex(ra: float, dec: float) -> dict:
    try:
        df = run_vizier_cone_tsv(
            "II/335/galex_ais",
            ra,
            dec,
            radius_arcsec=4.0,
            cols="RAJ2000,DEJ2000,FUVmag,e_FUVmag,NUVmag,e_NUVmag",
            max_rows=3,
            timeout=25,
        )
    except Exception:
        return {"galex_fuv": None, "galex_nuv": None, "galex_sep": None}

    if df.empty:
        return {"galex_fuv": None, "galex_nuv": None, "galex_sep": None}
    r = df.iloc[0]
    fuv = pd.to_numeric(r.get("FUVmag"), errors="coerce")
    nuv = pd.to_numeric(r.get("NUVmag"), errors="coerce")
    sep = pd.to_numeric(r.get("_r"), errors="coerce")
    return {
        "galex_fuv": round(float(fuv), 3) if np.isfinite(fuv) else None,
        "galex_nuv": round(float(nuv), 3) if np.isfinite(nuv) else None,
        "galex_sep": round(float(sep), 2) if np.isfinite(sep) else None,
    }


def query_xray(ra: float, dec: float) -> dict:
    """Check Swift 2SXPS (IX/58/2sxps), eROSITA eRASS1 (J/A+A/682/A34/erass1-m), and ROSAT 2RXS via CfA VizieR."""
    for cat, cols, rad_arcsec, label in [
        ("IX/58/2sxps", "RAJ2000,DEJ2000", 7.0, "2SXPS"),
        ("J/A+A/682/A34/erass1-m", "RA_ICRS,DE_ICRS", 8.0, "eRASS1"),
        ("J/A+A/588/A103/cat2rxs", "RAJ2000,DEJ2000", 20.0, "2RXS"),
    ]:
        try:
            df = run_vizier_cone_tsv(cat, ra, dec, radius_arcsec=rad_arcsec, cols=cols, max_rows=1, timeout=20)
            if not df.empty:
                return {"xray_match": True, "xray_catalog": label}
        except Exception:
            continue
    return {"xray_match": False, "xray_catalog": ""}


def has_compact_or_ba_sptype(sp_type: str) -> bool:
    if not sp_type:
        return False
    return bool(re.search(r"(\bWD\b|DA\d|DB\d|DO\d|DZ\d|\bsdB|\bsdO|\+WD|\+sd|\bBa\b|Barium)", sp_type, re.IGNORECASE))


def is_oba_sptype(sp_type: str) -> bool:
    if not sp_type:
        return False
    s = sp_type.strip()
    if has_compact_or_ba_sptype(s):
        return False
    return bool(re.match(r"^(O|B|A)[0-9]", s, re.IGNORECASE))


def classify_candidate(row: pd.Series, nbr: dict, sim: dict, gal: dict, xray: dict, ap: dict) -> tuple[str, str]:
    otype_tokens = set()
    for s in (sim["simbad_otype"], sim["simbad_all_otypes"]):
        for tok in str(s).replace("|", ",").split(","):
            t = tok.strip()
            if t:
                otype_tokens.add(t)

    sp_type = sim.get("simbad_sptype", "") or ""
    sim_id = sim.get("simbad_id", "") or ""

    if otype_tokens & CONTAMINANT_OTYPES:
        return "REJECTED_NON_WD_CONTAMINANT", f"SIMBAD contaminant type: {sim['simbad_all_otypes']}"

    # Known compact binary, WD/sdB/sdO/Ba spectral type, or binary central star of a PN (e.g. LoTr 5 / HD 112313)
    if (otype_tokens & KNOWN_COMPACT_OTYPES) or has_compact_or_ba_sptype(sp_type):
        return "KNOWN_BENCHMARK_RECOVERY", f"Known compact/hot/Ba binary in SIMBAD ({sim_id} | {sim['simbad_all_otypes']} | Sp={sp_type})"
    if otype_tokens & PN_OTYPES:
        # In this sample every object already has a Gaia DR4 two-body binary orbit; a PN with a cool/composite binary central star is a classic WD/sdO+cool-giant benchmark
        return "KNOWN_BENCHMARK_RECOVERY", f"Known binary PN central star in SIMBAD ({sim_id} | {sim['simbad_all_otypes']} | Sp={sp_type})"

    # Gate 6: Dust-reddened hot-star rejection
    teff = ap.get("teff_gspphot")
    ebpminrp = ap.get("ebpminrp_gspphot")
    b_deg = float(ap.get("b_deg", 90.0))
    bp_rp_0 = ap.get("bp_rp_0")
    fuv_excess_dered = ap.get("fuv_excess_dered")

    red_reasons = []
    if teff is not None and np.isfinite(teff) and float(teff) > 6500.0:
        red_reasons.append(f"Teff={float(teff):.0f} K > 6500 K")
    if bp_rp_0 is not None and np.isfinite(bp_rp_0) and float(bp_rp_0) < 0.65:
        red_reasons.append(f"(BP-RP)_0={float(bp_rp_0):.2f} < 0.65")
    if abs(b_deg) < 10.0 and ((ebpminrp is not None and np.isfinite(ebpminrp) and float(ebpminrp) > 0.45) or is_oba_sptype(sp_type)):
        red_reasons.append(f"Galactic plane |b|={abs(b_deg):.2f} deg < 10 with E(BP-RP)={ebpminrp} / Sp={sp_type}")
    if fuv_excess_dered is not None and np.isfinite(fuv_excess_dered) and float(fuv_excess_dered) < 2.5:
        red_reasons.append(f"Dereddened FUV excess={float(fuv_excess_dered):.2f} < 2.5 mag")
    if red_reasons:
        return "REJECTED_REDDENED_HOT_PRIMARY", "Gate 6 dust/hot-primary rejection: " + "; ".join(red_reasons)

    # Gate 1: Crowding / neighbor blend
    if nbr["nbr_checked"] and ((nbr["n_nbr_3p5"] or 0) > 0 or nbr["has_blue_nbr_8arcsec"]):
        return "REJECTED_CROWDING_BLEND", f"Gaia DR4 neighbor blend (n<=3.5\"={nbr['n_nbr_3p5']}, min_sep={nbr['min_nbr_sep_arcsec']}\", blue8={nbr['has_blue_nbr_8arcsec']})"

    is_simbad_active = bool(otype_tokens & ACTIVE_STAR_OTYPES)
    bp_rp_chk = float(bp_rp_0) if (bp_rp_0 is not None and np.isfinite(bp_rp_0)) else (float(row["bp_rp"]) if pd.notna(row.get("bp_rp")) else 1.0)
    fuv_mag = float(row["fuv_mag"])
    fuv_nuv = float(row["fuv_minus_nuv"]) if pd.notna(row.get("fuv_minus_nuv")) else None
    gal_fuv = gal["galex_fuv"]
    uv_delta = abs(fuv_mag - gal_fuv) if (gal_fuv is not None and np.isfinite(gal_fuv)) else None

    notes = []
    if not sim["simbad_checked"]:
        notes.append("SIMBAD check failed (manual verification required)")
    if is_simbad_active:
        notes.append(f"SIMBAD active/variable ({sim['simbad_otype']})")
    if xray["xray_match"]:
        notes.append(f"X-ray counterpart ({xray['xray_catalog']})")
    if bp_rp_chk > 2.0:
        notes.append("M-dwarf primary (check chromospheric flare)")
    if uv_delta is not None and uv_delta > 1.2:
        notes.append(f"UVIT-vs-GALEX FUV shift={uv_delta:.2f} mag (possible flare/variability)")

    sep_ok = float(row["sep_arcsec"]) <= 1.5
    excess_val = float(fuv_excess_dered) if (fuv_excess_dered is not None and np.isfinite(fuv_excess_dered)) else float(row["fuv_excess_mag"])
    excess_gold = float(row["fuv_excess_mag"]) >= 4.0 and excess_val >= 3.0
    plx_ok = bool(row.get("plx_ok", True))
    flare_clean = (not is_simbad_active) and (not xray["xray_match"]) and (bp_rp_chk <= 2.0) and (uv_delta is None or uv_delta <= 1.2)
    wd_blue_override = (fuv_nuv is not None and fuv_nuv < 0.8 and uv_delta is not None and uv_delta <= 0.8)

    if sep_ok and excess_gold and plx_ok and nbr["nbr_checked"] and sim["simbad_checked"] and (flare_clean or wd_blue_override):
        confirm_note = f"Independent GALEX FUV={gal_fuv:.2f} (delta={uv_delta:.2f} mag)" if gal_fuv is not None else "UVIT-only FUV discovery (not in GALEX AIS)"
        return "TIER_1_GOLD_CANDIDATE", f"Clean isolated Gaia DR4 orbit + strong AstroSat FUV excess ({row['fuv_excess_mag']:.2f} mag, dered={excess_val:.2f}); {confirm_note}"

    reason = "; ".join(notes) if notes else "Moderate FUV excess (3-4 mag), wider sep (1.5-2.0\"), or parallax caveat"
    return "TIER_2_SILVER_CANDIDATE", reason


def main():
    cand_path = OUT_DIR / "03_fuv_excess_candidates.csv"
    if not cand_path.exists():
        raise FileNotFoundError("Run Step 3 first.")
    cand_df = pd.read_csv(cand_path)
    if cand_df.empty:
        raise RuntimeError("03_fuv_excess_candidates.csv is empty; inspect Step 3 cuts.")

    verify_simbad_health()

    cand_df = cand_df.sort_values(["fuv_excess_mag", "sep_arcsec"], ascending=[False, True]).head(MAX_VET).reset_index(drop=True)
    print(f"[STEP 4] Inspecting gaiadr4.ap_xp & running 6-gate falsification audit on {len(cand_df)} candidates...")

    endpoints = list(GAIA_TAP_ENDPOINTS)
    s2_schema = OUT_DIR / "02_gaia_dr4_schema.json"
    if s2_schema.exists():
        pref = json.loads(s2_schema.read_text(encoding="utf-8")).get("nss_endpoint")
        if pref in endpoints:
            endpoints = [pref] + [u for u in endpoints if u != pref]

    ap_map = fetch_ap_xp_params([int(x) for x in cand_df["source_id"].tolist()], endpoints)

    vet_rows = []
    for i, row in cand_df.iterrows():
        ra = float(row["ra_gaia"])
        dec = float(row["dec_gaia"])
        sid = int(row["source_id"])

        l_deg, b_deg = icrs_to_galactic(ra, dec)
        ap_raw = ap_map.get(sid, {})
        teff = float(ap_raw["teff_gspphot"]) if ap_raw.get("teff_gspphot") is not None else None
        ag = float(ap_raw["ag_gspphot"]) if ap_raw.get("ag_gspphot") is not None else 0.0
        ebpminrp = float(ap_raw["ebpminrp_gspphot"]) if ap_raw.get("ebpminrp_gspphot") is not None else 0.0
        ebminv = float(ap_raw["ebminv_gspphot"]) if ap_raw.get("ebminv_gspphot") is not None else (ebpminrp / 1.31)
        bp_rp = float(row["bp_rp"]) if pd.notna(row.get("bp_rp")) else np.nan
        bp_rp_0 = round(bp_rp - ebpminrp, 3) if np.isfinite(bp_rp) else None

        fuv_minus_g_obs = float(row["fuv_minus_g"]) if pd.notna(row.get("fuv_minus_g")) else np.nan
        a_fuv = 8.24 * ebminv
        fuv_excess_dered = None
        if np.isfinite(fuv_minus_g_obs) and bp_rp_0 is not None and np.isfinite(bp_rp_0):
            fuv_minus_g_0 = fuv_minus_g_obs - (a_fuv - ag)
            expected_0 = float(np.interp(bp_rp_0, MS_BPRP_GRID, MS_FUV_MINUS_G_FLOOR))
            fuv_excess_dered = round(expected_0 - fuv_minus_g_0, 3)

        ap_info = {
            "l_deg": l_deg,
            "b_deg": b_deg,
            "teff_gspphot": round(teff, 0) if teff is not None else None,
            "ag_gspphot": round(ag, 3),
            "ebpminrp_gspphot": round(ebpminrp, 3),
            "ebminv_gspphot": round(ebminv, 3),
            "spectraltype_espels": str(ap_raw.get("spectraltype_espels") or ""),
            "bp_rp_0": bp_rp_0,
            "fuv_excess_dered": fuv_excess_dered,
        }

        nbr = query_gaia_neighbors(ra, dec, sid, endpoints)
        sim = query_simbad(ra, dec)
        gal = query_galex(ra, dec)
        xray = query_xray(ra, dec)

        tier, verdict_note = classify_candidate(row, nbr, sim, gal, xray, ap_info)

        rec = row.to_dict()
        rec.update(ap_info)
        rec.update(nbr)
        rec.update(sim)
        rec.update(gal)
        rec.update(xray)
        rec["galex_confirmed"] = gal["galex_fuv"] is not None
        rec["vetting_tier"] = tier
        rec["vetting_notes"] = verdict_note
        vet_rows.append(rec)

        print(f"  [{i+1:03d}/{len(cand_df)}] Gaia DR4 {sid} | b={b_deg:+.1f} | Teff={ap_info['teff_gspphot']} | (BP-RP)0={bp_rp_0} | {tier}")
        time.sleep(0.12)

    vet_df = pd.DataFrame(vet_rows)
    tier_order = {
        "TIER_1_GOLD_CANDIDATE": 0,
        "TIER_2_SILVER_CANDIDATE": 1,
        "KNOWN_BENCHMARK_RECOVERY": 2,
        "REJECTED_CROWDING_BLEND": 3,
        "REJECTED_REDDENED_HOT_PRIMARY": 4,
        "REJECTED_NON_WD_CONTAMINANT": 5,
    }
    vet_df["_ord"] = vet_df["vetting_tier"].map(tier_order).fillna(9)
    vet_df = vet_df.sort_values(["_ord", "fuv_excess_mag"], ascending=[True, False]).drop(columns=["_ord"]).reset_index(drop=True)

    out_csv = OUT_DIR / "04_vetted_candidates.csv"
    vet_df.to_csv(out_csv, index=False)

    counts = vet_df["vetting_tier"].value_counts(dropna=False).to_dict()
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidates_vetted": int(len(vet_df)),
        "tier_counts": {str(k): int(v) for k, v in counts.items()},
        "gold_galex_confirmed": int(((vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE") & vet_df["galex_confirmed"]).sum()),
        "gold_uvit_unique": int(((vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE") & (~vet_df["galex_confirmed"])).sum()),
    }
    (OUT_DIR / "04_vetting_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Step 4 complete -> {out_csv}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
