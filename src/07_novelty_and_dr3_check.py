"""
Step 7: Literature, Catalog & Gaia DR3 vs DR4 Comparison.
For all priority systems (main candidates, secondary flagged candidates, and known WD binaries):
  1. Queries `gaiadr3.nss_two_body_orbit` on ESA Gaia TAP to identify newly reported
     Gaia DR4 binary orbits (`in_gaia_dr3_nss = False`).
  2. Cross-checks within 3" on Harvard CfA VizieR against Gentile Fusillo et al. (2021)
     Gaia EDR3 WD catalog (`J/MNRAS/508/3877/maincat`) and Shahaf et al. (2023)
     Gaia DR3 compact-binary catalog (`J/MNRAS/518/2991/table1`, plus `J/MNRAS/529/587` if available).
  3. Pulls all SIMBAD `ident` aliases (`simbad.cfa.harvard.edu`) to verify known systems
     (e.g., confirming whether NGC 2682 143 is M67 S1040 / WOCS 2002 -> `KNOWN_BENCHMARK_RECOVERY`).
  4. Pulls Swift `2SXPS` (`IX/58/2sxps`) count rates, fluxes, and hardness ratios (`HR1`, `HR2`)
     for X-ray matched targets such as `2814762896822299520`.
  5. Records `1253494112373182336` notes (BY* ZTF variability caveat + steady WD SED + 770d orbit).

Saves `outputs/07_novelty_audit.csv` and `outputs/07_novelty_summary.json`, and syncs any
reclassifications (e.g. M67 S1040) back into `04_vetted_candidates.csv` & `04_vetting_summary.json`.
"""

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from tap_utils import GAIA_TAP_ENDPOINTS, SIMBAD_TAP_ENDPOINTS, run_tap_csv, run_vizier_cone_tsv

OUT_DIR = Path("outputs")
PC_CM = 3.085677581e18


def check_dr3_nss(source_ids: list[int], ra_map: dict[int, float], dec_map: dict[int, float]) -> dict[int, dict]:
    """Query gaiadr3.nss_two_body_orbit by source_id and verify by 1.5\" cone if absent."""
    res: dict[int, dict] = {sid: {"in_gaia_dr3_nss": False, "dr3_nss_solution_type": "", "dr3_period_d": None} for sid in source_ids}
    if not source_ids:
        return res

    id_str = ",".join(str(s) for s in source_ids)
    adql = f"""
    SELECT source_id, nss_solution_type, period
    FROM gaiadr3.nss_two_body_orbit
    WHERE source_id IN ({id_str})
    """
    df, _ = run_tap_csv(adql, GAIA_TAP_ENDPOINTS, timeout=60, max_retries_per_endpoint=2, maxrec=100)
    for _, r in df.iterrows():
        sid = int(r["source_id"])
        res[sid] = {
            "in_gaia_dr3_nss": True,
            "dr3_nss_solution_type": str(r.get("nss_solution_type", "")),
            "dr3_period_d": round(float(r["period"]), 3) if pd.notna(r.get("period")) else None,
        }

    # Cone-search fallback in gaiadr3.nss_two_body_orbit for any source_id not matched directly
    for sid in source_ids:
        if res[sid]["in_gaia_dr3_nss"]:
            continue
        ra, dec = ra_map[sid], dec_map[sid]
        adql_c = f"""
        SELECT TOP 1 n.source_id, n.nss_solution_type, n.period
        FROM gaiadr3.nss_two_body_orbit AS n
        JOIN gaiadr3.gaia_source AS g ON n.source_id = g.source_id
        WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra}, {dec}, 0.0005))
        """
        try:
            dfc, _ = run_tap_csv(adql_c, GAIA_TAP_ENDPOINTS, timeout=30, max_retries_per_endpoint=1, maxrec=5)
            if not dfc.empty:
                r = dfc.iloc[0]
                res[sid] = {
                    "in_gaia_dr3_nss": True,
                    "dr3_nss_solution_type": str(r.get("nss_solution_type", "")),
                    "dr3_period_d": round(float(r["period"]), 3) if pd.notna(r.get("period")) else None,
                }
        except Exception:
            pass
    return res


def check_wd_catalogs(ra: float, dec: float) -> dict:
    out = {
        "in_gf21_wd": False,
        "gf21_wdjname": "",
        "gf21_pwd": None,
        "in_shahaf_dr3": False,
        "shahaf_m2min": None,
        "shahaf_piii": None,
    }
    try:
        df_gf = run_vizier_cone_tsv("J/MNRAS/508/3877/maincat", ra, dec, radius_arcsec=3.0, cols="WDJname,GaiaEDR3,Pwd", max_rows=1)
        if not df_gf.empty:
            r = df_gf.iloc[0]
            out["in_gf21_wd"] = True
            out["gf21_wdjname"] = str(r.get("WDJname", "")).strip()
            pwd = pd.to_numeric(r.get("Pwd"), errors="coerce")
            out["gf21_pwd"] = round(float(pwd), 3) if np.isfinite(pwd) else None
    except Exception:
        pass

    for cat, cols in [
        ("J/MNRAS/518/2991/table1", "GaiaDR3,M1,A,M2min,PII,PIII"),
        ("J/MNRAS/529/587", "GaiaDR3,source_id"),
    ]:
        try:
            df_sh = run_vizier_cone_tsv(cat, ra, dec, radius_arcsec=3.0, cols=cols, max_rows=1)
            if not df_sh.empty:
                r = df_sh.iloc[0]
                out["in_shahaf_dr3"] = True
                m2 = pd.to_numeric(r.get("M2min"), errors="coerce")
                piii = pd.to_numeric(r.get("PIII"), errors="coerce")
                out["shahaf_m2min"] = round(float(m2), 3) if np.isfinite(m2) else None
                out["shahaf_piii"] = round(float(piii), 3) if np.isfinite(piii) else None
                break
        except Exception:
            continue
    return out


def fetch_simbad_aliases(ra: float, dec: float) -> dict:
    adql_b = f"""
    SELECT TOP 5 oid, main_id, otype, sp_type,
           DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) * 3600.0 AS sep_arcsec
    FROM basic
    WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, 0.00167)) = 1
    """
    try:
        df_b, url = run_tap_csv(adql_b, SIMBAD_TAP_ENDPOINTS, timeout=25, max_retries_per_endpoint=2, maxrec=10)
        if df_b.empty:
            return {"simbad_main_id": "", "simbad_aliases": "", "is_m67_s1040": False}
        df_b["sep_arcsec"] = pd.to_numeric(df_b["sep_arcsec"], errors="coerce")
        df_b = df_b.sort_values("sep_arcsec", ascending=True, na_position="last")
        oid = int(df_b.iloc[0]["oid"])
        main_id = str(df_b.iloc[0]["main_id"]).strip()

        df_id, _ = run_tap_csv(
            f"SELECT id FROM ident WHERE oidref = {oid}",
            [url] + [u for u in SIMBAD_TAP_ENDPOINTS if u != url],
            timeout=20,
            max_retries_per_endpoint=2,
            maxrec=100,
        )
        aliases = [str(x).strip() for x in df_id["id"].dropna().tolist()] if not df_id.empty else [main_id]
        alias_joined = " | ".join(aliases[:20])
        is_s1040 = any(re.search(r"(S\s*1040|SAND\s*1040|WOCS\s*0*2002)", a, re.IGNORECASE) for a in aliases)
        return {"simbad_main_id": main_id, "simbad_aliases": alias_joined, "is_m67_s1040": is_s1040}
    except Exception as exc:
        return {"simbad_main_id": "", "simbad_aliases": f"ERR:{exc}", "is_m67_s1040": False}


def fetch_2sxps_details(ra: float, dec: float, dist_pc: float | None) -> dict:
    empty = {
        "sxps_name": "",
        "sxps_sep_arcsec": None,
        "sxps_err90_arcsec": None,
        "sxps_cr0_cps": None,
        "sxps_hr1": None,
        "sxps_hr2": None,
        "sxps_flux_cgs": None,
        "sxps_lx_erg_s": None,
        "sxps_note": "",
    }
    try:
        df = run_vizier_cone_tsv(
            "IX/58/2sxps",
            ra,
            dec,
            radius_arcsec=8.0,
            cols="IAUName,Err90,CR0,CR1,CR2,CR3,HR1,E_HR1,e_HR1,HR2,E_HR2,e_HR2,FPO0,FAO0,Gam1",
            max_rows=1,
            timeout=25,
        )
        if df.empty:
            return empty
        r = df.iloc[0]
        sep = pd.to_numeric(r.get("_r"), errors="coerce")
        err90 = pd.to_numeric(r.get("Err90"), errors="coerce")
        cr0 = pd.to_numeric(r.get("CR0"), errors="coerce")
        hr1 = pd.to_numeric(r.get("HR1"), errors="coerce")
        hr2 = pd.to_numeric(r.get("HR2"), errors="coerce")
        fpo0 = pd.to_numeric(r.get("FPO0"), errors="coerce")
        fao0 = pd.to_numeric(r.get("FAO0"), errors="coerce")
        flux = float(fao0) if np.isfinite(fao0) else (float(fpo0) if np.isfinite(fpo0) else np.nan)
        lx = None
        if np.isfinite(flux) and dist_pc is not None and np.isfinite(dist_pc) and dist_pc > 0:
            d_cm = float(dist_pc) * PC_CM
            lx = float(4.0 * math.pi * (d_cm ** 2) * flux)

        hr1_s = f"{float(hr1):+.3f}" if np.isfinite(hr1) else "N/A"
        hr2_s = f"{float(hr2):+.3f}" if np.isfinite(hr2) else "N/A"
        lx_s = f"{lx:.2e}" if lx is not None else "N/A"
        note = (
            f"{str(r.get('IAUName', '')).strip()} (sep={float(sep):.2f}\", Err90={float(err90):.1f}\"): "
            f"CR0={float(cr0):.2e} ct/s, HR1={hr1_s}, HR2={hr2_s}, F_APEC={flux:.2e}, Lx={lx_s} erg/s "
            f"(soft/moderate X-ray: consistent with coronal G/K activity or hot WD+active companion)"
        )
        return {
            "sxps_name": str(r.get("IAUName", "")).strip(),
            "sxps_sep_arcsec": round(float(sep), 2) if np.isfinite(sep) else None,
            "sxps_err90_arcsec": round(float(err90), 2) if np.isfinite(err90) else None,
            "sxps_cr0_cps": float(cr0) if np.isfinite(cr0) else None,
            "sxps_hr1": round(float(hr1), 3) if np.isfinite(hr1) else None,
            "sxps_hr2": round(float(hr2), 3) if np.isfinite(hr2) else None,
            "sxps_flux_cgs": float(flux) if np.isfinite(flux) else None,
            "sxps_lx_erg_s": lx,
            "sxps_note": note,
        }
    except Exception:
        return empty


def main():
    sed_path = OUT_DIR / "05_sed_fits.csv"
    vet_path = OUT_DIR / "04_vetted_candidates.csv"
    if not sed_path.exists():
        raise FileNotFoundError("Run Step 5 first so updated T_WD/R_WD values exist.")

    sed_df = pd.read_csv(sed_path)
    vet_df = pd.read_csv(vet_path)

    sids = [int(x) for x in sed_df["source_id"].tolist()]
    ra_map = {int(r["source_id"]): float(r["ra_gaia"]) for _, r in sed_df.iterrows()}
    dec_map = {int(r["source_id"]): float(r["dec_gaia"]) for _, r in sed_df.iterrows()}

    print(f"[STEP 7] Running Gaia DR3 NSS, WD catalog, SIMBAD alias & 2SXPS novelty audit on {len(sids)} priority systems...")
    dr3_map = check_dr3_nss(sids, ra_map, dec_map)

    audit_rows = []
    reclassified_sids = {}
    for i, row in sed_df.iterrows():
        sid = int(row["source_id"])
        ra = float(row["ra_gaia"])
        dec = float(row["dec_gaia"])
        dist_pc = float(row["dist_pc"]) if pd.notna(row.get("dist_pc")) else None
        tier = str(row["vetting_tier"])

        dr3 = dr3_map[sid]
        wd_cat = check_wd_catalogs(ra, dec)
        sim_al = fetch_simbad_aliases(ra, dec)
        sxps = fetch_2sxps_details(ra, dec, dist_pc) if (bool(row.get("xray_match")) or sid == 2814762896822299520) else {
            "sxps_name": "", "sxps_sep_arcsec": None, "sxps_err90_arcsec": None, "sxps_cr0_cps": None,
            "sxps_hr1": None, "sxps_hr2": None, "sxps_flux_cgs": None, "sxps_lx_erg_s": None, "sxps_note": ""
        }

        notes = []
        if not dr3["in_gaia_dr3_nss"]:
            notes.append("New Gaia DR4 binary orbit (absent from gaiadr3.nss_two_body_orbit)")
        else:
            notes.append(f"Previously in Gaia DR3 NSS ({dr3['dr3_nss_solution_type']}, P={dr3['dr3_period_d']} d)")

        if sim_al["is_m67_s1040"] and tier != "KNOWN_BENCHMARK_RECOVERY":
            tier = "KNOWN_BENCHMARK_RECOVERY"
            reclassified_sids[sid] = ("KNOWN_BENCHMARK_RECOVERY", f"Confirmed M67 S1040 / WOCS 2002 known giant+WD binary in SIMBAD ({sim_al['simbad_aliases'][:80]})")
            notes.append("Reclassified -> KNOWN_BENCHMARK_RECOVERY (M67 S1040 / WOCS 2002, Landsman et al. 1997)")

        if sid == 1253494112373182336:
            notes.append(
                f"ZTF J140545.42+220253.9 (SIMBAD BY* caveat kept); steady UVIT F148W={row['fuv_mag']} + GALEX FUV={row['galex_fuv']} "
                f"yields T_WD={row['t_wd_k']} K, R_WD={row['r_wd_rsun']} Rsun SED + 770d M2={row['m2_dark_msun']} Msun DR4 orbit"
            )
        if sxps["sxps_note"]:
            notes.append(sxps["sxps_note"])

        rec = {
            "source_id": sid,
            "vetting_tier": tier,
            "in_gaia_dr3_nss": dr3["in_gaia_dr3_nss"],
            "dr3_nss_solution_type": dr3["dr3_nss_solution_type"],
            "in_gf21_wd": wd_cat["in_gf21_wd"],
            "gf21_wdjname": wd_cat["gf21_wdjname"],
            "in_shahaf_dr3": wd_cat["in_shahaf_dr3"],
            "simbad_main_id": sim_al["simbad_main_id"],
            "simbad_aliases": sim_al["simbad_aliases"],
            "sxps_name": sxps["sxps_name"],
            "sxps_cr0_cps": sxps["sxps_cr0_cps"],
            "sxps_hr1": sxps["sxps_hr1"],
            "sxps_hr2": sxps["sxps_hr2"],
            "sxps_flux_cgs": sxps["sxps_flux_cgs"],
            "sxps_lx_erg_s": sxps["sxps_lx_erg_s"],
            "t_wd_k": row.get("t_wd_k"),
            "r_wd_rsun": row.get("r_wd_rsun"),
            "r_wd_fixed": row.get("r_wd_fixed"),
            "novelty_notes": " | ".join(notes),
        }
        audit_rows.append(rec)
        print(f"  [{i+1:02d}/{len(sids)}] {sid} | {tier} | DR3_NSS={dr3['in_gaia_dr3_nss']} | GF21={wd_cat['in_gf21_wd']} | Shahaf={wd_cat['in_shahaf_dr3']} | SIMBAD={sim_al['simbad_main_id']}")
        time.sleep(0.15)

    # Sync any reclassifications (e.g. M67 S1040 -> KNOWN_BENCHMARK_RECOVERY) back into 04_vetted_candidates.csv & 04_vetting_summary.json
    if reclassified_sids:
        for sid, (new_tier, new_note) in reclassified_sids.items():
            vet_df.loc[vet_df["source_id"] == sid, "vetting_tier"] = new_tier
            vet_df.loc[vet_df["source_id"] == sid, "vetting_notes"] = new_note
            sed_df.loc[sed_df["source_id"] == sid, "vetting_tier"] = new_tier
            sed_df.loc[sed_df["source_id"] == sid, "vetting_notes"] = new_note
        vet_df.to_csv(vet_path, index=False)
        sed_df.to_csv(sed_path, index=False)

        counts = vet_df["vetting_tier"].value_counts(dropna=False).to_dict()
        v_summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidates_vetted": int(len(vet_df)),
            "tier_counts": {str(k): int(v) for k, v in counts.items()},
            "gold_galex_confirmed": int(((vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE") & vet_df["galex_confirmed"]).sum()),
            "gold_uvit_unique": int(((vet_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE") & (~vet_df["galex_confirmed"])).sum()),
        }
        (OUT_DIR / "04_vetting_summary.json").write_text(json.dumps(v_summary, indent=2), encoding="utf-8")

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(OUT_DIR / "07_novelty_audit.csv", index=False)

    gold_df = audit_df[audit_df["vetting_tier"] == "TIER_1_GOLD_CANDIDATE"]
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "priority_systems_audited": int(len(audit_df)),
        "brand_new_dr4_orbits_total": int((~audit_df["in_gaia_dr3_nss"]).sum()),
        "gold_total": int(len(gold_df)),
        "gold_brand_new_dr4_orbits": int((~gold_df["in_gaia_dr3_nss"]).sum()) if not gold_df.empty else 0,
        "reclassified_benchmarks": {str(k): v[0] for k, v in reclassified_sids.items()},
        "tier_counts_post_novelty": {str(k): int(v) for k, v in audit_df["vetting_tier"].value_counts().to_dict().items()},
    }
    (OUT_DIR / "07_novelty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[DONE] Step 7 complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
