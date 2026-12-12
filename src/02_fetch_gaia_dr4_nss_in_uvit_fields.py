"""
Step 2: Live-inspect ESA Gaia DR4 TAP schema (`gaiadr4.nss_two_body_orbit` and
`gaiadr4.gaia_source`), then fetch ALL Gaia DR4 two-body binary orbits lying
inside ISRO AstroSat UVIT DR1's pointed field footprints using resumable
batched cone queries with automatic mirror failover (ESA -> Gaia@AIP -> ARI).

Zero-Truncation Guarantee:
  - Uses batches of 6 fields (~48 batches for ~291 UVIT fields).
  - If ANY batch hits >= 1,900 rows (approaching ESA /sync's 2,000-row limit),
    it automatically splits into single-field queries; if a single dense field
    still hits >= 1,900 rows, it executes an asynchronous TAP job (/async)
    to retrieve 100% of rows with zero clipping.

Zero login required. Saves `data_cache/gaia_dr4_nss_in_uvit.csv.gz` and
`outputs/02_gaia_fetch_summary.json`.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tap_utils import GAIA_TAP_ENDPOINTS, inspect_table_columns, run_tap_async_csv, run_tap_csv

OUT_DIR = Path("outputs")
CACHE_DIR = Path("data_cache")
BATCH_DIR = CACHE_DIR / "gaia_batches"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BATCH_DIR.mkdir(parents=True, exist_ok=True)

SYNC_TRUNCATION_GUARD = 1900

WANTED_NSS_COLS = [
    "source_id",
    "solution_type",
    "subtype",
    "gof",
    "significance",
    "flags",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "pmra",
    "pmdec",
    "period",
    "period_error",
    "eccentricity",
    "eccentricity_error",
    "inclination",
    "semi_major_axis",
    "semi_major_axis_error",
    "a_thiele_innes",
    "b_thiele_innes",
    "f_thiele_innes",
    "g_thiele_innes",
    "semi_amplitude_primary",
    "semi_amplitude_primary_error",
    "center_of_mass_velocity",
]

WANTED_GS_COLS = [
    "ref_epoch",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "ruwe",
    "teff_gspphot",
    "logg_gspphot",
    "mh_gspphot",
    "ag_gspphot",
    "ebpminrp_gspphot",
    "distance_gspphot",
    "non_single_star",
]


def query_cones_no_truncation(chunk: list[dict], select_sql: str, mirrors: list[str]) -> tuple[pd.DataFrame, str]:
    or_clauses = [
        f"1=CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {f['ra_deg']}, {f['dec_deg']}, {f['radius_deg']}))"
        for f in chunk
    ]
    adql = f"""
    SELECT {select_sql}
    FROM gaiadr4.nss_two_body_orbit AS n
    JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
    WHERE {" OR ".join(or_clauses)}
    """
    df_b, mirror = run_tap_csv(adql, mirrors, timeout=180, max_retries_per_endpoint=3, maxrec=100000)

    if len(df_b) < SYNC_TRUNCATION_GUARD:
        return df_b, mirror

    if len(chunk) > 1:
        print(f"    [SPLIT] Batch hit {len(df_b)} rows (>= {SYNC_TRUNCATION_GUARD}); splitting {len(chunk)} fields to prevent sync truncation...")
        parts = []
        used_m = mirror
        for single in chunk:
            sub_df, used_m = query_cones_no_truncation([single], select_sql, mirrors)
            if not sub_df.empty:
                parts.append(sub_df)
            time.sleep(0.25)
        return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), used_m

    print(f"    [ASYNC] Single dense field {chunk[0]['field_id']} hit {len(df_b)} rows; switching to TAP /async for 100% completeness...")
    return run_tap_async_csv(adql, mirrors, poll_timeout_s=240)


def main():
    fields_payload = json.loads((OUT_DIR / "01_uvit_fields.json").read_text(encoding="utf-8"))
    fields = fields_payload["fields"]
    print(f"[STEP 2] Inspecting live Gaia DR4 TAP schema for {len(fields)} UVIT footprints...")

    nss_schema, url_nss = inspect_table_columns("gaiadr4.nss_two_body_orbit", GAIA_TAP_ENDPOINTS)
    gs_schema, url_gs = inspect_table_columns("gaiadr4.gaia_source", GAIA_TAP_ENDPOINTS)
    if nss_schema.empty or gs_schema.empty:
        raise RuntimeError("Failed to inspect Gaia DR4 TAP_SCHEMA.columns across all mirrors.")

    avail_nss = set(nss_schema["column_name"].astype(str).str.lower())
    avail_gs = set(gs_schema["column_name"].astype(str).str.lower())

    use_nss = [c for c in WANTED_NSS_COLS if c.lower() in avail_nss]
    use_gs = [c for c in WANTED_GS_COLS if c.lower() in avail_gs]
    print(f"[SCHEMA] Connected to {url_nss}; NSS cols={len(use_nss)}, gaia_source cols={len(use_gs)}")

    schema_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "nss_endpoint": url_nss,
        "gs_endpoint": url_gs,
        "selected_nss_cols": use_nss,
        "selected_gs_cols": use_gs,
        "missing_optional_nss": [c for c in WANTED_NSS_COLS if c not in use_nss],
        "missing_optional_gs": [c for c in WANTED_GS_COLS if c not in use_gs],
    }
    (OUT_DIR / "02_gaia_dr4_schema.json").write_text(json.dumps(schema_out, indent=2), encoding="utf-8")

    ordered_mirrors = [url_nss] + [u for u in GAIA_TAP_ENDPOINTS if u != url_nss]

    sel_parts = [f"n.{c}" for c in use_nss]
    for core_c in ("ra", "dec", "parallax", "parallax_error", "pmra", "pmdec"):
        if core_c in avail_gs:
            sel_parts.append(f"g.{core_c} AS gs_{core_c}")
    for c in use_gs:
        sel_parts.append(f"g.{c}")
    select_sql = ", ".join(sel_parts)

    batch_size = 6
    n_batches = (len(fields) + batch_size - 1) // batch_size
    all_dfs = []
    endpoints_used = set()

    for bi in range(n_batches):
        batch_file = BATCH_DIR / f"batch_{bi:03d}.csv.gz"
        if batch_file.exists():
            df_b = pd.read_csv(batch_file, low_memory=False)
            all_dfs.append(df_b)
            print(f"  [BATCH {bi+1:02d}/{n_batches}] cached ({len(df_b)} rows)")
            continue

        chunk = fields[bi * batch_size : (bi + 1) * batch_size]
        df_b, mirror = query_cones_no_truncation(chunk, select_sql, ordered_mirrors)
        endpoints_used.add(mirror)
        df_b.to_csv(batch_file, index=False, compression="gzip")
        all_dfs.append(df_b)
        print(f"  [BATCH {bi+1:02d}/{n_batches}] fetched {len(df_b):5d} Gaia DR4 orbits via {mirror}")
        time.sleep(0.35)

    non_empty = [d for d in all_dfs if not d.empty]
    if not non_empty:
        raise RuntimeError("No Gaia DR4 batch results returned!")

    merged = pd.concat(non_empty, ignore_index=True)
    if "significance" in merged.columns:
        merged["significance"] = pd.to_numeric(merged["significance"], errors="coerce")
        merged = merged.sort_values("significance", ascending=False)
    merged = merged.drop_duplicates(subset=["source_id"], keep="first").reset_index(drop=True)

    out_cache = CACHE_DIR / "gaia_dr4_nss_in_uvit.csv.gz"
    merged.to_csv(out_cache, index=False, compression="gzip")

    sol_counts = merged["solution_type"].value_counts(dropna=False).to_dict() if "solution_type" in merged.columns else {}
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "uvit_fields_queried": len(fields),
        "unique_gaia_dr4_nss_orbits_in_uvit_footprints": int(len(merged)),
        "solution_type_counts": {str(k): int(v) for k, v in sol_counts.items()},
        "mirrors_used": sorted(endpoints_used),
        "cache_file": str(out_cache),
    }
    (OUT_DIR / "02_gaia_fetch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Step 2 complete: {len(merged)} unique Gaia DR4 two-body orbits inside UVIT DR1 footprints!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
