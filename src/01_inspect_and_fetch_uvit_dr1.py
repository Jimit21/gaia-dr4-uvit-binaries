"""
Step 1: Inspect live VizieR schema for AstroSat UVIT DR1
(`J/ApJS/275/34/uvit_dr1`; Piridi et al. 2024, ApJS, 275, 34), download all
Far-UV (FUV) detected sources (with TAP / Harvard CfA ASU-TSV fallback) into
`data_cache/`, and group detections into pointed UVIT field footprints.

No login required.
"""

import io
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from tap_utils import DEFAULT_HEADERS, VIZIER_TAP_ENDPOINTS, inspect_table_columns, run_tap_csv

OUT_DIR = Path("outputs")
CACHE_DIR = Path("data_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

UVIT_TABLE = "J/ApJS/275/34/uvit_dr1"
VIZIER_ASU_ENDPOINTS = [
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
]

# Official AstroSat UVIT filter -> standard band name mapping (Piridi et al. 2024, ApJS, 275, 34)
FUV_FILTER_TO_BAND = {
    "CaF2": "F148W",
    "F148W": "F148W",
    "BaF2": "F154W",
    "F154W": "F154W",
    "Sapphire": "F169M",
    "F169M": "F169M",
    "Silica": "F172M",
    "F172M": "F172M",
}
NUV_FILTER_TO_BAND = {
    "Silica15": "N242W",
    "N242W": "N242W",
    "NUVB13": "N245M",
    "N245M": "N245M",
    "NUVB4": "N263M",
    "N263M": "N263M",
    "NUVB15": "N219M",
    "N219M": "N219M",
    "NUVN2": "N279N",
    "N279N": "N279N",
}
FUV_PRIORITY = ["F148W", "F154W", "F169M", "F172M"]
NUV_PRIORITY = ["N242W", "N245M", "N263M", "N219M", "N279N"]


def parse_asu_tsv(text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse VizieR ASU-TSV output into (schema_df, data_df)."""
    schema_rows = []
    data_lines = []
    for line in text.splitlines():
        if line.startswith("#Column\t"):
            parts = line.split("\t")
            cname = parts[1].strip() if len(parts) > 1 else ""
            fmt = parts[2].strip("() ") if len(parts) > 2 else ""
            desc = parts[3].strip() if len(parts) > 3 else ""
            if cname:
                schema_rows.append({
                    "column_name": cname,
                    "datatype": fmt,
                    "unit": "",
                    "description": desc,
                })
        elif line and not line.startswith("#"):
            data_lines.append(line)

    schema_df = pd.DataFrame(schema_rows)
    if len(data_lines) <= 3:
        return schema_df, pd.DataFrame()
    # Lines 0..2 are header, units, and dashed separator in ASU-TSV
    tsv_body = "\n".join([data_lines[0]] + data_lines[3:])
    data_df = pd.read_csv(io.StringIO(tsv_body), sep="\t", low_memory=False)
    return schema_df, data_df


def fetch_asu_tsv(params: dict, timeout: int = 120) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    last_err = None
    for url in VIZIER_ASU_ENDPOINTS:
        try:
            resp = requests.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
            resp.raise_for_status()
            schema_df, data_df = parse_asu_tsv(resp.text)
            return schema_df, data_df, url
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All VizieR ASU-TSV endpoints failed: {last_err}")


def find_first_matching_col(cols: list[str], patterns: list[str]) -> str | None:
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in cols:
            if rx.fullmatch(c):
                return c
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for c in cols:
            if rx.search(c):
                return c
    return None


def detect_uvit_columns(col_names: list[str]) -> dict:
    """Dynamically map RA, Dec, ID, Filter, Magnitude, and Field columns from live schema."""
    ra_col = find_first_matching_col(col_names, [r"RAJ2000", r"_RAJ2000", r"RA_ICRS", r"RAdeg", r"ra"])
    dec_col = find_first_matching_col(col_names, [r"DEJ2000", r"_DEJ2000", r"DE_ICRS", r"DEdeg", r"dec"])
    id_col = find_first_matching_col(col_names, [r"UID", r"UVIT.*", r"Name", r"ID", r"recno", r"Source.*"])
    field_col = find_first_matching_col(col_names, [r"PIDTID", r"Field.*", r"ObsID.*", r"Obs.*", r"File.*"])
    filter_col = find_first_matching_col(col_names, [r"Filter", r"Band.*"])
    epoch_col = find_first_matching_col(col_names, [r"MJD.*", r"Epoch.*", r"Date.*", r"ObsDate.*"])

    fuv_mag_cols = []
    fuv_err_map = {}
    nuv_mag_cols = []
    nuv_err_map = {}

    bad_prefixes = ("e_", "f_", "n_", "q_", "l_", "u_")
    bad_substrings = ("err", "flux", "snr", "exp", "flag", "lim", "cnt", "rate", "fwhm")

    for c in col_names:
        cl = c.lower()
        if cl.startswith(bad_prefixes) or any(b in cl for b in bad_substrings):
            continue
        if re.match(r"^(f1[4-8]\d[a-z0-9]*|fuv.*mag|fuv)$", cl):
            fuv_mag_cols.append(c)
            err_c = find_first_matching_col(col_names, [rf"e_{re.escape(c)}", rf"{re.escape(c)}_?err"])
            if err_c:
                fuv_err_map[c] = err_c
        elif re.match(r"^(n2[0-9]\d[a-z0-9]*|nuv.*mag|nuv)$", cl):
            nuv_mag_cols.append(c)
            err_c = find_first_matching_col(col_names, [rf"e_{re.escape(c)}", rf"{re.escape(c)}_?err"])
            if err_c:
                nuv_err_map[c] = err_c

    # Live J/ApJS/275/34/uvit_dr1 uses long-format rows with Filter + corPSFmag/AUTOmag/IRAFmag/ISOmag
    long_mag_cols = [c for c in ("corPSFmag", "AUTOmag", "IRAFmag", "ISOmag", "APERmag12") if c in col_names]
    long_err_cols = [c for c in ("e_IRAFmag", "e_AUTOmag", "e_ISOmag", "e_APERmag12") if c in col_names]

    if not ra_col or not dec_col:
        raise RuntimeError(f"Could not detect RA/Dec columns in {UVIT_TABLE}. Columns: {col_names}")
    if not fuv_mag_cols and not (filter_col and long_mag_cols):
        raise RuntimeError(f"Could not detect FUV magnitude columns in {UVIT_TABLE}. Columns: {col_names}")

    return {
        "schema_format": "wide" if fuv_mag_cols else "long_filter",
        "ra": ra_col,
        "dec": dec_col,
        "id": id_col,
        "field": field_col,
        "filter": filter_col,
        "epoch": epoch_col,
        "fuv_mag_cols": fuv_mag_cols,
        "fuv_err_map": fuv_err_map,
        "nuv_mag_cols": nuv_mag_cols,
        "nuv_err_map": nuv_err_map,
        "long_mag_cols": long_mag_cols,
        "long_err_cols": long_err_cols,
    }


def quote_col(c: str) -> str:
    return f'"{c}"'


def cluster_uvit_fields(df: pd.DataFrame, ra_col: str, dec_col: str, field_col: str | None) -> list[dict]:
    """
    Group UVIT FUV detections into distinct pointed fields (~28 arcmin diameter).
    Uses explicit field column if present; otherwise greedy 0.30 deg sky clustering
    via 3D unit-sphere cKDTree.
    """
    fields = []
    if field_col and field_col in df.columns and df[field_col].notna().sum() > 0.5 * len(df):
        for fname, grp in df.groupby(field_col):
            ras = grp[ra_col].to_numpy(dtype=float)
            decs = grp[dec_col].to_numpy(dtype=float)
            ra_rad = np.deg2rad(ras)
            dec_rad = np.deg2rad(decs)
            x = np.cos(dec_rad) * np.cos(ra_rad)
            y = np.cos(dec_rad) * np.sin(ra_rad)
            z = np.sin(dec_rad)
            mx, my, mz = x.mean(), y.mean(), z.mean()
            norm = math.sqrt(mx * mx + my * my + mz * mz)
            mx, my, mz = mx / norm, my / norm, mz / norm
            c_ra = math.degrees(math.atan2(my, mx)) % 360.0
            c_dec = math.degrees(math.asin(max(-1.0, min(1.0, mz))))
            dots = np.clip(x * mx + y * my + z * mz, -1.0, 1.0)
            max_sep_deg = float(np.rad2deg(np.arccos(dots)).max())
            fields.append({
                "field_id": str(fname),
                "ra_deg": round(c_ra, 5),
                "dec_deg": round(c_dec, 5),
                "radius_deg": round(min(0.65, max(0.24, max_sep_deg + 0.04)), 4),
                "n_fuv_sources": int(len(grp)),
            })
        fields.sort(key=lambda x: x["n_fuv_sources"], reverse=True)
        return fields

    ra_rad = np.deg2rad(df[ra_col].to_numpy(dtype=float))
    dec_rad = np.deg2rad(df[dec_col].to_numpy(dtype=float))
    xyz = np.column_stack([
        np.cos(dec_rad) * np.cos(ra_rad),
        np.cos(dec_rad) * np.sin(ra_rad),
        np.sin(dec_rad),
    ])
    tree = cKDTree(xyz)
    chord_r = 2.0 * math.sin(math.radians(0.30) / 2.0)
    visited = np.zeros(len(xyz), dtype=bool)
    fid = 1

    for idx in range(len(xyz)):
        if visited[idx]:
            continue
        nbrs = tree.query_ball_point(xyz[idx], r=chord_r)
        cluster_pts = [p for p in nbrs if not visited[p]]
        if not cluster_pts:
            continue
        visited[cluster_pts] = True
        pts = xyz[cluster_pts]
        mean_v = pts.mean(axis=0)
        mean_v /= np.linalg.norm(mean_v)
        nbrs2 = tree.query_ball_point(mean_v, r=2.0 * math.sin(math.radians(0.32) / 2.0))
        extra = [p for p in nbrs2 if not visited[p]]
        if extra:
            visited[extra] = True
            cluster_pts.extend(extra)
            pts = xyz[cluster_pts]
            mean_v = pts.mean(axis=0)
            mean_v /= np.linalg.norm(mean_v)

        c_ra = math.degrees(math.atan2(mean_v[1], mean_v[0])) % 360.0
        c_dec = math.degrees(math.asin(max(-1.0, min(1.0, mean_v[2]))))
        dots = np.clip(pts @ mean_v, -1.0, 1.0)
        max_sep_deg = float(np.rad2deg(np.arccos(dots)).max())
        fields.append({
            "field_id": f"UVIT_F{fid:03d}",
            "ra_deg": round(c_ra, 5),
            "dec_deg": round(c_dec, 5),
            "radius_deg": round(min(0.60, max(0.24, max_sep_deg + 0.04)), 4),
            "n_fuv_sources": int(len(cluster_pts)),
        })
        fid += 1

    fields.sort(key=lambda x: x["n_fuv_sources"], reverse=True)
    return fields


def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    return np.column_stack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ])


def coalesce_long_format_uvit(raw_df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    """
    Convert long-format UVIT DR1 filter detections (one row per Filter) into one row
    per unique FUV source (deduplicated within 1.5\"), choosing corPSFmag when finite
    (else AUTOmag), prioritizing F148W > F154W > F169M > F172M, and attaching matched
    NUV photometry (N242W > N245M > N263M > N219M > N279N) within 1.5\".
    """
    flt_col = col_map["filter"]
    ra_col = col_map["ra"]
    dec_col = col_map["dec"]
    field_col = col_map["field"]
    id_col = col_map["id"]

    df = raw_df.copy()
    df[flt_col] = df[flt_col].astype(str).str.strip()
    if field_col and field_col in df.columns:
        df[field_col] = df[field_col].astype(str).str.strip()
    if id_col and id_col in df.columns:
        df[id_col] = df[id_col].astype(str).str.strip()

    df["uvit_ra"] = pd.to_numeric(df[ra_col], errors="coerce")
    df["uvit_dec"] = pd.to_numeric(df[dec_col], errors="coerce")

    cor_psf = pd.to_numeric(df["corPSFmag"], errors="coerce") if "corPSFmag" in df.columns else pd.Series(np.nan, index=df.index)
    auto_mag = pd.to_numeric(df["AUTOmag"], errors="coerce") if "AUTOmag" in df.columns else pd.Series(np.nan, index=df.index)
    e_iraf = pd.to_numeric(df["e_IRAFmag"], errors="coerce") if "e_IRAFmag" in df.columns else pd.Series(np.nan, index=df.index)
    e_auto = pd.to_numeric(df["e_AUTOmag"], errors="coerce") if "e_AUTOmag" in df.columns else pd.Series(np.nan, index=df.index)

    use_psf = cor_psf.notna()
    df["det_mag"] = np.where(use_psf, cor_psf, auto_mag)
    df["det_err"] = np.where(use_psf & e_iraf.notna(), e_iraf, e_auto)
    df = df[df["uvit_ra"].notna() & df["uvit_dec"].notna() & df["det_mag"].notna()].copy()

    fuv_df = df[df[flt_col].isin(FUV_FILTER_TO_BAND)].copy()
    fuv_df["band"] = fuv_df[flt_col].map(FUV_FILTER_TO_BAND)
    fuv_prio = {b: i for i, b in enumerate(FUV_PRIORITY)}
    fuv_df["prio"] = fuv_df["band"].map(fuv_prio).fillna(99)
    fuv_df = fuv_df.sort_values(["prio", "det_err", "det_mag"], ascending=[True, True, True]).reset_index(drop=True)

    # Deduplicate multi-filter / overlapping-field FUV detections of the same sky source within 1.5 arcsec
    xyz_fuv = radec_to_xyz(fuv_df["uvit_ra"].to_numpy(float), fuv_df["uvit_dec"].to_numpy(float))
    tree_fuv = cKDTree(xyz_fuv)
    merge_chord = 2.0 * math.sin(math.radians(1.5 / 3600.0) / 2.0)
    keep_mask = np.zeros(len(fuv_df), dtype=bool)
    visited = np.zeros(len(fuv_df), dtype=bool)
    for idx in range(len(fuv_df)):
        if visited[idx]:
            continue
        keep_mask[idx] = True
        nbrs = tree_fuv.query_ball_point(xyz_fuv[idx], r=merge_chord)
        visited[nbrs] = True

    uniq_fuv = fuv_df.loc[keep_mask].copy().reset_index(drop=True)
    uniq_fuv["best_fuv_mag"] = np.round(uniq_fuv["det_mag"].to_numpy(float), 4)
    uniq_fuv["best_fuv_err"] = np.round(uniq_fuv["det_err"].to_numpy(float), 4)
    uniq_fuv["best_fuv_band"] = uniq_fuv["band"].astype(str)

    # Attach best NUV detection within 1.5 arcsec
    nuv_df = df[df[flt_col].isin(NUV_FILTER_TO_BAND)].copy()
    if not nuv_df.empty:
        nuv_df["band"] = nuv_df[flt_col].map(NUV_FILTER_TO_BAND)
        nuv_prio = {b: i for i, b in enumerate(NUV_PRIORITY)}
        nuv_df["prio"] = nuv_df["band"].map(nuv_prio).fillna(99)
        nuv_df = nuv_df.sort_values(["prio", "det_err", "det_mag"], ascending=[True, True, True]).reset_index(drop=True)

        xyz_nuv = radec_to_xyz(nuv_df["uvit_ra"].to_numpy(float), nuv_df["uvit_dec"].to_numpy(float))
        xyz_uniq = radec_to_xyz(uniq_fuv["uvit_ra"].to_numpy(float), uniq_fuv["uvit_dec"].to_numpy(float))
        tree_nuv = cKDTree(xyz_nuv)
        dists, idxs = tree_nuv.query(xyz_uniq, k=1, distance_upper_bound=merge_chord)
        has_nuv = np.isfinite(dists) & (idxs < len(nuv_df))
        best_nuv = np.full(len(uniq_fuv), np.nan, dtype=float)
        best_nuv_band = np.full(len(uniq_fuv), "", dtype=object)
        best_nuv[has_nuv] = np.round(nuv_df["det_mag"].to_numpy(float)[idxs[has_nuv]], 4)
        best_nuv_band[has_nuv] = nuv_df["band"].to_numpy(object)[idxs[has_nuv]]
        uniq_fuv["best_nuv_mag"] = best_nuv
        uniq_fuv["best_nuv_band"] = best_nuv_band
    else:
        uniq_fuv["best_nuv_mag"] = np.nan
        uniq_fuv["best_nuv_band"] = ""

    return uniq_fuv


def main():
    print(f"[STEP 1] Inspecting live VizieR schema for {UVIT_TABLE}...")
    schema_mode = "TAP"
    try:
        schema_df, used_url = inspect_table_columns(UVIT_TABLE, VIZIER_TAP_ENDPOINTS)
        if schema_df.empty:
            raise RuntimeError(f"TAP_SCHEMA returned 0 columns for {UVIT_TABLE} on {used_url}.")
    except Exception as exc:
        print(f"[WARN] VizieR TAP unreachable ({exc}); falling back to live VizieR ASU-TSV mirror...")
        schema_mode = "ASU-TSV"
        schema_df, _, used_url = fetch_asu_tsv(
            {"-source": UVIT_TABLE, "-out.all": "1", "-out.max": "1"},
            timeout=60,
        )
        if schema_df.empty:
            raise RuntimeError(f"Both VizieR TAP and ASU-TSV schema inspection failed for {UVIT_TABLE}.")

    col_names = schema_df["column_name"].astype(str).tolist()
    col_map = detect_uvit_columns(col_names)
    print(f"[SCHEMA] Connected via {schema_mode} to {used_url}; found {len(col_names)} columns (format={col_map['schema_format']}).")
    print(f"[SCHEMA] Mapped RA={col_map['ra']}, DEC={col_map['dec']}, FIELD={col_map['field']}, FILTER={col_map['filter']}")

    schema_out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": schema_mode,
        "endpoint": used_url,
        "table": UVIT_TABLE,
        "detected_mapping": col_map,
        "all_columns": schema_df.to_dict(orient="records"),
    }
    (OUT_DIR / "01_uvit_schema.json").write_text(json.dumps(schema_out, indent=2), encoding="utf-8")

    cache_file = CACHE_DIR / "uvit_dr1_fuv.csv.gz"
    if cache_file.exists() and cache_file.stat().st_size > 10000:
        print(f"[CACHE] Loading existing UVIT DR1 FUV cache from {cache_file}...")
        uvit_df = pd.read_csv(cache_file, low_memory=False)
    elif col_map["schema_format"] == "long_filter":
        wanted_cols = [
            "recno", col_map["field"], col_map["filter"], col_map["id"],
            col_map["ra"], col_map["dec"],
            "corPSFmag", "AUTOmag", "e_AUTOmag", "IRAFmag", "e_IRAFmag",
            "ISOmag", "e_ISOmag", "RAdegC", "DEdegC", "Flagid", "Nepoch", "Class", "Stype",
        ]
        wanted_cols = [c for c in dict.fromkeys(wanted_cols) if c and c in col_names]
        if schema_mode == "TAP":
            sel_sql = ", ".join(quote_col(c) for c in wanted_cols)
            ra_q = quote_col(col_map["ra"])
            chunks = []
            for ra_lo in range(0, 360, 30):
                ra_hi = ra_lo + 30
                hi_op = "<=" if ra_hi == 360 else "<"
                adql = f"""
                SELECT {sel_sql}
                FROM "{UVIT_TABLE}"
                WHERE {ra_q} >= {ra_lo} AND {ra_q} {hi_op} {ra_hi}
                """
                df_slice, _ = run_tap_csv(adql, VIZIER_TAP_ENDPOINTS, timeout=120, maxrec=100000)
                print(f"  [UVIT RA {ra_lo:3d}..{ra_hi:3d}] fetched {len(df_slice):6d} rows")
                if not df_slice.empty:
                    chunks.append(df_slice)
            raw_df = pd.concat(chunks, ignore_index=True)
        else:
            # Fetch per-Filter cleanly via CfA VizieR ASU-TSV so every filter is retrieved with zero truncation
            chunks = []
            all_filters = ["CaF2", "BaF2", "Sapphire", "Silica", "Silica15", "NUVB13", "NUVB4", "NUVB15", "NUVN2"]
            for flt in all_filters:
                _, df_flt, _ = fetch_asu_tsv(
                    {
                        "-source": UVIT_TABLE,
                        "Filter": f"={flt}",
                        "-out": ",".join(wanted_cols),
                        "-out.max": "unlimited",
                    },
                    timeout=120,
                )
                print(f"  [UVIT Filter={flt:8s}] fetched {len(df_flt):6d} rows")
                if not df_flt.empty:
                    chunks.append(df_flt)
            raw_df = pd.concat(chunks, ignore_index=True)

        uvit_df = coalesce_long_format_uvit(raw_df, col_map)
        uvit_df.to_csv(cache_file, index=False, compression="gzip")
        print(f"[CACHE] Saved {len(uvit_df)} unique UVIT DR1 FUV sources to {cache_file}")
    else:
        select_cols = [col_map["ra"], col_map["dec"]]
        for optional_key in ("id", "field", "epoch"):
            if col_map[optional_key] and col_map[optional_key] not in select_cols:
                select_cols.append(col_map[optional_key])
        for c in col_map["fuv_mag_cols"]:
            select_cols.append(c)
            if c in col_map["fuv_err_map"]:
                select_cols.append(col_map["fuv_err_map"][c])
        for c in col_map["nuv_mag_cols"]:
            select_cols.append(c)
            if c in col_map["nuv_err_map"]:
                select_cols.append(col_map["nuv_err_map"][c])

        select_cols = list(dict.fromkeys(select_cols))
        sel_sql = ", ".join(quote_col(c) for c in select_cols)
        fuv_cond = " OR ".join(f"{quote_col(c)} IS NOT NULL" for c in col_map["fuv_mag_cols"])
        ra_q = quote_col(col_map["ra"])

        chunks = []
        for ra_lo in range(0, 360, 30):
            ra_hi = ra_lo + 30
            hi_op = "<=" if ra_hi == 360 else "<"
            adql = f"""
            SELECT {sel_sql}
            FROM "{UVIT_TABLE}"
            WHERE ({fuv_cond})
              AND {ra_q} >= {ra_lo} AND {ra_q} {hi_op} {ra_hi}
            """
            df_slice, _ = run_tap_csv(adql, VIZIER_TAP_ENDPOINTS, timeout=120, maxrec=100000)
            print(f"  [UVIT RA {ra_lo:3d}..{ra_hi:3d}] fetched {len(df_slice):6d} FUV rows")
            if not df_slice.empty:
                chunks.append(df_slice)

        if not chunks:
            raise RuntimeError("Fetched 0 FUV sources from UVIT DR1!")
        uvit_df = pd.concat(chunks, ignore_index=True)

        fuv_mags = uvit_df[col_map["fuv_mag_cols"]].apply(pd.to_numeric, errors="coerce")
        best_fuv = np.full(len(uvit_df), np.nan, dtype=float)
        best_fuv_err = np.full(len(uvit_df), np.nan, dtype=float)
        best_fuv_band = np.full(len(uvit_df), "", dtype=object)
        for c in col_map["fuv_mag_cols"]:
            vals = fuv_mags[c].to_numpy(dtype=float)
            errs = pd.to_numeric(uvit_df[col_map["fuv_err_map"][c]], errors="coerce").to_numpy(dtype=float) if c in col_map["fuv_err_map"] else np.full(len(uvit_df), np.nan)
            take = np.isnan(best_fuv) & np.isfinite(vals)
            best_fuv[take] = vals[take]
            best_fuv_err[take] = errs[take]
            best_fuv_band[take] = c

        uvit_df["best_fuv_mag"] = np.round(best_fuv, 4)
        uvit_df["best_fuv_err"] = np.round(best_fuv_err, 4)
        uvit_df["best_fuv_band"] = best_fuv_band

        if col_map["nuv_mag_cols"]:
            nuv_mags = uvit_df[col_map["nuv_mag_cols"]].apply(pd.to_numeric, errors="coerce")
            best_nuv = np.full(len(uvit_df), np.nan, dtype=float)
            best_nuv_band = np.full(len(uvit_df), "", dtype=object)
            for c in col_map["nuv_mag_cols"]:
                vals = nuv_mags[c].to_numpy(dtype=float)
                take = np.isnan(best_nuv) & np.isfinite(vals)
                best_nuv[take] = vals[take]
                best_nuv_band[take] = c
            uvit_df["best_nuv_mag"] = np.round(best_nuv, 4)
            uvit_df["best_nuv_band"] = best_nuv_band
        else:
            uvit_df["best_nuv_mag"] = np.nan
            uvit_df["best_nuv_band"] = ""

        uvit_df["uvit_ra"] = pd.to_numeric(uvit_df[col_map["ra"]], errors="coerce")
        uvit_df["uvit_dec"] = pd.to_numeric(uvit_df[col_map["dec"]], errors="coerce")
        uvit_df = uvit_df[uvit_df["uvit_ra"].notna() & uvit_df["uvit_dec"].notna() & uvit_df["best_fuv_mag"].notna()].reset_index(drop=True)
        uvit_df.to_csv(cache_file, index=False, compression="gzip")
        print(f"[CACHE] Saved {len(uvit_df)} UVIT DR1 FUV sources to {cache_file}")

    fields = cluster_uvit_fields(uvit_df, "uvit_ra", "uvit_dec", col_map["field"])
    fuv_bands_used = sorted(uvit_df["best_fuv_band"].dropna().astype(str).unique().tolist())
    nuv_bands_used = sorted([b for b in uvit_df["best_nuv_band"].dropna().astype(str).unique().tolist() if b])
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "uvit_table": UVIT_TABLE,
        "total_fuv_sources": int(len(uvit_df)),
        "total_fields_clustered": int(len(fields)),
        "fuv_bands_used": fuv_bands_used,
        "nuv_bands_used": nuv_bands_used,
        "fuv_mag_median": round(float(uvit_df["best_fuv_mag"].median()), 3),
        "fields": fields,
    }
    out_path = OUT_DIR / "01_uvit_fields.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Step 1 complete: {len(uvit_df)} AstroSat UVIT FUV sources clustered into {len(fields)} fields -> {out_path}")


if __name__ == "__main__":
    main()
