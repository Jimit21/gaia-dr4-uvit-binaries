"""
Shared IVOA TAP query helpers with automatic mirror failover, explicit MAXREC,
retries with exponential backoff, TAP /async fallback for large queries, and
live TAP_SCHEMA inspection. Zero login required.
"""

import io
import time
import xml.etree.ElementTree as ET
from typing import Iterable

import pandas as pd
import requests

VIZIER_TAP_ENDPOINTS = [
    "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
]

VIZIER_ASU_ENDPOINTS = [
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
]

GAIA_TAP_ENDPOINTS = [
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.aip.de/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
]

SIMBAD_TAP_ENDPOINTS = [
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
]

DEFAULT_HEADERS = {
    "User-Agent": "ISRO-AstroSat-UVIT-GaiaDR4-Audit/1.0 (Open Science Python Pipeline)"
}


def run_tap_csv(
    adql: str,
    endpoints: Iterable[str],
    timeout: int = 120,
    max_retries_per_endpoint: int = 3,
    maxrec: int | None = 100000,
    extra_params: dict | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Execute a synchronous ADQL TAP query returning a pandas DataFrame (FORMAT=csv),
    automatically retrying transient errors and failing over across mirror endpoints.
    """
    last_err = None
    for url in endpoints:
        for attempt in range(1, max_retries_per_endpoint + 1):
            try:
                payload = {
                    "REQUEST": "doQuery",
                    "LANG": "ADQL",
                    "FORMAT": "csv",
                    "QUERY": adql,
                }
                if maxrec is not None:
                    payload["MAXREC"] = str(maxrec)
                if extra_params:
                    payload.update(extra_params)

                resp = requests.post(
                    url,
                    data=payload,
                    headers=DEFAULT_HEADERS,
                    timeout=timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(20, 2 ** attempt)
                    print(f"[TAP-RETRY] {url} returned HTTP {resp.status_code}; sleeping {wait}s (attempt {attempt})...")
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:300]}")
                    continue

                if resp.status_code != 200:
                    last_err = RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:400]}")
                    break

                text = resp.text.strip()
                if not text:
                    return pd.DataFrame(), url
                if text.startswith("<?xml") or text.startswith("<VOTABLE") or 'name="QUERY_STATUS" value="ERROR"' in text:
                    last_err = RuntimeError(f"TAP XML error from {url}: {text[:450]}")
                    break

                df = pd.read_csv(io.StringIO(text), low_memory=False)
                return df, url
            except Exception as exc:
                last_err = exc
                wait = min(15, 2 ** attempt)
                print(f"[TAP-WARN] {url} attempt {attempt} failed: {exc}; retrying in {wait}s...")
                time.sleep(wait)
    raise RuntimeError(f"All TAP endpoints failed. Last error: {last_err}")


def run_tap_async_csv(
    adql: str,
    sync_endpoints: Iterable[str],
    poll_timeout_s: int = 240,
) -> tuple[pd.DataFrame, str]:
    """
    Execute an asynchronous IVOA TAP job (/async) to bypass synchronous row limits
    (such as ESA Gaia TAP's 2,000-row /sync cap) whenever a single dense field hits >= 1,900 rows.
    """
    last_err = None
    for sync_url in sync_endpoints:
        async_url = sync_url.replace("/sync", "/async")
        try:
            payload = {
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "PHASE": "RUN",
                "QUERY": adql,
            }
            resp = requests.post(
                async_url,
                data=payload,
                headers=DEFAULT_HEADERS,
                timeout=60,
                allow_redirects=False,
            )
            if resp.status_code in (301, 302, 303, 307, 308) and "Location" in resp.headers:
                job_url = resp.headers["Location"]
            elif resp.status_code == 200 and "<uws:jobId" in resp.text:
                root = ET.fromstring(resp.text)
                job_id = None
                for el in root.iter():
                    if el.tag.endswith("jobId") and el.text:
                        job_id = el.text.strip()
                        break
                if not job_id:
                    raise RuntimeError(f"Could not parse UWS jobId from {async_url}")
                job_url = f"{async_url.rstrip('/')}/{job_id}"
            else:
                raise RuntimeError(f"Async submit failed ({resp.status_code}) on {async_url}: {resp.text[:250]}")

            # Ensure job is started if server left it in PENDING
            t0 = time.time()
            while time.time() - t0 < poll_timeout_s:
                ph = requests.get(f"{job_url.rstrip('/')}/phase", headers=DEFAULT_HEADERS, timeout=30).text.strip().upper()
                if ph == "PENDING":
                    requests.post(f"{job_url.rstrip('/')}/phase", data={"PHASE": "RUN"}, headers=DEFAULT_HEADERS, timeout=30)
                elif ph == "COMPLETED":
                    res = requests.get(f"{job_url.rstrip('/')}/results/result", headers=DEFAULT_HEADERS, timeout=180)
                    res.raise_for_status()
                    text = res.text.strip()
                    if not text:
                        return pd.DataFrame(), async_url
                    return pd.read_csv(io.StringIO(text), low_memory=False), async_url
                elif ph in ("ERROR", "ABORTED"):
                    err_txt = requests.get(f"{job_url.rstrip('/')}/error", headers=DEFAULT_HEADERS, timeout=30).text[:300]
                    raise RuntimeError(f"Async job {ph} on {async_url}: {err_txt}")
                time.sleep(2.0)
            raise TimeoutError(f"Async TAP job timed out after {poll_timeout_s}s on {async_url}")
        except Exception as exc:
            last_err = exc
            print(f"[TAP-ASYNC-WARN] {async_url} failed: {exc}")
    raise RuntimeError(f"All async TAP endpoints failed. Last error: {last_err}")


def inspect_table_columns(table_name: str, endpoints: Iterable[str]) -> tuple[pd.DataFrame, str]:
    """Fetch column names, datatypes, units, and descriptions from TAP_SCHEMA.columns."""
    clean_name = table_name.strip('"')
    adql = f"""
    SELECT column_name, datatype, unit, description
    FROM TAP_SCHEMA.columns
    WHERE table_name = '{clean_name}'
    """
    df, used_url = run_tap_csv(adql, endpoints=endpoints, timeout=60, max_retries_per_endpoint=2, maxrec=5000)
    if df.empty and "/" in clean_name:
        adql2 = f"""
        SELECT column_name, datatype, unit, description
        FROM TAP_SCHEMA.columns
        WHERE table_name LIKE '%{clean_name.split('/')[-1]}%'
          AND table_name LIKE '%275/34%'
        """
        df, used_url = run_tap_csv(adql2, endpoints=endpoints, timeout=60, max_retries_per_endpoint=2, maxrec=5000)
    return df, used_url


def run_vizier_cone_tsv(
    catalog: str,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float,
    cols: str,
    max_rows: int = 5,
    timeout: int = 25,
    max_retries: int = 2,
) -> pd.DataFrame:
    """
    Execute a cone search against VizieR via the Harvard CfA ASU-TSV mirror.
    Returns a DataFrame with `_r` (separation in arcsec) and requested columns.
    """
    params = {
        "-source": catalog,
        "-c": f"{ra_deg} {dec_deg}",
        "-c.rs": str(radius_arcsec),
        "-out.add": "_r",
        "-out": cols,
        "-sort": "_r",
        "-out.max": str(max_rows),
    }
    last_err = None
    for url in VIZIER_ASU_ENDPOINTS:
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.get(url, params=params, headers=DEFAULT_HEADERS, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(10, 2 ** attempt))
                    continue
                resp.raise_for_status()
                lines = [l for l in resp.text.splitlines() if l and not l.startswith("#")]
                if len(lines) <= 3:
                    return pd.DataFrame()
                tsv_body = "\n".join([lines[0]] + lines[3:])
                df = pd.read_csv(io.StringIO(tsv_body), sep="\t", low_memory=False)
                for c in df.columns:
                    if df[c].dtype == object:
                        df[c] = df[c].astype(str).str.strip().replace({"": pd.NA, "nan": pd.NA})
                return df
            except Exception as exc:
                last_err = exc
                time.sleep(min(8, 2 ** attempt))
    raise RuntimeError(f"VizieR ASU-TSV cone search failed for {catalog}: {last_err}")
