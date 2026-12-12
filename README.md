# Far-UV Search for White Dwarf Companions in Gaia DR4 Binaries Using AstroSat/UVIT DR1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25131897.svg)](https://doi.org/10.5281/zenodo.25131897)

This repository contains the reproducible Python pipeline and vetted tables for a Far-Ultraviolet (FUV) search for hidden hot white dwarf (WD) companions in binary orbits from **ESA Gaia DR4** (`gaiadr4.nss_two_body_orbit`), using **ISRO's AstroSat/UVIT DR1** catalog (`J/ApJS/275/34/uvit_dr1`; Piridi et al. 2024, ApJS, 275, 34).

## Overview of Results

1. **UVIT DR1 FUV Catalog:** From 420,363 filter detections in `J/ApJS/275/34/uvit_dr1`, merging repeated filter detections within `1.5"` gives **70,244** unique FUV sources across **250** pointed UVIT fields.
2. **Gaia DR4 Overlap:** Querying `gaiadr4.nss_two_body_orbit` joined with `gaiadr4.gaia_source` inside those 250 footprints returns **5,112** unique Gaia DR4 binary orbits.
3. **Epoch-Propagated Matching:** Shifting Gaia DR4 coordinates from `J2017.5` to `J2017.0` using DR4 proper motions gives **693** matches within `2.0"` (**685** within `1.5"`, median offset `0.281"`).
4. **Initial Cool-Star FUV Candidates:** Requiring `BP - RP >= 0.72` and an FUV excess of `>= 3.0 mag` above a main-sequence limit selects **49** initial candidates.
5. **Selection Checks & Classification:** Checking `gaiadr4.ap_xp` temperatures and dust values, Gaia DR4 `10"` neighbors, SIMBAD/Gaia DR3/WD catalogs, GALEX AIS, X-ray catalogs (Swift 2SXPS, eROSITA eRASS1, ROSAT 2RXS), and two-star SED fits removes 37 dust-reddened hot stars and 1 nearby neighbor blend. The remaining 11 systems include **2 known WD binaries** (`PN LoTr 5` and `M67 S1040`), **5 main candidates**, and **4 secondary flagged candidates**.

## Main Candidates (5 Systems)

| Gaia DR4 `source_id` | R.A. (deg) | Decl. (deg) | Period (d) | $M_{2,\mathrm{dark}}$ ($M_\odot$) | $T_{\mathrm{WD}}$ (K) | GALEX Match | Orbit Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `2814762896822299520` | 346.1938 | +12.3811 | 1975.6 | 0.52 | 61525 | Yes | New DR4 |
| `141673898602261888` | 41.0740 | +37.2154 | 1808.3 | 0.58 | 43084 | Yes | New DR4 |
| `86672753566567296` | 38.0665 | +20.4004 | 1131.7 | 0.60 | 32580 | Yes | New DR4 |
| `1945018309851885952` | 356.8570 | +51.7922 | 1086.6 | 0.59 | 49939 | No (UVIT only) | New DR4 |
| `2607089781972142592` | 346.2573 | -8.7922 | 659.2 | 0.43 | 25315 | Yes | DR3+DR4 (Shahaf+ 2023) |

*Note:* Four of the five main candidates have newly reported Gaia DR4 orbits and are absent from Gaia DR3 NSS, Shahaf et al. (2023), and Gentile Fusillo et al. (2021). One (`2607089781972142592`, TYC 5820-866-1) provides direct AstroSat FUV confirmation for a Shahaf et al. (2023) DR3 astrometric candidate. Target `2814762896822299520` also matches the soft X-ray source `2SXPS J230446.4+122255`.

## Repository Contents

### Python Scripts (`src/`)
- `src/tap_utils.py`: Shared TAP and VizieR ASU-TSV query helpers with mirror failover and async support.
- `src/01_inspect_and_fetch_uvit_dr1.py`: Inspects live VizieR columns for `J/ApJS/275/34/uvit_dr1`, downloads all UVIT DR1 FUV sources, merges repeated filters within `1.5"`, and groups fields.
- `src/02_fetch_gaia_dr4_nss_in_uvit_fields.py`: Inspects `gaiadr4.nss_two_body_orbit` and `gaiadr4.gaia_source` and downloads all DR4 two-body orbits inside the UVIT fields in resumable batches.
- `src/03_crossmatch_and_fuv_excess.py`: Propagates Gaia DR4 coordinates to `J2017.0`, cross-matches to UVIT DR1 within `2.0"`, computes AMRF dark companion masses, and calculates FUV excess.
- `src/04_rigorous_falsification_vetting.py`: Runs dust-reddened hot-star (`gaiadr4.ap_xp`), Gaia `10"` neighbor, SIMBAD, GALEX AIS, and X-ray checks on all 49 initial candidates.
- `src/05_sed_and_publication_plots.py`: Downloads 2MASS and AllWISE photometry, fits dereddened two-component blackbody SEDs, and saves summary figures and individual SED plots.
- `src/07_novelty_and_dr3_check.py`: Checks priority systems against `gaiadr3.nss_two_body_orbit`, Gentile Fusillo et al. (2021), Shahaf et al. (2023), SIMBAD aliases, and Swift `2SXPS` X-ray parameters.
- `src/06_generate_zenodo_and_dashboard.py`: Generates `outputs/ZENODO_DATASET_README.md` and `outputs/discovery_dashboard.html`.

### Output Files (`outputs/`)
- `01_uvit_fields.json`, `01_uvit_schema.json`: UVIT DR1 schema and clustered field list.
- `02_gaia_dr4_schema.json`, `02_gaia_fetch_summary.json`: Gaia DR4 schema and orbit counts.
- `03_all_uvit_gaia_matches.csv`, `03_fuv_excess_candidates.csv`, `03_match_summary.json`: Full cross-match table and initial 49 candidates.
- `04_ap_xp_schema.json`, `04_vetted_candidates.csv`, `04_vetting_summary.json`: Selection check results for all 49 candidates.
- `05_sed_fits.csv`: Two-component SED fit parameters (`T1`, `R1`, `T_WD`, `R_WD`, `r_wd_fixed`) for the 11 priority systems.
- `07_novelty_audit.csv`, `07_novelty_summary.json`: Gaia DR3 NSS, WD catalog, SIMBAD alias, and Swift `2SXPS` audit results.
- `plots/`: Summary figures (`fig1_fuv_cmd_discovery.png`, `fig2_amrf_mass_period.png`).
- `seds/`: Individual multi-wavelength SED plots (`sed_<source_id>.png`).
- `discovery_dashboard.html`: Local browser viewer for all 11 priority systems and their SED plots.
- `ZENODO_DATASET_README.md`: Dataset description for Zenodo archiving.

## Setup and Run (Windows)

1. Run `setup_env.bat` (creates `.venv` and installs packages from `requirements.txt`).
2. Run the pipeline scripts in order:
   ```cmd
   .\.venv\Scripts\python.exe src\01_inspect_and_fetch_uvit_dr1.py
   .\.venv\Scripts\python.exe src\02_fetch_gaia_dr4_nss_in_uvit_fields.py
   .\.venv\Scripts\python.exe src\03_crossmatch_and_fuv_excess.py
   .\.venv\Scripts\python.exe src\04_rigorous_falsification_vetting.py
   .\.venv\Scripts\python.exe src\05_sed_and_publication_plots.py
   .\.venv\Scripts\python.exe src\07_novelty_and_dr3_check.py
   .\.venv\Scripts\python.exe src\06_generate_zenodo_and_dashboard.py
   ```

All data queries use public archives (VizieR, ESA Gaia TAP, and SIMBAD) and require no user accounts or passwords.

## Acknowledgments

- This work makes use of data from the **AstroSat** mission of the **Indian Space Research Organisation (ISRO)**, archived at the Indian Space Science Data Centre (ISSDC), via the **UVIT DR1** source catalog (Piridi et al. 2024, ApJS, 275, 34).
- This work makes use of data from the **European Space Agency (ESA)** mission **Gaia** (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).
- This research makes use of the **VizieR** catalog access tool and the **SIMBAD** database, operated at CDS, Strasbourg, France.
