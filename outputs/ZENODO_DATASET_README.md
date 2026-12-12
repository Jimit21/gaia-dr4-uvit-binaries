# Zenodo Dataset: Far-UV Search for White Dwarf Companions in Gaia DR4 Binaries Using AstroSat/UVIT DR1

- **Title:** Far-UV Search for White Dwarf Companions in Gaia DR4 Binaries Using AstroSat/UVIT DR1
- **Author:** Jimit Rajeshkumar Pandya (Independent Researcher, Ahmedabad, Gujarat, India)
- **License:** CC-BY-4.0 (code: MIT)

## Summary
This archive holds the data tables, two-component SED fit results, and plots from cross-matching **ISRO AstroSat/UVIT DR1** (`J/ApJS/275/34/uvit_dr1`; 70,244 unique FUV sources across 250 fields) with **ESA Gaia DR4** two-body binary orbits (`gaiadr4.nss_two_body_orbit`; 5,112 orbits inside those fields). After epoch propagation (`J2017.5` to `J2017.0`), matching within `2.0"`, dust and neighbor checks, and SED fitting, 11 systems remain: 2 known white dwarf binaries (`PN LoTr 5` and `M67 S1040`), 5 main candidates (4 with newly reported Gaia DR4 orbits and 1 confirming a Shahaf et al. 2023 DR3 candidate), and 4 secondary flagged candidates.

## Files Included
- `03_all_uvit_gaia_matches.csv`: All 693 epoch-propagated UVIT FUV and Gaia DR4 binary matches within `2.0"`.
- `04_vetted_candidates.csv`: Selection check results for all 49 initial cool-star FUV-excess candidates.
- `05_sed_fits.csv`: Dereddened two-component blackbody SED parameters (`T1`, `R1`, `T_WD`, `R_WD`, `r_wd_fixed`) for the 11 selected systems.
- `07_novelty_audit.csv`: Cross-checks against `gaiadr3.nss_two_body_orbit`, Gentile Fusillo et al. (2021), Shahaf et al. (2023), SIMBAD aliases, and Swift `2SXPS`.
- `plots/`: Summary figures (`fig1_fuv_cmd_discovery.png` and `fig2_amrf_mass_period.png`).
- `seds/`: Individual multi-wavelength SED plots (`sed_<source_id>.png`).
