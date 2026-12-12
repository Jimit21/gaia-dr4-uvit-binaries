@echo off
title Setup AstroSat UVIT x Gaia DR4 Search Environment (.venv)
echo ======================================================================
echo  SETTING UP PYTHON VIRTUAL ENVIRONMENT (.venv)
echo  Public Archive Access: VizieR, ESA Gaia TAP, SIMBAD (No Logins Needed)
echo ======================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Existing .venv found.
)

echo [2/4] Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] Installing required Python packages (1-2 minutes)...
".venv\Scripts\python.exe" -m pip install --upgrade -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check internet connection and retry.
    pause
    exit /b 1
)

echo [4/4] Verifying package imports...
".venv\Scripts\python.exe" -c "import requests, numpy, scipy, pandas, astropy, astroquery, matplotlib; print('ALL_IMPORTS_OK')"
if errorlevel 1 (
    echo [ERROR] Import verification failed.
    pause
    exit /b 1
)

echo.
echo ======================================================================
echo  Setup complete. Run the scripts in order:
echo    .\.venv\Scripts\python.exe src\01_inspect_and_fetch_uvit_dr1.py
echo    .\.venv\Scripts\python.exe src\02_fetch_gaia_dr4_nss_in_uvit_fields.py
echo    .\.venv\Scripts\python.exe src\03_crossmatch_and_fuv_excess.py
echo    .\.venv\Scripts\python.exe src\04_rigorous_falsification_vetting.py
echo    .\.venv\Scripts\python.exe src\05_sed_and_publication_plots.py
echo    .\.venv\Scripts\python.exe src\07_novelty_and_dr3_check.py
echo    .\.venv\Scripts\python.exe src\06_generate_zenodo_and_dashboard.py
echo ======================================================================
echo.
pause
