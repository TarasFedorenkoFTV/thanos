@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Creating venv with Python 3.12...
    py -3.12 -m venv .venv || (echo Python 3.12 not found. Install it from python.org && pause && exit /b 1)
)
rem Install when requirements.txt changed or the previous install did not finish
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    .venv\Scripts\python.exe -m pip install -q -r requirements.txt || (echo Install failed. Check the internet connection and run again. && pause && exit /b 1)
    copy /y requirements.txt .venv\installed-requirements.txt >nul
)
.venv\Scripts\python.exe thanos.py %*
if errorlevel 1 pause
