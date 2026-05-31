@echo off
chcp 65001 > nul
title NTIMeter
echo ============================================================
echo  NTIMeter
echo ============================================================
echo.
echo  Server will be available at: http://127.0.0.1:5000
echo  Press Ctrl+C to stop.
echo.
echo ------------------------------------------------------------

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo Using virtual environment: .venv
    ".venv\Scripts\python.exe" run.py
) else (
    echo Using system Python from PATH
    python run.py
)

echo.
echo ------------------------------------------------------------
echo  Server stopped.
pause
