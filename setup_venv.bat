@echo off
chcp 65001 > nul
title NTIMeter - install dependencies
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create venv. Is Python installed and on PATH?
        pause
        exit /b 1
    )
)

echo.
echo Installing packages from requirements.txt into .venv ...
echo Close other Python processes if you see "file is in use" errors.
echo.

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo Install failed. Try again after closing IDEs / other terminals using this folder.
    pause
    exit /b 1
)

echo.
echo Done. You can run start.bat now.
pause
