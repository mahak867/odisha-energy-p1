@echo off
rem GridCast P1: one click from the challenge data to the submission PDFs.
rem Put the Problem 1 download (zip or CSV files) in the data folder next to this file first.
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Setting up a private Python environment in .venv (first run only^) ...
  %PY% -m venv .venv || goto :fail
)
echo Installing the required packages (first run takes a few minutes^) ...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || goto :fail

".venv\Scripts\python.exe" run_all.py || goto :fail
echo.
echo All done. Your PDFs are in the submission folder.
start "" "submission"
pause
exit /b 0

:fail
echo.
echo Something stopped the run. Scroll up for the message, or send it to Claude.
pause
exit /b 1
