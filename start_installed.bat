@echo off
setlocal
cd /d "%~dp0"
set "SSCA_HOME=%~dp0"
set "SSCA_PYTHON=%~dp0runtime\python\python.exe"
set "PYTHONPATH=%~dp0algorithm_core"
if exist "%~dp0runtime\python\pythonw.exe" (
  start "" "%~dp0runtime\python\pythonw.exe" "%~dp0desktop_app\ssca_desktop.py"
  exit
) else if exist "%SSCA_PYTHON%" (
  "%SSCA_PYTHON%" "%~dp0desktop_app\ssca_desktop.py"
) else (
  echo Runtime missing: %~dp0runtime\python
  pause
)
