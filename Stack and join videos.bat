@echo off
setlocal DisableDelayedExpansion
title Moon and planet stacker
set "PYEXE=%LOCALAPPDATA%\siril\venv\Scripts\python.exe"
if not exist "%PYEXE%" (
  echo Python from Siril was not found. Open Siril and run any Python script once, then try again.
  pause
  exit /b 1
)
if "%~1"=="" (
  echo Drag one or more videos from Explorer onto this file.
  pause
  exit /b 1
)
"%PYEXE%" "%~dp0stacker.py" --join %*
echo.
pause
