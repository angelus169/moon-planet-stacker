@echo off
setlocal DisableDelayedExpansion
title Moon and planet stacker - join
set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=%LOCALAPPDATA%\siril\venv\Scripts\python.exe"
if not exist "%PYEXE%" (
  echo Please double-click "Install.bat" first. It is needed only once.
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
