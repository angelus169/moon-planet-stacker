@echo off
setlocal DisableDelayedExpansion
title Install Moon and planet stacker
set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python 3.10 or newer was not found.
  echo Install it from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)
echo Creating a private Python environment in the .venv folder...
%PY% -m venv "%~dp0.venv" || goto failed
echo Downloading NumPy and OpenCV...
"%~dp0.venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || goto failed
"%~dp0.venv\Scripts\python.exe" -c "import cv2, numpy" || goto failed
echo.
echo Ready. Now drag a video onto "Stack videos.bat".
pause
exit /b 0
:failed
echo.
echo Installation did not finish. See the message above.
pause
exit /b 1
