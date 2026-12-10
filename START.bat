@echo off
setlocal
cd /d "%~dp0"
title Robot Arm Teleoperation
echo ==============================================
echo   Robot Arm Teleoperation (MuJoCo + webcam)
echo ==============================================

rem ---- 1. find a suitable Python (3.9 - 3.12; MediaPipe has no wheels for 3.13+) ----
set "PY="
for %%V in (3.12 3.11 3.10 3.9) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo ERROR: no Python 3.9-3.12 found.  Install Python 3.12 from https://www.python.org/downloads/
    echo        ^(tick "Add python.exe to PATH"^), then run START.bat again.
    pause
    exit /b 1
)
echo Using: %PY%

rem ---- 2/3. check MuJoCo + install only what is missing ----
%PY% check_deps.py
if errorlevel 1 (
    echo.
    echo Dependency check failed - see the messages above.
    pause
    exit /b 1
)

rem ---- 4. launch ----
echo.
echo Starting... allow camera access if Windows asks.
%PY% robot_arm_teleop.py %*
if errorlevel 1 (
    echo.
    echo The application exited with an error.
    pause
)
endlocal
