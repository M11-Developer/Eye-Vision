@echo off
setlocal
cd /d "%~dp0"

REM EYE launcher. bootstrap.py checks Python, installs the two packages it needs, then opens the app.
REM There is nothing to download and no AI model: the program works fully offline.
REM   run.bat                    normal start
REM   run.bat --easy / --full    choose the edition

REM Prefer the Python 3.11 installation selected by the Windows Python Launcher.
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (
        py -3.11 bootstrap.py %*
        goto :finish
    )
    py -3 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (
        py -3 bootstrap.py %*
        goto :finish
    )
)

REM Fallback for systems without the Python Launcher.
where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (
        python bootstrap.py %*
        goto :finish
    )
)
where python3 >nul 2>&1
if not errorlevel 1 (
    python3 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (
        python3 bootstrap.py %*
        goto :finish
    )
)

echo.
echo [EYE] A supported Python interpreter could not be started.
echo You already have a Python Launcher? Open CMD and run: py -0p
echo Then verify the exact interpreter with: py -3.11 --version
echo This is a launcher/path detection problem, not proof that Python is absent.
echo.
pause
exit /b 1

:finish
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" (
    echo.
    echo EYE exited with code %APP_EXIT%. Read the error above.
    pause
)
exit /b %APP_EXIT%
