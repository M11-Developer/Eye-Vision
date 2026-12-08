@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (py -3.11 bootstrap.py --install-only & goto :finish)
    py -3 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (py -3 bootstrap.py --install-only & goto :finish)
)
where python >nul 2>&1
if not errorlevel 1 (
    python -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (python bootstrap.py --install-only & goto :finish)
)
where python3 >nul 2>&1
if not errorlevel 1 (
    python3 -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1
    if not errorlevel 1 (python3 bootstrap.py --install-only & goto :finish)
)
echo Could not start Python. Check `py -0p` and `py -3.11 --version`.
pause
exit /b 1
:finish
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" pause
exit /b %APP_EXIT%
