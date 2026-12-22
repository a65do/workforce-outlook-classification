@echo off
setlocal
set "MPLBACKEND=Agg"
cd /d "%~dp0"
if not exist "src\train.py" goto notextracted
if exist "venv\Scripts\python.exe" goto install

echo [1/4] Looking for Python 3.12, 3.13 or 3.14 (64-bit)...
set "PY="
call :try py -3.12
if not defined PY call :try py -3.13
if not defined PY call :try py -3.14
if not defined PY call :try python
if not defined PY goto nopython
echo Using: %PY%
%PY% -m venv venv
if errorlevel 1 goto failed

:install
echo [2/4] Installing libraries (needs internet, slow only the first time)...
"venv\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary :all: -r requirements.txt
if errorlevel 1 goto failed

if not exist "figures" mkdir figures
if not exist "models" mkdir models

echo [3/4] Running src\explore.py...
"venv\Scripts\python.exe" src\explore.py
if errorlevel 1 goto failed

echo [4/4] Running src\train.py (a minute or a few)...
"venv\Scripts\python.exe" src\train.py
if errorlevel 1 goto failed

echo.
echo FINISHED. See metrics.json and the figures and models folders.
pause
exit /b 0

:try
%* -c "import sys,os; sys.exit(0 if (3,12)<=sys.version_info[:2]<=(3,14) and sys.maxsize>2**32 and os.path.exists(os.path.join(sys.base_prefix,'python.exe')) and 'GCC' not in sys.version else 1)" >nul 2>nul
if not errorlevel 1 set "PY=%*"
exit /b 0

:nopython
echo.
echo No suitable Python found. Install 64-bit Python 3.12 or newer from
echo https://www.python.org/downloads/  and tick "Add python.exe to PATH".
echo Then double-click this file again.
pause
exit /b 1

:notextracted
echo Extract the whole zip first, then run this file from the extracted folder.
pause
exit /b 1

:failed
echo.
echo Something failed. Read the error text above.
pause
exit /b 1
