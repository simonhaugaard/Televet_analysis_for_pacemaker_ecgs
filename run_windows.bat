@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo First-time setup: creating the Python environment...
  py -3 -m venv .venv
  if errorlevel 1 goto :setup_error
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto :setup_error
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :setup_error
)

echo Starting Televet RR screening in your browser...
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof

:setup_error
echo.
echo Setup failed. Python 3 may be missing or software installation may be blocked by KU policy.
echo Contact the project owner or KU IT and show them this message.
pause
exit /b 1

