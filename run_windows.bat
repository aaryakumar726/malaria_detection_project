@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv
  if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :fail
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto :fail
exit /b 0
:fail
echo Setup failed. Install 64-bit Python 3.12 and see README.md.
pause
exit /b 1
