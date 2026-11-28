@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python ters_kinematik.py
pause
