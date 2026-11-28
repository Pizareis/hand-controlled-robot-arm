@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python el_ile_kontrol.py %*
pause
