@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
echo El takibi paketleri yukleniyor...
pip install mediapipe opencv-python
if errorlevel 1 (
    echo HATA: kurulum basarisiz. Ekran goruntusunu Claude a gonder.
    pause
    exit /b 1
)
pip freeze > requirements.txt
echo.
echo TAMAM - artik calistir_el_kontrol.bat ile baslatabilirsin.
pause
