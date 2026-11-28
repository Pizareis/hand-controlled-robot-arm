@echo off
cd /d "%~dp0"
echo ============================================
echo   Robot Kol Simulasyonu - Kurulum
echo ============================================
echo.
python --version
if errorlevel 1 (
    echo HATA: Python bulunamadi.
    pause
    exit /b 1
)
echo.
echo [1/3] Sanal ortam olusturuluyor...
if not exist venv python -m venv venv
call venv\Scripts\activate.bat
echo.
echo [2/3] Paketler yukleniyor (birkac dakika surebilir)...
python -m pip install --upgrade pip
pip install mujoco numpy matplotlib
if errorlevel 1 (
    echo.
    echo HATA: Paket kurulumu basarisiz. Bu pencerenin ekran goruntusunu Claude'a gonder.
    pause
    exit /b 1
)
pip freeze > requirements.txt
echo.
echo [3/3] Test: 3D pencere acilacak. Kapatinca kurulum biter.
python test_kurulum.py
echo.
echo ============================================
echo   KURULUM TAMAM
echo ============================================
pause
