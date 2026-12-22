@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title Sesli Asistan - Kurulum
echo.
echo  ==============================================================
echo    Yerel Sesli Asistan - tek seferlik kurulum
echo    Internet gerekir. Modeller toplam 6 GB kadar indirilir.
echo  ==============================================================
echo.

if exist ".venv\Scripts\python.exe" goto paketler

echo Uygun Python araniyor: 3.10 veya ustu, 64-bit...
set "PY="
call :python_bul
if not defined PY goto python_yok

:venv_olustur
echo Python bulundu: %PY%
echo Sanal ortam olusturuluyor: .venv
%PY% -m venv .venv
if %errorlevel% neq 0 goto venv_hata
".venv\Scripts\python.exe" -c "import ssl, sqlite3" >nul 2>nul
if %errorlevel% neq 0 goto venv_ssl_hata

:paketler
echo.
echo Paketler kuruluyor, birkac dakika surebilir...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto paket_hata

echo.
".venv\Scripts\python.exe" kurulum.py
echo.
pause
exit /b 0


:python_yok
echo.
echo Uygun bir Python bulunamadi. Bu bilgisayardaki Python surumleri ya eski ya da 32-bit.
echo Gerekli olan: Python 3.10 veya ustu, 64-bit.
echo.
where winget >nul 2>nul
if errorlevel 1 goto python_elle
choice /c EH /n /m "Python 3.12 (64-bit) simdi otomatik kurulsun mu? [E/H] "
if errorlevel 2 goto python_elle
echo.
echo Python 3.12 kuruluyor. Sozlesme onayi sorulursa Y yazip Enter'a basin.
winget install -e --id Python.Python.3.12 --scope user
call :kurulan_python
if defined PY goto venv_olustur
echo Kullanici kurulumu olmadi, normal kurulum deneniyor. Yonetici izni istenebilir.
winget install -e --id Python.Python.3.12
call :kurulan_python
if defined PY goto venv_olustur
goto python_elle

:python_elle
echo.
echo Python'u elle kurun:
echo   1. https://www.python.org/downloads/windows/ adresinden Python 3.12 icin
echo      "Windows installer (64-bit)" dosyasini indirip calistirin.
echo   2. Kurulumun ilk ekraninda "Add python.exe to PATH" kutusunu isaretleyin.
echo   3. Sonra bu dosyayi tekrar calistirin.
pause
exit /b 1

:venv_hata
echo [HATA] Sanal ortam olusturulamadi: %PY%
pause
exit /b 1

:venv_ssl_hata
echo [UYARI] %PY% ile olusturulan ortamda SSL calismiyor, bu Python kullanilamiyor.
rmdir /s /q .venv
set "PY="
goto python_yok

:paket_hata
echo [HATA] Paketler kurulamadi. Internet baglantisini kontrol edip tekrar deneyin.
pause
exit /b 1


rem ---------------------------------------------------------------- yardimcilar
:python_bul
for %%V in (3.12 3.11 3.13 3.10) do if not defined PY call :dene_py %%V
for %%V in (312 311 313 310) do if not defined PY call :dene "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
for %%V in (312 311 313 310) do if not defined PY call :dene "%ProgramFiles%\Python%%V\python.exe"
if not defined PY call :dene python
for %%D in ("%ProgramData%\anaconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3") do if not defined PY call :dene "%%~D\python.exe"
exit /b 0

:kurulan_python
set "PY="
call :dene "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY call :dene "%ProgramFiles%\Python312\python.exe"
if not defined PY call :dene_py 3.12
exit /b 0

:dene
if /i not "%~1"=="python" if not exist "%~1" exit /b 1
"%~1" -c "import sys, ssl; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if %errorlevel% neq 0 exit /b 1
set PY="%~1"
exit /b 0

:dene_py
py -%1 -c "import sys, ssl; sys.exit(0 if sys.maxsize > 2**32 else 1)" >nul 2>nul
if %errorlevel% neq 0 exit /b 1
set "PY=py -%1"
exit /b 0
