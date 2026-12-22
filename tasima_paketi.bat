@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title Sesli Asistan - Tasima paketi
echo.
echo  ==============================================================
echo    Baska bir bilgisayara tasima paketi
echo  ==============================================================
echo  Program dosyalarini, ses modellerini, llama.cpp'yi ve dil modelini
echo  sectiginiz yere (or. USB bellek) kopyalar.
echo  Kopyalanmayanlar: .venv (bu bilgisayara ozel), kayitlar ve veri
echo  (konusmalariniz, ayarlariniz, asistanin hafizasi).
echo.

if exist "llamacpp\llama-server.exe" goto hedef_sor
echo [UYARI] llama.cpp ve dil modeli henuz chatbot klasorunde degil.
echo         Once kurulum.bat'i calistirin: ikisini de klasore indirir.
echo         Devam ederseniz paket dil modelsiz olur ve yeni bilgisayar
echo         llama.cpp ile modeli internetten indirir, yaklasik 3,5 GB.
choice /c EH /n /m "Yine de devam edilsin mi? [E/H] "
if errorlevel 2 exit /b 1

:hedef_sor
echo.
set "HEDEF="
set /p "HEDEF=Paketin kopyalanacagi yer, or. E:\ ya da D:\yedek : "
if not defined HEDEF goto yer_yok
set "HEDEF=%HEDEF:"=%"
if "%HEDEF:~-1%"=="\" set "HEDEF=%HEDEF:~0,-1%"
if not exist "%HEDEF%\" goto yer_yok
set "PAKET=%HEDEF%\chatbot"

echo.
echo Kopyalaniyor: %PAKET%
echo Paket 8 GB kadar olabilir, birkac dakika surer...
robocopy "%CD%" "%PAKET%" /E /XD .venv veri kayitlar __pycache__ _indirilen _ema_ref /XF *.part *.pyc /NFL /NDL /NJH /NP
if %errorlevel% geq 8 goto kopya_hata

echo.
echo  ==============================================================
echo    Tamam: %PAKET%
echo  ==============================================================
echo  Yeni bilgisayarda:
echo    1. chatbot klasorunu Turkce karakter icermeyen bir yere
echo       kopyalayin, or. C:\chatbot
echo    2. kurulum.bat - bir kez, internet acikken calistirin.
echo       Yalnizca Python paketleri iner, modeller zaten pakette.
echo    3. baslat.bat ile acin.
echo.
pause
exit /b 0

:yer_yok
echo [HATA] Boyle bir surucu ya da klasor bulunamadi: %HEDEF%
pause
exit /b 1

:kopya_hata
echo [HATA] Kopyalama sirasinda hata olustu. Hedefte yeterli bos yer var mi?
pause
exit /b 1
