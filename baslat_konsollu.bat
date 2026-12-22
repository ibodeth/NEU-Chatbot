@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Sesli Asistan - konsollu
if not exist ".venv\Scripts\python.exe" (
  echo Once kurulum.bat dosyasini calistirin.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" app.py
echo.
echo Uygulama kapandi. Hata olduysa yukarida ve veri\hata.log dosyasinda gorunur.
pause
