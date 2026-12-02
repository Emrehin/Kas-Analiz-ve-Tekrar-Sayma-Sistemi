@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Kas Analiz ve Tekrar Sayma Sistemi v6.0 - Emre Durak (232511049)

if exist "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" "%~dp0kas_analiz_arayuzu.py"
) else if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" "%~dp0kas_analiz_arayuzu.py"
) else (
    python "%~dp0kas_analiz_arayuzu.py"
)
if errorlevel 1 pause
