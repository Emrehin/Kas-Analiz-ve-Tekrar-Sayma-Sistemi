@echo off
chcp 65001 >nul
title Kas Analiz ve Tekrar Sayma Sistemi - Emre Durak (232511049)
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)
python kas_analiz_arayuzu.py
pause
