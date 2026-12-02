@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Kas Analiz Sistemi v6.0 - Yerel Veri Hazirlama ve PyTorch Egitimi (0 Token)

set "PY_EXE=%~dp0venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    ) else (
        set "PY_EXE=python"
    )
)

echo ============================================================================
echo  KAS ANALIZ SISTEMI v6.0 — TAM YEREL EGITIM BORU HATTI (22 EGZERSIZ SINIFI)
echo  Kullanilan Python: %PY_EXE%
echo ============================================================================
echo.
echo [ASAMA 1/2] Kaggle verified_data + official test videolarindan 32-kanalli
echo             eklem/biyomekanik oznitelikler cikariliyor (kaldigi yerden devam eder)...
echo.

"%PY_EXE%" "%~dp0toplu_egitim_hazirla.py" --dataset-dir "C:\Users\Emre Durak\Desktop\spordataset" --engine HYBRID --pose-stride 2 --workers 6
if errorlevel 1 (
    echo.
    echo [HATA] Asama 1 (toplu_egitim_hazirla.py) sirasinda bir hata olustu!
    pause
    exit /b 1
)

echo.
echo [ASAMA 2/2] PyTorch v6.0 (Res1D-CNN + BiGRU + Temporal Attention, 120 Epoch)
echo             egitimi ve 22x22 Confusion Matrix / Epoch grafikleri olusturuluyor...
echo.

"%PY_EXE%" "%~dp0egitim_ve_degerlendirme.py" --epochs-a 65 --epochs-b 60 --folds 3
if errorlevel 1 (
    echo.
    echo [HATA] Asama 2 (egitim_ve_degerlendirme.py) sirasinda bir hata olustu!
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo  TAMAMLANDI! Model agirliklari ve grafikler basariyla guncellendi.
echo  Simdi Baslat.bat ile masaustu programini acabilirsiniz.
echo ============================================================================
pause
