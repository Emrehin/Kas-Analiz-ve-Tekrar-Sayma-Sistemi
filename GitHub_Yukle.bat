@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title GitHub Otomatik Yukleme Araci - Kas Analiz Projesi (v3.5)

set "DEFAULT_REPO_URL=https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git"

echo ============================================================================
echo   Bilgisayarli Goru ve Zaman Serisi Analizi ile Otonom Antrenman Form
echo   Analizi ve Tekrar Sayma Sistemi - GitHub Otomatik Yukleme Betigi (v3.5)
echo   Hazirlayan: Emre Durak (232511049)
echo   Hedef Depo: %DEFAULT_REPO_URL%
echo ============================================================================
echo.

:: 1. Git kurulu mu kontrol et
git --version >nul 2>&1
if errorlevel 1 (
    echo [HATA] Bilgisayarinizda Git bulunamadi!
    echo Lutfen https://git-scm.com/download/win adresinden Git indirip kurun.
    pause
    exit /b 1
)

:: 2. Proje klasorunde git deposu baslatilmamissa baslat
if not exist ".git" (
    echo [1/5] Yerel Git deposu olusturuluyor...
    git init
) else (
    echo [1/5] Mevcut Git deposu algilandi.
)

:: 3. Git kullanici adi ve e-posta kontrolu (commit hatasini onlemek icin)
for /f "delims=" %%i in ('git config user.name 2^>nul') do set "GIT_USER=%%i"
if "%GIT_USER%"=="" (
    set /p "GIT_USER=GitHub Kullanici Adiniz (orn: Emre Durak): "
    git config user.name "!GIT_USER!"
)

for /f "delims=" %%i in ('git config user.email 2^>nul') do set "GIT_EMAIL=%%i"
if "%GIT_EMAIL%"=="" (
    set /p "GIT_EMAIL=GitHub E-posta Adresiniz: "
    git config user.email "!GIT_EMAIL!"
)

:: 4. Uzak depo (origin) otomatik yapilandirma
for /f "delims=" %%i in ('git remote get-url origin 2^>nul') do set "REMOTE_URL=%%i"
if "%REMOTE_URL%"=="" (
    git remote add origin "%DEFAULT_REPO_URL%"
    echo [2/5] Uzak depo otomatik eklendi: %DEFAULT_REPO_URL%
) else (
    if /i not "%REMOTE_URL%"=="%DEFAULT_REPO_URL%" (
        git remote set-url origin "%DEFAULT_REPO_URL%"
        echo [2/5] Uzak depo adresi guncellendi: %DEFAULT_REPO_URL%
    ) else (
        echo [2/5] Mevcut uzak depo dogrulandi: %REMOTE_URL%
    )
)

:: 5. Dosyalari sahnele (.gitignore otomatik olarak venv ve videolari dislar)
echo.
echo [3/5] Dosyalar .gitignore kurallarina gore hazirlaniyor...
git add .
echo --- Yuklenecek Dosya Ozeti ---
git status --short
echo ------------------------------

:: 6. Commit olustur (degisiklik varsa)
echo.
echo [4/5] Commit durumu kontrol ediliyor...
git diff --cached --quiet
if errorlevel 1 (
    set /p "COMMIT_MSG=Commit mesaji (Bos birakirsaniz varsayilan v3.5 mesaji kullanilir): "
    if "!COMMIT_MSG!"=="" (
        set "COMMIT_MSG=Bitirme Projesi v3.5: Coklu Model (YOLOv11-Pose + MediaPipe), Otonom Ajanlar, 3NF SQLite DB Browser ve Masaustu GUI"
    )
    git commit -m "!COMMIT_MSG!"
    if errorlevel 1 (
        echo [HATA] Commit olusturulurken bir sorun cikti.
        pause
        exit /b 1
    )
) else (
    echo [BILGI] Yeni degisiklik bulunamadi, mevcut son commit dogrudan gonderilecek.
)

:: 7. Ana dali main yap ve mevcut GitHub deposunu --force ile guncelle
git branch -M main
echo.
echo [5/5] GitHub deposu guncelleniyor (git push -u origin main --force)...
echo (Ilk yuklemede tarayici veya GitHub Giris penceresi acilabilir.)
git push -u origin main --force

if errorlevel 1 (
    echo.
    echo [UYARI] Yukleme sirasinda bir hata olustu.
    echo Olasi nedenler:
    echo   1. Kimlik dogrulama (GitHub girisi / Personal Access Token) tamamlanmamis olabilir.
    echo   2. Ag veya GitHub erisimi kesilmis olabilir.
    echo Detayli cozum icin GITHUB_YUKLEME_REHBERI.md dosyasini inceleyin.
) else (
    echo.
    echo [BASARILI] Tum proje dosyalari basariyla %DEFAULT_REPO_URL% deposuna yuklendi!
)

echo.
pause
