@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
title GitHub Otomatik Yukleme Araci - Kas Analiz Projesi

echo ============================================================================
echo   Bilgisayarli Goru ve Zaman Serisi Analizi ile Otonom Antrenman Form
echo   Analizi ve Tekrar Sayma Sistemi - GitHub Otomatik Yukleme Betigi
echo   Hazirlayan: Emre Durak (232511049)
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

:: 4. Uzak depo (origin) kontrolu / tanimlama
for /f "delims=" %%i in ('git remote get-url origin 2^>nul') do set "REMOTE_URL=%%i"
if "%REMOTE_URL%"=="" (
    echo.
    echo [BILGI] GitHub uzerinde olusturdugunuz BOS deponun HTTPS adresini girin.
    echo Ornek: https://github.com/kullanici_adiniz/kas-analiz-sistemi.git
    set /p "REMOTE_URL=GitHub Repo URL: "
    if "!REMOTE_URL!"=="" (
        echo [HATA] Repo URL bos birakilamaz!
        pause
        exit /b 1
    )
    git remote add origin "!REMOTE_URL!"
) else (
    echo [2/5] Mevcut uzak depo adresi: %REMOTE_URL%
    set /p "CHANGE_URL=Farkli bir repo adresine yuklemek ister misiniz? (E/H, varsayilan H): "
    if /i "!CHANGE_URL!"=="E" (
        set /p "NEW_URL=Yeni GitHub Repo URL: "
        if not "!NEW_URL!"=="" (
            git remote set-url origin "!NEW_URL!"
        )
    )
)

:: 5. Dosyalari sahnele (.gitignore otomatik olarak venv ve videolari dislar)
echo.
echo [3/5] Dosyalar .gitignore kurallarina gore hazirlaniyor...
git add .
echo --- Yuklenecek Dosya Ozeti ---
git status --short
echo ------------------------------

:: 6. Commit olustur
echo.
echo [4/5] Commit olusturuluyor...
set /p "COMMIT_MSG=Commit mesaji (Bos birakirsaniz varsayilan mesaj kullanilir): "
if "%COMMIT_MSG%"=="" (
    set "COMMIT_MSG=feat: Otonom antrenman form analizi ve tekrar sayma sistemi (v3.0)"
)

git diff --cached --quiet
if errorlevel 1 (
    git commit -m "%COMMIT_MSG%"
    if errorlevel 1 (
        echo [HATA] Commit olusturulurken bir sorun cikti.
        pause
        exit /b 1
    )
) else (
    echo [BILGI] Yeni degisiklik bulunamadi, mevcut son commit gonderilecek.
)

:: 7. Ana dali main yap ve GitHub'a gonder
git branch -M main
echo.
echo [5/5] GitHub'a yukleniyor (git push -u origin main)...
echo (Ilk yuklemede tarayici veya GitHub Giris penceresi acilabilir.)
git push -u origin main

if errorlevel 1 (
    echo.
    echo [UYARI] Yukleme sirasinda bir hata olustu.
    echo Olasi nedenler:
    echo   1. GitHub reposu bos degilse (README/License ile actiysaniz) once cekmeniz gerekir:
    echo      git pull origin main --allow-unrelated-histories
    echo   2. Kimlik dogrulama (GitHub girisi / Personal Access Token) tamamlanmamis olabilir.
    echo Detayli cozum icin GITHUB_YUKLEME_REHBERI.md dosyasini inceleyin.
) else (
    echo.
    echo [BASARILI] Tum proje dosyalari basariyla GitHub deponuza yuklendi!
)

echo.
pause
