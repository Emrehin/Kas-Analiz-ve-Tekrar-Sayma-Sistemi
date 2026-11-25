# GitHub Yükleme Rehberi

Bu rehber, **Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi** projesini kendi GitHub hesabınıza hatasız ve hızlı biçimde yüklemeniz için hazırlanmıştır.

> **Önemli Not:** Projedeki `.gitignore` dosyası; `venv/`, `__pycache__/`, ham videolar (`downloads/*.mp4`) ve büyük işlenmiş videolar (`islenmis_*.mp4`) gibi GitHub'ın **100 MB dosya sınırına** takılacak veya gereksiz yer kaplayacak dosyaları otomatik olarak hariç tutar. Buna karşın kodlar (`*.py`), `README.md`, `schema_3nf.sql`, `antrenman_analiz.db`, `spor_algilama_zaman_serisi_analizi.png`, `requirements.txt` ve `Baslat.bat` GitHub vitrininiz için eksiksiz yüklenir.

---

## Adım 1: GitHub'da Boş Bir Depo (Repository) Oluşturun

1. [GitHub](https://github.com) hesabınıza giriş yapın ve sağ üstteki **`+` → `New repository`** seçeneğine tıklayın.
2. **Repository name** alanına örneğin `otonom-antrenman-form-analizi` yazın.
3. **Add a README file**, **Add .gitignore** veya **Choose a license** seçeneklerini **işaretlemeyin** (bu dosyalar proje klasörünüzde zaten hazırdır).
4. **Create repository** butonuna basın ve açılan sayfada görünen **`https://github.com/<KULLANICI_ADINIZ>/<REPO_ADINIZ>.git`** adresini kopyalayın.

---

## Adım 2: Projeyi GitHub'a Yükleme (2 Yöntem)

### Yöntem A: Tek Tıklamayla Otomatik Yükleme (`GitHub_Yukle.bat`) — *Önerilen*

1. Proje klasöründeki **`GitHub_Yukle.bat`** dosyasına çift tıklayın.
2. Betik sırasıyla:
   - Git kurulumunu ve kullanıcı bilgilerini (`user.name`, `user.email`) kontrol eder (eksikse sorar).
   - GitHub'da oluşturduğunuz depo adresini (URL) ister.
   - `.gitignore` kurallarına uygun tüm dosyaları `git add .` ile hazırlar ve commit oluşturur.
   - `main` dalı üzerinden `git push -u origin main` komutunu çalıştırarak projeyi GitHub'a gönderir.
3. İlk kez yükleme yapıyorsanız açılan **GitHub Sign In** penceresinden tarayıcı ile giriş yaparak onay verin.

---

### Yöntem B: 3 Komutla Hızlı Manuel Yükleme (Terminal / PowerShell)

Proje klasöründe terminal açıp aşağıdaki 3 komutu sırayla çalıştırabilirsiniz:

```bash
git init && git add . && git commit -m "feat: Otonom antrenman form analizi ve tekrar sayma sistemi (v3.0)"
git branch -M main
git remote add origin https://github.com/<KULLANICI_ADINIZ>/<REPO_ADINIZ>.git && git push -u origin main
```

*(Not: Daha önce `origin` tanımladıysanız 3. komuttaki `git remote add origin ...` yerine `git remote set-url origin https://github.com/...` kullanın.)*

---

## Yüklenen ve Hariç Tutulan Dosyalar Özeti

| Durum | Dosya / Klasör | Açıklama |
|---|---|---|
| **Yüklenir** | `README.md`, `GITHUB_YUKLEME_REHBERI.md` | Akademik proje dokümantasyonu ve vitrin sayfası |
| **Yüklenir** | `kas_analiz_sistemi.py`, `kas_analiz_arayuzu.py`, `plot_analysis_dashboard.py` | Çekirdek analiz motoru, masaüstü GUI ve grafik betiği |
| **Yüklenir** | `schema_3nf.sql`, `antrenman_analiz.db` | 3NF SQLite veritabanı şeması ve 12 videonun kayıtlı veritabanı |
| **Yüklenir** | `spor_algilama_zaman_serisi_analizi.png` | 12 videoya ait zaman serisi ve tepe noktası analiz grafiği |
| **Yüklenir** | `requirements.txt`, `Baslat.bat`, `GitHub_Yukle.bat`, `.gitignore` | Bağımlılıklar ve tek tık başlatma/yükleme araçları |
| **Hariç Tutulur** | `venv/`, `__pycache__/`, `*.py[cod]` | Yerel Python sanal ortamı ve derleme önbelleği |
| **Hariç Tutulur** | `downloads/*.mp4`, `islenmis_*.mp4` | Yüksek boyutlu ham ve render edilmiş MP4 video dosyaları |

---

## Sık Karşılaşılan Durumlar ve Çözümleri

- **`error: failed to push some refs` (Uzak depoda zaten dosya varsa):**  
  GitHub'da repo oluştururken yanlışlıkla `README` eklediyseniz önce uzak dalı birleştirin:
  ```bash
  git pull origin main --allow-unrelated-histories
  git push -u origin main
  ```
- **Kimlik Doğrulama Hatası (`Authentication failed`):**  
  GitHub şifre yerine **Personal Access Token (Classic / Fine-grained)** veya **Git Credential Manager** tarayıcı oturumu ister. `GitHub_Yukle.bat` çalıştığında açılan tarayıcı penceresinden giriş yapmanız yeterlidir.
- **Sonradan Değişiklik Güncelleme:**  
  Kodlarda güncelleme yaptığınızda tekrar `GitHub_Yukle.bat` dosyasını çalıştırabilir veya `git add . && git commit -m "guncelleme" && git push` komutunu kullanabilirsiniz.
