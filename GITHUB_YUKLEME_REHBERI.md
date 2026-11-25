# GitHub Yükleme Rehberi (v3.5)

Bu rehber, **Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi (v3.5)** projesini doğrudan hedef GitHub deponuza (`https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git`) hatasız ve tek tıkla güncellemeniz için hazırlanmıştır.

> **Önemli Not:** Projedeki `.gitignore` dosyası; `venv/`, `__pycache__/`, `.env`, ham videolar (`downloads/*.mp4`) ve büyük işlenmiş videolar (`islenmis_*.mp4`) gibi GitHub'ın **100 MB dosya sınırına** takılacak veya gereksiz yer kaplayacak dosyaları otomatik olarak hariç tutar. Buna karşın kodlar (`*.py`), `README.md`, `schema_3nf.sql`, `videos_rapor.csv`, `angles_zaman_serisi_ornek.csv`, `antrenman_analiz.db`, `spor_algilama_zaman_serisi_analizi.png`, model dosyaları (`yolo11n-pose.pt`, `pose_landmarker_full.task`), `requirements.txt` ve `Baslat.bat` GitHub vitrininiz için eksiksiz yüklenir.

---

## Hedef GitHub Deposu

- **Depo URL:** `https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git`
- **Ana Dal (Branch):** `main`

---

## Projeyi GitHub'a Yükleme / Güncelleme (2 Yöntem)

### Yöntem A: Tek Tıklamayla Otomatik Güncelleme (`GitHub_Yukle.bat`) — *Önerilen*

1. Proje klasöründeki **`GitHub_Yukle.bat`** dosyasına çift tıklayın.
2. Betik URL sormadan doğrudan `https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git` adresini kullanır ve sırasıyla:
   - Git kurulumunu ve kullanıcı bilgilerini (`user.name`, `user.email`) kontrol eder.
   - `origin` uzak deposunu otomatik olarak `https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git` adresine ayarlar.
   - `.gitignore` kurallarına uygun tüm dosyaları `git add .` ile hazırlar ve yeni değişiklik varsa commit oluşturur.
   - `main` dalı üzerinden `git push -u origin main --force` komutunu çalıştırarak mevcut GitHub deposunu en güncel v3.5 sürümüyle günceller.
3. Kimlik doğrulama gerekiyorsa açılan **GitHub Sign In** penceresinden tarayıcı ile giriş yaparak onay verin.

---

### Yöntem B: Hızlı Manuel Güncelleme (Terminal / PowerShell)

Proje klasöründe terminal açıp aşağıdaki komutları sırayla çalıştırabilirsiniz:

```bash
git init
git branch -M main
git remote remove origin 2>nul || true
git remote add origin https://github.com/Emrehin/Kas-Analiz-ve-Tekrar-Sayma-Sistemi.git
git add .
git commit -m "Bitirme Projesi v3.5: Coklu Model (YOLOv11-Pose + MediaPipe), Otonom Ajanlar, 3NF SQLite DB Browser ve Masaustu GUI"
git push -u origin main --force
```

---

## Yüklenen ve Hariç Tutulan Dosyalar Özeti

| Durum | Dosya / Klasör | Açıklama |
|---|---|---|
| **Yüklenir** | `README.md`, `GITHUB_YUKLEME_REHBERI.md` | Akademik proje dokümantasyonu ve vitrin sayfası |
| **Yüklenir** | `kas_analiz_sistemi.py`, `kas_analiz_arayuzu.py`, `plot_analysis_dashboard.py` | Çekirdek analiz motoru, masaüstü GUI ve grafik betiği (v3.5) |
| **Yüklenir** | `schema_3nf.sql`, `videos_rapor.csv`, `angles_zaman_serisi_ornek.csv`, `antrenman_analiz.db` | 3NF SQLite veritabanı şeması, CSV raporları ve 12 videonun kayıtlı veritabanı |
| **Yüklenir** | `spor_algilama_zaman_serisi_analizi.png`, `Ekran görüntüsü *.png` | 12 videoya ait zaman serisi analiz dashboard'u ve arayüz ekran görüntüleri |
| **Yüklenir** | `yolo11n-pose.pt`, `pose_landmarker_full.task` | Çoklu model pose ağırlık dosyaları |
| **Yüklenir** | `requirements.txt`, `Baslat.bat`, `GitHub_Yukle.bat`, `.gitignore` | Bağımlılıklar ve tek tık başlatma/yükleme araçları |
| **Hariç Tutulur** | `venv/`, `__pycache__/`, `*.py[cod]`, `.env` | Yerel Python sanal ortamı, ortam değişkenleri ve derleme önbelleği |
| **Hariç Tutulur** | `downloads/*.mp4`, `islenmis_*.mp4` | Yüksek boyutlu ham ve render edilmiş MP4 video dosyaları |

---

## Sık Karşılaşılan Durumlar ve Çözümleri

- **Kimlik Doğrulama Hatası (`Authentication failed`):**  
  GitHub şifre yerine **Personal Access Token (Classic / Fine-grained)** veya **Git Credential Manager** tarayıcı oturumu ister. `GitHub_Yukle.bat` çalıştığında açılan tarayıcı penceresinden `Emrehin` hesabınızla giriş yapmanız yeterlidir.
- **Sonradan Değişiklik Güncelleme:**  
  Kodlarda güncelleme yaptığınızda tekrar `GitHub_Yukle.bat` dosyasını çalıştırabilir veya `git add . && git commit -m "guncelleme" && git push -u origin main --force` komutunu kullanabilirsiniz.
