---
name: egzersiz-egitim-pipeline
description: >-
  End-to-end dataset feature extraction, quality curation, and GPU 5-Fold PyTorch
  training workflow for kas_analiz_projesi. Use when adding new exercise videos or
  classes, re-extracting pose features with YOLOv11s+MediaPipe, auditing dataset
  quality, retraining Model A (22-class exercise classifier) or Model B (form
  classifier), or comparing model metrics before and after training.
---

# Egzersiz Eğitim ve Kalite Ayıklama Pipeline'ı

Bu skill, `kas_analiz_projesi` içinde yeni video/sınıf eklendiğinde veya poz çıkarım mantığı güncellendiğinde **özellik çıkarımı -> kalite ayıklama -> GPU 5-Fold eğitim -> regresyon doğrulaması** adımlarını hatasız ve tekrarlanabilir şekilde yürütmek için kullanılır.

> **Ortam Notu (Windows PowerShell 5.1):** Komutları her zaman proje kökündeki `.\venv\Scripts\python.exe` ile çalıştır. PowerShell 5.1'de `&&` kullanma; `;` ile ayır ve `$LASTEXITCODE` kontrol et.

---

## Adım 0: Ön Kontrol ve Baseline Kaydı

Eğitime başlamadan önce GPU durumunu, model ağırlıklarını ve mevcut metrikleri doğrula:

```powershell
.\venv\Scripts\python.exe -c "import torch, json; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); m=json.load(open('model_egitim_metrikleri.json', encoding='utf-8')); print('Version:', m['meta']['version'], 'TotalVideos:', m['meta']['total_videos'])"
```

Kontrol listesi:
- `CUDA: True` (NVIDIA RTX 3050 Ti Laptop GPU — 4 GB VRAM) görünmeli.
- `yolo11s-pose.pt` ve `pose_landmarker_full.task` proje kökünde olmalı.
- Mevcut `model_egitim_metrikleri.json` içindeki baseline skorları (OOF Val Acc/F1, Held-Out Top-1/Top-2/Top-3, Model B Acc/F1) not et.
- `antrenman_analiz.db` içinde yalnızca temiz veriler olduğundan emin ol (GUI'de açılan rastgele test videoları veritabanına kaydedilmemeli).

---

## Adım 1: Poz ve 32 Öznitelik Çıkarımı (`toplu_egitim_hazirla.py`)

Ham videolardan `YOLOv11s-Pose + MediaPipe` hibrit füzyon ile `.npz` öznitelik önbelleği (`dataset_cache_v6/`) üretir.

- **Önemli (4 GB VRAM Kuralı):** GPU üzerinde çalışırken `--workers 1` kullan; çoklu süreç (multiprocessing) RTX 3050 Ti'da VRAM taşmasına (OOM) yol açabilir.
- **Önce duman testi (isteğe bağlı, yeni veri seti geldiğinde):**
  ```powershell
  .\venv\Scripts\python.exe toplu_egitim_hazirla.py --dataset-dir "<DATASET_KLASORU>" --engine HYBRID --workers 1 --max-videos 5
  ```
- **Tam çıkarım (yeni videoları ekler, mevcut `.npz` dosyalarını atlar):**
  ```powershell
  .\venv\Scripts\python.exe toplu_egitim_hazirla.py --dataset-dir "<DATASET_KLASORU>" --engine HYBRID --workers 1
  ```
- **Belirli sınıfları veya resmi test setini zorla yeniden çıkarma** (ör. poz çıkarım kodu güncellendiyse):
  ```powershell
  .\venv\Scripts\python.exe toplu_egitim_hazirla.py --dataset-dir "<DATASET_KLASORU>" --engine HYBRID --workers 1 --reextract-folders "bench press,decline bench press,incline bench press,push-up,plank,hip thrust,leg raises" --reextract-test
  ```

Doğrulama: Çıktıda `skip=0` veya beklenmeyen hata olmadığını, hedef klasörlerdeki `.npz` dosyalarının güncellendiğini kontrol et.

---

## Adım 2: Veri Seti Kalite Denetimi ve Ayıklama (`veri_seti_ayikla.py`)

Ham videoları silmeden (non-destructive) kalite filtresi uygular ve `dataset_cache_v6/quality_manifest.json` dosyasını üretir.

```powershell
.\venv\Scripts\python.exe veri_seti_ayikla.py --cache-dir dataset_cache_v6 --dataset-root "<DATASET_KLASORU>"
```

Gerekirse eşikler parametrelerle ayarlanabilir (`--min-res`, `--min-frames`, `--min-duration`, `--min-pose-ratio`, `--max-jitter`, `--min-per-class`).

Doğrulama:
- `dataset_cache_v6/quality_manifest.json` oluştuğunu kontrol et.
- Reddedilen (`rejected`) klip sayısını ve nedenlerini (`low_pose_ratio`, `high_jitter`, `too_short`, `low_res`) incele. Hiçbir sınıfın `--min-per-class` tabanının altına düşmediğini doğrula.

---

## Adım 3: Dry-Run ve Veri Sızıntısı (Leakage) Kontrolü

Eğitimi başlatmadan önce **mutlaka** `--dry-run` çalıştır:

```powershell
.\venv\Scripts\python.exe egitim_ve_degerlendirme.py --dry-run
```

Doğrulama:
- `quality_manifest.json` filtresinin aktif olduğunu (devre dışı bırakmak için yalnızca bilinçli durumlarda `--no-quality-filter` kullanılır),
- Eğitim ve Held-Out test setleri arasında video çakışması olmadığını,
- Sınıf dağılımının dengeli olduğunu ve toplam video/pencere sayılarının beklentiyle örtüştüğünü kontrol et.

---

## Adım 4: GPU 5-Fold Ensemble Eğitimi (`egitim_ve_degerlendirme.py`)

Model A (22 sınıf egzersiz sınıflandırıcı, 5-Fold Stratified Ensemble) ve Model B (biyomekanik form sınıflandırıcı) eğitimini başlat:

```powershell
.\venv\Scripts\python.exe egitim_ve_degerlendirme.py --folds 5 --epochs-a 80 --epochs-b 60
```

- RTX 3050 Ti GPU üzerinde yaklaşık **15 dakika** sürer (~900 sn).
- Arka planda çalıştırırken uzun zaman aşımı (`NotificationTimeoutSeconds`) kullan; döngüyle polling yapma.
- Çıktılar proje köküne yazılır:
  - `egzersiz_siniflandirma_modeli.pt`
  - `model_egitim_metrikleri.json`
  - Eğitim ve Confusion Matrix `.png` grafikleri

---

## Adım 5: Metrik Karşılaştırması ve Regresyon Doğrulaması

1. **Baseline vs Yeni Metrikleri Karşılaştır:**
   `model_egitim_metrikleri.json` içinden şu metrikleri eski değerlerle yan yana raporla:
   - OOF Val Accuracy & Macro F1
   - Held-Out Test Window Accuracy & Macro F1
   - Held-Out Video Top-1 / Top-2 / Top-3 Accuracy (Kaggle Official Test + Kullanıcı Testi ayrı ayrı)
   - Model B Form Val Accuracy & Macro F1

2. **Canlı Çıkarım (Inference) Regresyon Testi:**
   `downloads/VID20261012132043.mp4` (Pec Deck / Machine Chest Fly) ve `downloads/VID20261026140133.mp4` (Cable Triceps Pushdown) üzerinde `PoseAndKinematicPipeline` çalıştırarak sınıf, tekrar sayısı ve form skorunun tutarlı olduğunu doğrula.

3. **Git Hijyeni Kontrolü:**
   - `git status` çıktısında `yolo11s-pose.pt`, `dataset_cache_v6/` ve `downloads/*.mp4` dosyalarının takip edilmediğini (`.gitignore` kapsamında kaldığını) kontrol et.
   - `antrenman_analiz.db` dosyasının testler sırasında kirlenmediğini doğrula; kirlendiyse commit öncesi `git checkout -- antrenman_analiz.db` ile temiz haline döndür.
