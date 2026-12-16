# Aşama 2 Raporu — Model A Değerlendirmesinin Düzeltilmesi (Kaynak Gruplu CV, 5 Tohum, Modeller & Ablasyon)

Bu rapordaki tüm sayılar yalnızca `experiments/asama2/*.csv` ve `scripts/asama2_*.py` betiklerinden deterministik olarak üretilmiştir.

## 1. Klip–Kaynak Eşleştirme ve Resmi Test Örtüşme Denetimi

- **Eğitim Havuzu Kaynak Eşleştirmesi (`clip_to_source.csv` / `unmatched_by_class.csv`):** Toplam **1571** adet 10 saniyelik klibin **1540** adedi (**%98.0**) 64-bit pHash ile ham kaynak videolara doğrudan eşleştirilmiştir (`2` klip kümeleşmiş, `29` klip tekil kalmıştır).
- **Gerçek Bağımsız Kaynak Sayısı:** `1571` klip aslında yalnızca **`854`** benzersiz kaynak videodan kesilmiştir (ör. `plank` sınıfındaki `151` klibin tümü `22`, `decline bench press` `81` klibi `27` ham videodan türetilmiştir). Bu nedenle klip düzeyli CV, katlar arasında kaynak video sızıntısına yol açmaktadır.
- **Resmi Test Kümesi Örtüşmesi (`test_overlap.csv`):** `61` resmi Kaggle test videosunun **8** adedinin (**%13.1**) eğitim klipleri veya ham kaynak videolarla kare düzeyinde örtüştüğü tespit edilmiştir (özellikle `leg extension` sınıfındaki 3/3 test videosu, `chest fly machine` 2 video, `barbell biceps curl_1.mp4`, `pull up_2.mp4`, `tricep pushdown/video22.mp4`).

## 2. Klip Düzeyi CV vs Kaynak Gruplu CV (`StratifiedGroupKFold`) — 6 Model × 5 Tohum

> Birincil ölçüt **video düzeyi doğruluk** ve **video düzeyi Macro F1**'dir (Seed-42 **Wilson %95 güven aralığı** ile). Pencere düzeyi metrikler pencerelerin zaman ekseninde örtüşmesi (`window=60, stride=10 / infer=6`) nedeniyle **ikincil** olarak sunulmuştur. Dış test metrikleri hem tüm 69 video hem de örtüşen 8 videonun çıkarıldığı **temiz 61 video** üzerinden ayrı verilmiştir.

| CV Kurgusu | Model | Tohum | OOF Video Acc (Ort ± SS) | Seed-42 OOF Wilson %95 CI | OOF Video MF1 | Dış Test 69 Video | Temiz Test 61 Video | Seed-42 Clean61 CI95 | İkincil OOF Pencere Acc |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| Klip Düzeyi CV | Random Forest (256-Stat) | 5 | %93.3 ± 0.2 | [91.7, 94.3] | %93.1 | %75.4 ± 0.0 | %72.1 ± 0.0 | [59.8, 81.8] | %91.8 |
| Klip Düzeyi CV | LightGBM (256-Stat) | 5 | %93.3 ± 0.5 | [91.2, 93.8] | %93.0 | %78.3 ± 0.9 | %75.4 ± 1.0 | [65.1, 85.8] | %92.0 |
| Klip Düzeyi CV | Basit 1D-CNN | 5 | %94.1 ± 0.4 | [92.8, 95.2] | %94.2 | %77.1 ± 1.4 | %74.1 ± 1.6 | [63.3, 84.5] | %93.2 |
| Klip Düzeyi CV | 2-Katmanlı BiLSTM | 5 | %94.2 ± 0.4 | [93.2, 95.5] | %94.2 | %78.0 ± 0.6 | %75.1 ± 0.7 | [61.6, 83.2] | %93.5 |
| Klip Düzeyi CV | Biyomekanik ST-GCN (V=8) | 5 | %94.3 ± 0.4 | [93.4, 95.7] | %94.2 | %76.8 ± 0.9 | %73.8 ± 1.0 | [59.8, 81.8] | %93.9 |
| Klip Düzeyi CV | TCN-BiGRU-Attn (Önerilen) | 5 | %94.5 ± 0.5 | [93.5, 95.7] | %94.5 | %78.5 ± 1.9 | %75.7 ± 2.2 | [65.1, 85.8] | %93.2 |
| Kaynak Gruplu CV | Random Forest (256-Stat) | 5 | %85.3 ± 0.5 | [83.3, 86.9] | %85.2 | %75.6 ± 0.6 | %72.5 ± 0.7 | [59.8, 81.8] | %82.5 |
| Kaynak Gruplu CV | LightGBM (256-Stat) | 5 | %86.9 ± 0.1 | [85.0, 88.4] | %86.4 | %80.3 ± 0.7 | %77.7 ± 0.8 | [65.1, 85.8] | %83.5 |
| Kaynak Gruplu CV | Basit 1D-CNN | 5 | %87.5 ± 0.5 | [85.6, 89.0] | %87.5 | %77.7 ± 1.7 | %74.8 ± 2.0 | [59.8, 81.8] | %85.5 |
| Kaynak Gruplu CV | 2-Katmanlı BiLSTM | 5 | %87.9 ± 0.6 | [86.4, 89.7] | %87.9 | %78.8 ± 0.7 | %76.1 ± 0.8 | [63.3, 84.5] | %85.4 |
| Kaynak Gruplu CV | Biyomekanik ST-GCN (V=8) | 5 | %88.4 ± 0.6 | [86.5, 89.7] | %88.1 | %79.1 ± 1.5 | %76.4 ± 1.7 | [61.6, 83.2] | %86.2 |
| Kaynak Gruplu CV | TCN-BiGRU-Attn (Önerilen) | 5 | %87.6 ± 0.6 | [86.0, 89.4] | %87.4 | %78.5 ± 1.4 | %75.7 ± 1.6 | [63.3, 84.5] | %85.4 |

## 3. Ablasyon Çalışması (`StratifiedGroupKFold`, `TCN-BiGRU-Attn`)

| Ablasyon Koşulu | Tohum | Kalite Filtresi | YOLO Füzyonu | Veri Artırma | Salon Eğitimi | OOF Video Acc (Ort ± SS) | Temiz Test 61 Video (Ort ± SS) | Seed-42 Clean61 CI95 |
|---|---:|:---:|:---:|:---:|:---:|---:|---:|---|
| Tam Model (Baseline) | 3 | Açık | Açık | Açık | Açık | %87.2 ± 0.5 | %76.5 ± 1.6 | [63.3, 84.5] |
| Kalite Filtresi Kapalı | 3 | Kapalı | Açık | Açık | Açık | %87.3 ± 0.4 | %77.0 ± 1.3 | [66.9, 87.1] |
| YOLO Füzyonu Kapalı (Yalnız MediaPipe) | 3 | Açık | Kapalı | Açık | Açık | %87.4 ± 0.7 | %74.6 ± 1.4 | [62.2, 83.9] |
| Veri Artırma Kapalı | 3 | Açık | Açık | Kapalı | Açık | %88.4 ± 0.4 | %73.2 ± 0.8 | [61.6, 83.2] |
| Salon Videoları Hariç (Yalnız Kaggle) | 3 | Açık | Açık | Açık | Kapalı | %88.6 ± 0.1 | %78.1 ± 2.8 | [65.1, 85.8] |

## 4. Sınıf Bazlı Kaynak ve Test Video Sayıları (`test_class_counts.csv`)

| ID | Sınıf | Eğitim Klibi (Kalite Sonrası) | Benzersiz Eğitim Kaynağı | Kaggle Test (Tümü) | Kaggle Test (Örtüşmesiz) | Salon Testi | Toplam Test (Tüm 69) | Toplam Test (Temiz 61) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | Bicep Curl | 99 | 63 | 2 | 1 | 0 | 2 | 1 |
| `1` | Bench Press | 75 | 52 | 3 | 3 | 0 | 3 | 3 |
| `2` | Chest Fly | 76 | 40 | 4 | 2 | 1 | 5 | 3 |
| `3` | Deadlift | 68 | 39 | 2 | 2 | 0 | 2 | 2 |
| `4` | Decline Bench | 64 | 25 | 3 | 3 | 0 | 3 | 3 |
| `5` | Hammer Curl | 71 | 38 | 3 | 3 | 1 | 4 | 4 |
| `6` | Hip Thrust | 56 | 27 | 3 | 3 | 0 | 3 | 3 |
| `7` | Incline Press | 65 | 32 | 3 | 3 | 2 | 5 | 5 |
| `8` | Lat Pulldown | 65 | 46 | 3 | 3 | 1 | 4 | 4 |
| `9` | Lateral Raise | 55 | 39 | 2 | 2 | 0 | 2 | 2 |
| `10` | Leg Extension | 58 | 33 | 3 | 0 | 0 | 3 | 0 |
| `11` | Leg Raises | 63 | 35 | 3 | 3 | 0 | 3 | 3 |
| `12` | Plank | 151 | 22 | 2 | 2 | 0 | 2 | 2 |
| `13` | Pull-Up | 59 | 36 | 3 | 2 | 0 | 3 | 2 |
| `14` | Push-Up | 80 | 51 | 2 | 2 | 0 | 2 | 2 |
| `15` | Romanian DL | 55 | 25 | 3 | 3 | 0 | 3 | 3 |
| `16` | Russian Twist | 52 | 25 | 3 | 3 | 0 | 3 | 3 |
| `17` | Shoulder Press | 35 | 27 | 3 | 3 | 1 | 4 | 4 |
| `18` | Squat | 86 | 32 | 3 | 3 | 0 | 3 | 3 |
| `19` | T-Bar / Row | 62 | 42 | 3 | 3 | 1 | 4 | 4 |
| `20` | Tricep Pushdown | 57 | 48 | 2 | 1 | 1 | 3 | 2 |
| `21` | Tricep Dips | 40 | 25 | 3 | 3 | 0 | 3 | 3 |

## 5. Test Disiplini ve Aşama 3 Notu

- Model ve hiperparametre seçimi yalnızca **kaynak gruplu CV (OOF)** doğrulama katlarında yapılmıştır; dış test her deney sonunda bir kez değerlendirilmiştir.
- Mevcut 69 dış test videosu hem daha önceki geliştirme turlarında incelenmiş olması hem de `8` Kaggle test videosunun eğitim kaynaklarıyla örtüşmesi sebebiyle bir ara değerlendirme göstergesidir; nihai bağımsız genelleme testi **Aşama 3** kapsamında toplanacak çok katılımcılı yeni veri setinde yapılacaktır.

## 6. Tekrarlanabilirlik Eşlemesi (`Tablo → Betik → CSV/Grafik`)

| Çıktı / Bölüm | Betik | Dosyalar |
|---|---|---|
| Bölüm 1 (Klip–Kaynak Eşleştirme) | `python scripts/asama2_match_sources.py` | `clip_to_source.csv`, `unmatched_by_class.csv` |
| Bölüm 1 (Test Örtüşme) | `python scripts/asama2_check_test_overlap.py` | `test_overlap.csv` |
| Bölüm 2–4 (CV, 5 Tohum, Modeller, Ablasyon) | `python scripts/asama2_run_benchmarks.py --phase all` | `cv_comparison.csv`, `cv_comparison_summary.csv`, `ablation_results.csv`, `ablation_summary.csv`, `per_video_predictions.csv`, `test_class_counts.csv` |
| 600 DPI Görseller (PNG + PDF) | `python scripts/asama2_plot_results.py` | `cm_oof_grouped_tcn_bigru_600dpi.{png,pdf}`, `cm_test_grouped_tcn_bigru_600dpi.{png,pdf}`, `cv_and_ablation_comparison_600dpi.{png,pdf}` |
| Bu Rapor | `python scripts/asama2_write_report.py` | `experiments/asama2/asama2_rapor.md` |
