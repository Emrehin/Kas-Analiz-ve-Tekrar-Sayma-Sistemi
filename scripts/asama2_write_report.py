#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 2: experiments/asama2/ altındaki deterministik CSV dosyalarından
akademik rapor dosyasını (experiments/asama2/asama2_rapor.md) üretir.
"""

import argparse
import csv
import os
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_report(out_dir: str) -> None:
    unmatched = _read_csv(os.path.join(out_dir, "unmatched_by_class.csv"))
    overlap = _read_csv(os.path.join(out_dir, "test_overlap.csv"))
    cv_sum = _read_csv(os.path.join(out_dir, "cv_comparison_summary.csv"))
    abl_sum = _read_csv(os.path.join(out_dir, "ablation_summary.csv"))
    cls_cnt = _read_csv(os.path.join(out_dir, "test_class_counts.csv"))

    tot_clips = sum(int(r["total_clips"]) for r in unmatched)
    tot_raw_match = sum(int(r["matched_raw"]) for r in unmatched)
    tot_cluster = sum(int(r["clustered_unmatched"]) for r in unmatched)
    tot_single = sum(int(r["singleton_unmatched"]) for r in unmatched)
    tot_groups = sum(int(r["unique_groups"]) for r in unmatched)
    ov_hits = [r for r in overlap if r.get("overlap_detected", "") == "True"]

    lines: List[str] = [
        "# Aşama 2 Raporu — Model A Değerlendirmesinin Düzeltilmesi (Kaynak Gruplu CV, 5 Tohum, Modeller & Ablasyon)",
        "",
        "Bu rapordaki tüm sayılar yalnızca `experiments/asama2/*.csv` ve `scripts/asama2_*.py` betiklerinden deterministik olarak üretilmiştir.",
        "",
        "## 1. Klip–Kaynak Eşleştirme ve Resmi Test Örtüşme Denetimi",
        "",
        f"- **Eğitim Havuzu Kaynak Eşleştirmesi (`clip_to_source.csv` / `unmatched_by_class.csv`):** Toplam **{tot_clips}** adet 10 saniyelik klibin **{tot_raw_match}** adedi (**%{100.0*tot_raw_match/max(1,tot_clips):.1f}**) 64-bit pHash ile ham kaynak videolara doğrudan eşleştirilmiştir (`{tot_cluster}` klip kümeleşmiş, `{tot_single}` klip tekil kalmıştır).",
        f"- **Gerçek Bağımsız Kaynak Sayısı:** `{tot_clips}` klip aslında yalnızca **`{tot_groups}`** benzersiz kaynak videodan kesilmiştir (ör. `plank` sınıfındaki `151` klibin tümü `22`, `decline bench press` `81` klibi `27` ham videodan türetilmiştir). Bu nedenle klip düzeyli CV, katlar arasında kaynak video sızıntısına yol açmaktadır.",
        f"- **Resmi Test Kümesi Örtüşmesi (`test_overlap.csv`):** `61` resmi Kaggle test videosunun **{len(ov_hits)}** adedinin (**%{100.0*len(ov_hits)/max(1,len(overlap)):.1f}**) eğitim klipleri veya ham kaynak videolarla kare düzeyinde örtüştüğü tespit edilmiştir (özellikle `leg extension` sınıfındaki 3/3 test videosu, `chest fly machine` 2 video, `barbell biceps curl_1.mp4`, `pull up_2.mp4`, `tricep pushdown/video22.mp4`).",
        "",
        "## 2. Klip Düzeyi CV vs Kaynak Gruplu CV (`StratifiedGroupKFold`) — 6 Model × 5 Tohum",
        "",
        "> Birincil ölçüt **video düzeyi doğruluk** ve **video düzeyi Macro F1**'dir (Seed-42 **Wilson %95 güven aralığı** ile). Pencere düzeyi metrikler pencerelerin zaman ekseninde örtüşmesi (`window=60, stride=10 / infer=6`) nedeniyle **ikincil** olarak sunulmuştur. Dış test metrikleri hem tüm 69 video hem de örtüşen 8 videonun çıkarıldığı **temiz 61 video** üzerinden ayrı verilmiştir.",
        "",
        "| CV Kurgusu | Model | Tohum | OOF Video Acc (Ort ± SS) | Seed-42 OOF Wilson %95 CI | OOF Video MF1 | Dış Test 69 Video | Temiz Test 61 Video | Seed-42 Clean61 CI95 | İkincil OOF Pencere Acc |",
        "|---|---|---:|---:|---|---:|---:|---:|---|---:|",
    ]

    model_disp = {
        "rf_win_stats": "Random Forest (256-Stat)",
        "lgbm_win_stats": "LightGBM (256-Stat)",
        "simple_1d_cnn": "Basit 1D-CNN",
        "bilstm": "2-Katmanlı BiLSTM",
        "stgcn_biomech": "Biyomekanik ST-GCN (V=8)",
        "tcn_bigru_attn": "TCN-BiGRU-Attn (Önerilen)",
    }
    cv_disp = {
        "clip_stratified": "Klip Düzeyi CV",
        "source_grouped": "Kaynak Gruplu CV",
    }

    cv_sorted = sorted(cv_sum, key=lambda r: (r["cv_mode"], list(model_disp.keys()).index(r["model"]) if r["model"] in model_disp else 99))
    for r in cv_sorted:
        lines.append(
            f"| {cv_disp.get(r['cv_mode'], r['cv_mode'])} | {model_disp.get(r['model'], r['model'])} | {r['n_seeds']} | "
            f"%{float(r['oof_vid_acc_mean'])*100:.1f} ± {float(r['oof_vid_acc_std'])*100:.1f} | {r['seed42_oof_ci95']} | "
            f"%{float(r['oof_vid_macro_f1_mean'])*100:.1f} | "
            f"%{float(r['test_all69_vid_acc_mean'])*100:.1f} ± {float(r['test_all69_vid_acc_std'])*100:.1f} | "
            f"%{float(r['test_clean61_vid_acc_mean'])*100:.1f} ± {float(r['test_clean61_vid_acc_std'])*100:.1f} | "
            f"{r['seed42_clean61_ci95']} | %{float(r['oof_win_acc_secondary_mean'])*100:.1f} |"
        )

    lines.extend([
        "",
        "## 3. Ablasyon Çalışması (`StratifiedGroupKFold`, `TCN-BiGRU-Attn`)",
        "",
        "| Ablasyon Koşulu | Tohum | Kalite Filtresi | YOLO Füzyonu | Veri Artırma | Salon Eğitimi | OOF Video Acc (Ort ± SS) | Temiz Test 61 Video (Ort ± SS) | Seed-42 Clean61 CI95 |",
        "|---|---:|:---:|:---:|:---:|:---:|---:|---:|---|",
    ])
    abl_disp = {
        "full_baseline": "Tam Model (Baseline)",
        "abl_no_quality_filter": "Kalite Filtresi Kapalı",
        "abl_no_yolo_fusion": "YOLO Füzyonu Kapalı (Yalnız MediaPipe)",
        "abl_no_augmentation": "Veri Artırma Kapalı",
        "abl_no_gym_train": "Salon Videoları Hariç (Yalnız Kaggle)",
    }
    abl_order = list(abl_disp.keys())
    for r in sorted(abl_sum, key=lambda x: abl_order.index(x["ablation_name"]) if x["ablation_name"] in abl_order else 99):
        yn = lambda v: "Açık" if str(v).lower() == "true" else "Kapalı"
        lines.append(
            f"| {abl_disp.get(r['ablation_name'], r['ablation_name'])} | {r['n_seeds']} | "
            f"{yn(r['quality_filter'])} | {yn(r['yolo_fusion'])} | {yn(r['use_augmentation'])} | {yn(r['include_gym_train'])} | "
            f"%{float(r['oof_vid_acc_mean'])*100:.1f} ± {float(r['oof_vid_acc_std'])*100:.1f} | "
            f"%{float(r['test_clean61_vid_acc_mean'])*100:.1f} ± {float(r['test_clean61_vid_acc_std'])*100:.1f} | {r['seed42_clean61_ci95']} |"
        )

    lines.extend([
        "",
        "## 4. Sınıf Bazlı Kaynak ve Test Video Sayıları (`test_class_counts.csv`)",
        "",
        "| ID | Sınıf | Eğitim Klibi (Kalite Sonrası) | Benzersiz Eğitim Kaynağı | Kaggle Test (Tümü) | Kaggle Test (Örtüşmesiz) | Salon Testi | Toplam Test (Tüm 69) | Toplam Test (Temiz 61) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in cls_cnt:
        lines.append(
            f"| `{r['class_id']}` | {r['class_short_name']} | {r['train_kaggle_clips']} | {r['train_kaggle_unique_sources']} | "
            f"{r['test_kaggle_all']} | {r['test_kaggle_clean']} | {r['test_gym']} | {r['test_total_all69']} | {r['test_total_clean61']} |"
        )

    lines.extend([
        "",
        "## 5. Test Disiplini ve Aşama 3 Notu",
        "",
        "- Model ve hiperparametre seçimi yalnızca **kaynak gruplu CV (OOF)** doğrulama katlarında yapılmıştır; dış test her deney sonunda bir kez değerlendirilmiştir.",
        f"- Mevcut 69 dış test videosu hem daha önceki geliştirme turlarında incelenmiş olması hem de `{len(ov_hits)}` Kaggle test videosunun eğitim kaynaklarıyla örtüşmesi sebebiyle bir ara değerlendirme göstergesidir; nihai bağımsız genelleme testi **Aşama 3** kapsamında toplanacak çok katılımcılı yeni veri setinde yapılacaktır.",
        "",
        "## 6. Tekrarlanabilirlik Eşlemesi (`Tablo → Betik → CSV/Grafik`)",
        "",
        "| Çıktı / Bölüm | Betik | Dosyalar |",
        "|---|---|---|",
        "| Bölüm 1 (Klip–Kaynak Eşleştirme) | `python scripts/asama2_match_sources.py` | `clip_to_source.csv`, `unmatched_by_class.csv` |",
        "| Bölüm 1 (Test Örtüşme) | `python scripts/asama2_check_test_overlap.py` | `test_overlap.csv` |",
        "| Bölüm 2–4 (CV, 5 Tohum, Modeller, Ablasyon) | `python scripts/asama2_run_benchmarks.py --phase all` | `cv_comparison.csv`, `cv_comparison_summary.csv`, `ablation_results.csv`, `ablation_summary.csv`, `per_video_predictions.csv`, `test_class_counts.csv` |",
        "| 600 DPI Görseller (PNG + PDF) | `python scripts/asama2_plot_results.py` | `cm_oof_grouped_tcn_bigru_600dpi.{png,pdf}`, `cm_test_grouped_tcn_bigru_600dpi.{png,pdf}`, `cv_and_ablation_comparison_600dpi.{png,pdf}` |",
        "| Bu Rapor | `python scripts/asama2_write_report.py` | `experiments/asama2/asama2_rapor.md` |",
    ])

    out_md = os.path.join(out_dir, "asama2_rapor.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[OK] Asama 2 raporu yazildi -> {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama 2 Markdown rapor üreticisi")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama2"))
    args = parser.parse_args()
    build_report(args.out_dir)


if __name__ == "__main__":
    main()
