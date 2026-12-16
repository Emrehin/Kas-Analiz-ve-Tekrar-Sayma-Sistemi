#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 2 (Madde 8 & Genel Kural): experiments/asama2/ içindeki JSON/CSV sonuçlarından
600 DPI PNG + vektör PDF karmaşıklık matrisleri ve CV / Ablasyon karşılaştırma grafikleri üretir.

Çıktılar:
  - experiments/asama2/cm_oof_grouped_tcn_bigru_600dpi.{png,pdf}
  - experiments/asama2/cm_test_grouped_tcn_bigru_600dpi.{png,pdf}
  - experiments/asama2/cv_and_ablation_comparison_600dpi.{png,pdf}
"""

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kas_analiz_sistemi import EXERCISE_SHORT_NAMES  # noqa: E402


def _draw_22x22_cm(cm: np.ndarray, title: str, footer: str, out_base: str, cmap_name: str = "Blues") -> None:
    fig = Figure(figsize=(16.5, 13.5), dpi=600)
    fig.patch.set_facecolor("#FFFFFF")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    norm_cm = cm.astype(np.float64) / row_sums
    ax.imshow(norm_cm, interpolation="nearest", cmap=plt.get_cmap(cmap_name), vmin=0.0, vmax=1.0)

    n = len(EXERCISE_SHORT_NAMES)
    ticks = np.arange(n)
    ax.set_xticks(ticks)
    ax.set_xticklabels(EXERCISE_SHORT_NAMES, rotation=42, ha="right", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_yticks(ticks)
    ax.set_yticklabels(EXERCISE_SHORT_NAMES, fontsize=8.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Tahmin Edilen Sınıf (Video Düzeyi)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title(title, fontsize=12.0, fontweight="bold", color="#0F172A", pad=12)

    for i in range(n):
        for j in range(n):
            cnt = int(cm[i, j])
            if cnt == 0:
                continue
            txt_color = "#FFFFFF" if norm_cm[i, j] > 0.55 else "#0F172A"
            ax.text(j, i, f"{cnt}", ha="center", va="center", color=txt_color, fontsize=7.8, fontweight="bold")

    fig.text(
        0.5, 0.015, footer, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )
    fig.tight_layout(rect=[0.02, 0.055, 0.99, 0.98])
    fig.savefig(f"{out_base}.png", dpi=600)
    fig.savefig(f"{out_base}.pdf")
    print(f"[OK] Grafik kaydedildi -> {out_base}.png/.pdf (600 DPI)")


def _load_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot_cv_and_ablation(out_dir: str) -> None:
    cv_sum = _load_csv(os.path.join(out_dir, "cv_comparison_summary.csv"))
    abl_sum = _load_csv(os.path.join(out_dir, "ablation_summary.csv"))
    if not cv_sum:
        return

    fig = Figure(figsize=(18.0, 8.2), dpi=600)
    fig.patch.set_facecolor("#FFFFFF")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])

    # Sol Panel: Clip CV vs Source-Grouped CV (6 Model — 5 Seed Ortalama ± SS)
    ax1 = fig.add_subplot(gs[0, 0])
    model_order = ["rf_win_stats", "lgbm_win_stats", "simple_1d_cnn", "bilstm", "stgcn_biomech", "tcn_bigru_attn"]
    model_labels = {
        "rf_win_stats": "RF (256-Stat)",
        "lgbm_win_stats": "LightGBM (256-Stat)",
        "simple_1d_cnn": "1D-CNN",
        "bilstm": "BiLSTM",
        "stgcn_biomech": "Biom. ST-GCN",
        "tcn_bigru_attn": "TCN-BiGRU-Attn",
    }
    lookup = {(r["cv_mode"], r["model"]): r for r in cv_sum}
    models_present = [m for m in model_order if ("source_grouped", m) in lookup or ("clip_stratified", m) in lookup]

    x = np.arange(len(models_present))
    w = 0.27
    clip_oof = [float(lookup.get(("clip_stratified", m), {}).get("oof_vid_acc_mean", 0)) * 100 for m in models_present]
    clip_oof_sd = [float(lookup.get(("clip_stratified", m), {}).get("oof_vid_acc_std", 0)) * 100 for m in models_present]
    grp_oof = [float(lookup.get(("source_grouped", m), {}).get("oof_vid_acc_mean", 0)) * 100 for m in models_present]
    grp_oof_sd = [float(lookup.get(("source_grouped", m), {}).get("oof_vid_acc_std", 0)) * 100 for m in models_present]
    grp_te = [float(lookup.get(("source_grouped", m), {}).get("test_clean61_vid_acc_mean", 0)) * 100 for m in models_present]
    grp_te_sd = [float(lookup.get(("source_grouped", m), {}).get("test_clean61_vid_acc_std", 0)) * 100 for m in models_present]

    b1 = ax1.bar(x - w, clip_oof, w, yerr=clip_oof_sd, capsize=3, label="Klip Düzeyi CV OOF (Sızıntılı)", color="#94A3B8")
    b2 = ax1.bar(x, grp_oof, w, yerr=grp_oof_sd, capsize=3, label="Kaynak Gruplu CV OOF (StratifiedGroupKFold)", color="#2563EB")
    b3 = ax1.bar(x + w, grp_te, w, yerr=grp_te_sd, capsize=3, label="Gruplu CV — Temiz Dış Test (61 Video)", color="#10B981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([model_labels[m] for m in models_present], rotation=18, ha="right", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Video Düzeyi Doğruluk (%)", fontsize=10.0, fontweight="bold")
    ax1.set_title("Model A — Klip vs Kaynak Gruplu CV Karşılaştırması (5 Tohum Ort. ± SS)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.95)

    # Sağ Panel: Ablasyon Çalışması
    ax2 = fig.add_subplot(gs[0, 1])
    if abl_sum:
        abl_labels = {
            "full_baseline": "Tam Model\n(Kalite+YOLO+Aug+Salon)",
            "abl_no_quality_filter": "- Kalite Filtresi\n(Kapalı)",
            "abl_no_yolo_fusion": "- YOLO Füzyonu\n(Yalnız MediaPipe)",
            "abl_no_augmentation": "- Veri Artırma\n(Kapalı)",
            "abl_no_gym_train": "- Salon Eğitimi\n(Yalnız Kaggle)",
        }
        abl_order = [k for k in abl_labels if any(r["ablation_name"] == k for r in abl_sum)]
        abl_map = {r["ablation_name"]: r for r in abl_sum}
        xa = np.arange(len(abl_order))
        wa = 0.34
        aoof = [float(abl_map[k]["oof_vid_acc_mean"]) * 100 for k in abl_order]
        aoof_sd = [float(abl_map[k]["oof_vid_acc_std"]) * 100 for k in abl_order]
        acl = [float(abl_map[k]["test_clean61_vid_acc_mean"]) * 100 for k in abl_order]
        acl_sd = [float(abl_map[k]["test_clean61_vid_acc_std"]) * 100 for k in abl_order]

        ba1 = ax2.bar(xa - wa / 2, aoof, wa, yerr=aoof_sd, capsize=3, label="Gruplu CV OOF Video Acc", color="#1D4ED8")
        ba2 = ax2.bar(xa + wa / 2, acl, wa, yerr=acl_sd, capsize=3, label="Temiz Dış Test (61 Video) Acc", color="#059669")
        for bars in (ba1, ba2):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.set_xticks(xa)
        ax2.set_xticklabels([abl_labels[k] for k in abl_order], rotation=15, ha="right", fontsize=8.5, fontweight="bold")
        ax2.set_ylim(0, 108)
        ax2.set_ylabel("Video Düzeyi Doğruluk (%)", fontsize=10.0, fontweight="bold")
        ax2.set_title("Ablasyon Çalışması (Kaynak Gruplu CV, TCN-BiGRU-Attn)", fontsize=11.0, fontweight="bold", pad=10)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.95)

    fig.tight_layout()
    out_base = os.path.join(out_dir, "cv_and_ablation_comparison_600dpi")
    fig.savefig(f"{out_base}.png", dpi=600)
    fig.savefig(f"{out_base}.pdf")
    print(f"[OK] Grafik kaydedildi -> {out_base}.png/.pdf (600 DPI)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama 2 600 DPI PNG + PDF grafik üretici")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama2"))
    args = parser.parse_args()

    ref_json = os.path.join(args.out_dir, "runs", "cv_source_grouped__tcn_bigru_attn__s42.json")
    if os.path.isfile(ref_json):
        with open(ref_json, "r", encoding="utf-8") as f:
            r = json.load(f)
        oof = r["oof"]
        te = r["test"]
        cln = te["clean_subset"]
        _draw_22x22_cm(
            np.asarray(oof["video_confusion_matrix"], dtype=np.int64),
            f"Model A (TCN-BiGRU-Attn) — Kaynak Gruplu 5-Fold OOF Karmaşıklık Matrisi ({oof['n_videos']} Klip / 854 Kaynak)",
            f"OOF Video Top-1: %{oof['video_acc']*100:.1f} ({oof['correct_videos']}/{oof['n_videos']}, "
            f"Wilson %95 CI: [%{oof['video_ci95_low']*100:.1f}, %{oof['video_ci95_high']*100:.1f}]) | "
            f"Video Macro F1: %{oof['video_macro_f1']*100:.1f} | Örtüşen Pencere (İkincil): %{oof['window_acc']*100:.1f}",
            os.path.join(args.out_dir, "cm_oof_grouped_tcn_bigru_600dpi"),
            cmap_name="Blues",
        )
        _draw_22x22_cm(
            np.asarray(te["video_confusion_matrix"], dtype=np.int64),
            f"Model A (TCN-BiGRU-Attn) — Dış Test Karmaşıklık Matrisi (Tüm {te['n_videos']} Video | Örtüşmesiz Temiz: {cln['n']})",
            f"Tüm Test ({te['n_videos']}): Top-1 %{te['video_acc']*100:.1f} ([%{te['video_ci95_low']*100:.1f}, %{te['video_ci95_high']*100:.1f}]), "
            f"MF1 %{te['video_macro_f1']*100:.1f} | Örtüşmesiz Temiz ({cln['n']}): Top-1 %{cln['acc']*100:.1f} "
            f"([%{cln['ci_low']*100:.1f}, %{cln['ci_high']*100:.1f}]), MF1 %{cln['macro_f1']*100:.1f}",
            os.path.join(args.out_dir, "cm_test_grouped_tcn_bigru_600dpi"),
            cmap_name="Greens",
        )
    else:
        print(f"[WARN] Referans JSON bulunamadı: {ref_json}")

    plot_cv_and_ablation(args.out_dir)


if __name__ == "__main__":
    main()
