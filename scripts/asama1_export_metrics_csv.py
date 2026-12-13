#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 1: experiments/asama1/run_clean24_raw/model_egitim_metrikleri.json
çıktısından README tablolarında kullanılan tüm metrikleri CSV dosyalarına döker.
"""

import argparse
import csv
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export_metrics_csvs(metrics_json: str, out_dir: str) -> None:
    with open(metrics_json, "r", encoding="utf-8") as f:
        m = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    meta = m["meta"]
    ma = m["model_a_exercise"]
    mb = m["model_b_form"]
    wm = ma["window_metrics"]
    vm = ma["val_metrics"]
    fm = mb["metrics"]

    n_test_vids = len(ma.get("per_video_test_results", []))
    top1_cnt = int(round(ma["video_accuracy"] * n_test_vids))
    top2_cnt = int(round(ma["top2_video_accuracy"] * n_test_vids))
    top3_cnt = int(round(ma["top3_video_accuracy"] * n_test_vids))
    k_cnt = int(ma["kaggle_test_video_count"])
    k_ok = int(round(ma["kaggle_test_video_accuracy"] * k_cnt))
    u_cnt = int(ma["user_gym_test_video_count"])
    u_ok = int(round(ma["user_gym_test_video_accuracy"] * u_cnt))

    summary_rows = [
        ("version", meta["version"]),
        ("trained_at", meta["trained_at"]),
        ("elapsed_sec", meta["elapsed_sec"]),
        ("pytorch_version", meta["pytorch_version"]),
        ("seed", meta["seed"]),
        ("total_videos", meta["total_videos"]),
        ("total_frames", meta["total_frames"]),
        ("cached_videos", meta["cached_videos"]),
        ("db_videos", meta["db_videos"]),
        ("db_feature_source", meta.get("db_feature_source", "")),
        ("good_form_frames", meta["good_form_frames"]),
        ("bad_form_frames", meta["bad_form_frames"]),
        ("model_a_n_folds", ma["n_folds"]),
        ("model_a_best_fold", ma["best_fold"]),
        ("model_a_best_epoch", ma["best_epoch"]),
        ("model_a_train_windows", ma["train_window_count"]),
        ("model_a_val_windows", ma["val_window_count"]),
        ("model_a_test_windows", ma["test_window_count"]),
        ("model_a_oof_val_acc_pct", round(vm["accuracy"] * 100.0, 2)),
        ("model_a_oof_val_macro_f1_pct", round(vm["macro_f1"] * 100.0, 2)),
        ("model_a_test_win_acc_pct", round(wm["accuracy"] * 100.0, 2)),
        ("model_a_test_win_correct", wm["correct_samples"]),
        ("model_a_test_win_total", wm["total_samples"]),
        ("model_a_test_macro_prec_pct", round(wm["macro_precision"] * 100.0, 2)),
        ("model_a_test_macro_rec_pct", round(wm["macro_recall"] * 100.0, 2)),
        ("model_a_test_macro_f1_pct", round(wm["macro_f1"] * 100.0, 2)),
        ("model_a_test_weighted_f1_pct", round(wm["weighted_f1"] * 100.0, 2)),
        ("model_a_test_video_count", n_test_vids),
        ("model_a_test_video_top1_pct", round(ma["video_accuracy"] * 100.0, 1)),
        ("model_a_test_video_top1_correct", top1_cnt),
        ("model_a_test_video_top2_pct", round(ma["top2_video_accuracy"] * 100.0, 1)),
        ("model_a_test_video_top2_correct", top2_cnt),
        ("model_a_test_video_top3_pct", round(ma["top3_video_accuracy"] * 100.0, 1)),
        ("model_a_test_video_top3_correct", top3_cnt),
        ("model_a_kaggle_test_count", k_cnt),
        ("model_a_kaggle_test_correct", k_ok),
        ("model_a_kaggle_test_acc_pct", round(ma["kaggle_test_video_accuracy"] * 100.0, 1)),
        ("model_a_user_gym_test_count", u_cnt),
        ("model_a_user_gym_test_correct", u_ok),
        ("model_a_user_gym_test_acc_pct", round(ma["user_gym_test_video_accuracy"] * 100.0, 1)),
        ("model_b_best_epoch", mb["best_epoch"]),
        ("model_b_train_total", mb["train_counts"]["total"]),
        ("model_b_train_bad", mb["train_counts"]["bad_form"]),
        ("model_b_train_good", mb["train_counts"]["good_form"]),
        ("model_b_val_total", mb["val_counts"]["total"]),
        ("model_b_val_bad", mb["val_counts"]["bad_form"]),
        ("model_b_val_good", mb["val_counts"]["good_form"]),
        ("model_b_val_acc_pct", round(fm["accuracy"] * 100.0, 2)),
        ("model_b_val_correct", fm["correct_samples"]),
        ("model_b_val_macro_prec_pct", round(fm["macro_precision"] * 100.0, 2)),
        ("model_b_val_macro_rec_pct", round(fm["macro_recall"] * 100.0, 2)),
        ("model_b_val_macro_f1_pct", round(fm["macro_f1"] * 100.0, 2)),
        ("model_b_val_weighted_f1_pct", round(fm["weighted_f1"] * 100.0, 2)),
    ]

    with open(os.path.join(out_dir, "asama1_metrics_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(summary_rows)

    with open(os.path.join(out_dir, "model_a_per_class.csv"), "w", encoding="utf-8-sig", newline="") as f:
        fn = ["class_id", "short_name", "class_name", "support", "precision_pct", "recall_pct", "f1_score_pct"]
        dw = csv.DictWriter(f, fieldnames=fn)
        dw.writeheader()
        for idx, c in enumerate(wm["per_class"]):
            dw.writerow({
                "class_id": idx,
                "short_name": meta["class_short_names"][idx],
                "class_name": c["class_name"],
                "support": c["support"],
                "precision_pct": round(c["precision"] * 100.0, 2),
                "recall_pct": round(c["recall"] * 100.0, 2),
                "f1_score_pct": round(c["f1_score"] * 100.0, 2),
            })

    with open(os.path.join(out_dir, "model_b_per_class.csv"), "w", encoding="utf-8-sig", newline="") as f:
        fn = ["class_id", "class_name", "support", "precision_pct", "recall_pct", "f1_score_pct"]
        dw = csv.DictWriter(f, fieldnames=fn)
        dw.writeheader()
        for idx, c in enumerate(fm["per_class"]):
            dw.writerow({
                "class_id": idx,
                "class_name": c["class_name"],
                "support": c["support"],
                "precision_pct": round(c["precision"] * 100.0, 2),
                "recall_pct": round(c["recall"] * 100.0, 2),
                "f1_score_pct": round(c["f1_score"] * 100.0, 2),
            })

    with open(os.path.join(out_dir, "model_a_fold_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        folds = ma["fold_summaries"]
        dw = csv.DictWriter(f, fieldnames=list(folds[0].keys()))
        dw.writeheader()
        dw.writerows(folds)

    print(f"[OK] Metrik CSV dosyalari olusturuldu -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Eğitim metriklerini CSV olarak dışa aktarır")
    parser.add_argument(
        "--metrics-json",
        default=os.path.join(REPO_ROOT, "experiments", "asama1", "run_clean24_raw", "model_egitim_metrikleri.json"),
    )
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama1"))
    args = parser.parse_args()
    export_metrics_csvs(args.metrics_json, args.out_dir)


if __name__ == "__main__":
    main()
