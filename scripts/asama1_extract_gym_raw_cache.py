#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 1 (Madde 6): 24 salon videosunun özniteliklerini veritabanından
(visibility > 0.75 filtreli ve sabit 1.7778 en-boy oranı) değil, Kaggle
klipleri ve canlı çıkarımla birebir aynı şekilde ham pose füzyonu
(YOLOv11s-Pose + MediaPipe) + gerçek en-boy oranı (aspect_hw) ile çıkarır.

Çıktılar:
  - dataset_cache_v6/user_gym_raw/<video_id>_<stem>.npz
  - experiments/asama1/feature_diff.csv (eski DB vs yeni ham+gerçek en-boy oranı farkları)
"""

import argparse
import csv
import os
import sqlite3
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kas_analiz_sistemi import (
    BIOMECH_FEATURE_NAMES,
    PoseAndKinematicPipeline,
    extract_biomechanical_feature_matrix,
    extract_form_feature_matrix,
)
from egitim_ve_degerlendirme import load_dataset_from_db


def _load_db_valid_masks(db_path: str) -> Dict[int, np.ndarray]:
    """3NF SQLite veritabanından kare bazlı is_valid_form maskelerini (1=Doğru, 0=Hatalı) çeker."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT video_id FROM videos ORDER BY video_id ASC")
    vid_ids = [int(r[0]) for r in cur.fetchall()]

    masks: Dict[int, np.ndarray] = {}
    for vid_id in vid_ids:
        cur.execute(
            "SELECT frame_id, frame_index FROM frames WHERE video_id = ? ORDER BY frame_index ASC",
            (vid_id,),
        )
        f_rows = cur.fetchall()
        fid_to_pos = {int(fid): pos for pos, (fid, _) in enumerate(f_rows)}
        vm = np.ones(len(f_rows), dtype=np.int64)
        cur.execute(
            "SELECT a.frame_id, a.is_valid_form FROM angles a "
            "JOIN frames f ON a.frame_id = f.frame_id WHERE f.video_id = ? AND a.is_valid_form = 0",
            (vid_id,),
        )
        for fid, _ in cur.fetchall():
            pos = fid_to_pos.get(int(fid))
            if pos is not None:
                vm[pos] = 0
        masks[vid_id] = vm

    conn.close()
    return masks


def extract_and_diff(db_path: str, downloads_dir: str, raw_cache_dir: str, out_diff_csv: str, engine_mode: str = "HYBRID") -> None:
    os.makedirs(raw_cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_diff_csv), exist_ok=True)

    print("[1/3] Eski DB filtreli (vis>0.75, aspect_hw=1.7778) oznitelikler yukleniyor...")
    old_items = load_dataset_from_db(db_path)
    old_by_vid = {int(it["video_id"]): it for it in old_items}
    valid_masks = _load_db_valid_masks(db_path)

    print(f"[2/3] 24 salon videosu icin ham keypoint ({engine_mode}) + gercek aspect_hw ile yeniden cikarim basliyor...")
    pipeline = PoseAndKinematicPipeline(visibility_threshold=0.75, frame_skip=1, engine_mode=engine_mode)

    old_blocks: List[np.ndarray] = []
    new_blocks: List[np.ndarray] = []
    per_video_aspect = []

    for idx, it in enumerate(old_items, start=1):
        vid_id = int(it["video_id"])
        filename = str(it["filename"])
        video_path = os.path.join(downloads_dir, filename)
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video bulunamadı: {video_path}")

        pipeline.subject_agent.reset()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or it["fps"] or 30.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 30.0

        raw_kps: List[Optional[List[Tuple[int, float, float, float, float]]]] = []
        aspect_hw = 1.7778
        valid_model_frames = 0
        try:
            while True:
                ret, raw_frame = cap.read()
                if not ret:
                    break
                frame = pipeline._ensure_upright(raw_frame)
                fh, fw = frame.shape[:2]
                aspect_hw = float(fh) / max(1.0, float(fw))
                kp = pipeline.extract_fused_frame_keypoints(frame)
                if kp is not None:
                    valid_model_frames += 1
                raw_kps.append(kp)
        finally:
            cap.release()

        n_frames = len(raw_kps)
        all_kps = pipeline._smooth_and_interpolate_keypoints(raw_kps, n_frames, fps)
        feats_base = extract_biomechanical_feature_matrix(
            all_kps, angles_dict=None, fps=fps, aspect_hw=aspect_hw
        )
        feats_form = extract_form_feature_matrix(
            all_kps, angles_dict=None, base_features=feats_base, fps=fps, aspect_hw=aspect_hw
        )

        # DB valid_mask ile kare sayısını hizala
        vm = valid_masks.get(vid_id, np.ones(n_frames, dtype=np.int64))
        if len(vm) != n_frames:
            aligned_vm = np.ones(n_frames, dtype=np.int64)
            m = min(len(vm), n_frames)
            aligned_vm[:m] = vm[:m]
            vm = aligned_vm

        stem = os.path.splitext(filename)[0]
        out_npz = os.path.join(raw_cache_dir, f"{vid_id:03d}_{stem}.npz")
        np.savez_compressed(
            out_npz,
            video_id=np.int64(vid_id),
            filename=np.str_(filename),
            predicted_exercise=np.str_(it["predicted_exercise"]),
            label_id=np.int64(it["label_id"]),
            primary_joint=np.str_(it["primary_joint"]),
            fps=np.float32(fps),
            aspect_hw=np.float32(aspect_hw),
            n_frames=np.int64(n_frames),
            valid_pose_ratio=np.float32(valid_model_frames / max(1, n_frames)),
            feats_base=feats_base.astype(np.float32),
            feats_form=feats_form.astype(np.float32),
            valid_mask=vm.astype(np.int64),
        )

        old_fb = old_by_vid[vid_id]["feats_base"]
        m_len = min(len(old_fb), len(feats_base))
        old_blocks.append(old_fb[:m_len].astype(np.float64))
        new_blocks.append(feats_base[:m_len].astype(np.float64))
        per_video_aspect.append((filename, round(aspect_hw, 4), int(n_frames), int(len(old_fb))))
        print(
            f"  [{idx:02d}/{len(old_items)}] {filename} | frames={n_frames} (db={len(old_fb)}) "
            f"| aspect_hw={aspect_hw:.4f} | valid_pose={valid_model_frames}/{n_frames}"
        )

    print("[3/3] Kanal bazinda fark raporu hesaplaniyor ->", out_diff_csv)
    old_all = np.vstack(old_blocks)
    new_all = np.vstack(new_blocks)
    n_total_frames = old_all.shape[0]

    diff_rows = []
    for ch_idx, ch_name in enumerate(BIOMECH_FEATURE_NAMES):
        o = old_all[:, ch_idx]
        n = new_all[:, ch_idx]
        delta = n - o
        abs_d = np.abs(delta)
        rmse = float(np.sqrt(np.mean(delta ** 2)))
        mae = float(np.mean(abs_d))
        max_abs = float(np.max(abs_d))
        pct_gt_005 = float(100.0 * np.mean(abs_d > 0.05))
        if np.std(o) > 1e-8 and np.std(n) > 1e-8:
            corr = float(np.corrcoef(o, n)[0, 1])
        else:
            corr = 1.0 if np.allclose(o, n) else 0.0

        diff_rows.append(
            {
                "channel_idx": ch_idx,
                "channel_name": ch_name,
                "n_matched_frames": int(n_total_frames),
                "old_db_mean": round(float(np.mean(o)), 6),
                "old_db_std": round(float(np.std(o)), 6),
                "new_raw_mean": round(float(np.mean(n)), 6),
                "new_raw_std": round(float(np.std(n)), 6),
                "mean_diff_new_minus_old": round(float(np.mean(delta)), 6),
                "mean_abs_diff": round(mae, 6),
                "rmse": round(rmse, 6),
                "max_abs_diff": round(max_abs, 6),
                "pearson_r": round(corr, 6),
                "pct_frames_abs_diff_gt_0_05": round(pct_gt_005, 2),
            }
        )

    with open(out_diff_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diff_rows[0].keys()))
        writer.writeheader()
        writer.writerows(diff_rows)

    top_changed = sorted(diff_rows, key=lambda r: r["rmse"], reverse=True)[:5]
    print(f"[OK] Toplam {n_total_frames} eslesen kare uzerinden 32 kanal karsilastirildi.")
    print("[OK] En cok degisen ilk 5 kanal (RMSE):")
    for r in top_changed:
        print(
            f"     - {r['channel_name']}: RMSE={r['rmse']:.4f}, MAE={r['mean_abs_diff']:.4f}, "
            f"|diff|>0.05 = %{r['pct_frames_abs_diff_gt_0_05']:.2f}, r={r['pearson_r']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="24 salon videosu ham pose & feature_diff üretici")
    parser.add_argument("--db-path", default=os.path.join(REPO_ROOT, "antrenman_analiz.db"))
    parser.add_argument("--downloads-dir", default=os.path.join(REPO_ROOT, "downloads"))
    parser.add_argument(
        "--raw-cache-dir",
        default=os.path.join(REPO_ROOT, "dataset_cache_v6", "user_gym_raw"),
    )
    parser.add_argument(
        "--out-diff-csv",
        default=os.path.join(REPO_ROOT, "experiments", "asama1", "feature_diff.csv"),
    )
    parser.add_argument("--engine", default="HYBRID", choices=["HYBRID", "YOLO", "MEDIAPIPE"], help="Poz çıkarım motoru")
    args = parser.parse_args()
    extract_and_diff(args.db_path, args.downloads_dir, args.raw_cache_dir, args.out_diff_csv, engine_mode=args.engine)


if __name__ == "__main__":
    main()
