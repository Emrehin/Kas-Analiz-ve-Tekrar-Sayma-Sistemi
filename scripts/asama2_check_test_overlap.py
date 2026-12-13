#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 2 (Madde 3): 61 resmi test videosunun (test/test/<sinif>) eğitim kaynaklarıyla
(1.571 klip + 986 ham video) kare düzeyinde pHash ile örtüşüp örtüşmediğini denetler.

Çıktı: experiments/asama2/test_overlap.csv
"""

import argparse
import csv
import os
import sys
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.asama2_match_sources import (  # noqa: E402
    VIDEO_EXTS,
    hamming_dist_matrix,
    sample_clip_phashes,
)


def check_test_overlap(dataset_dir: str, phash_cache_path: str, out_csv: str) -> None:
    if not os.path.isfile(phash_cache_path):
        raise FileNotFoundError(
            f"pHash önbelleği bulunamadı: {phash_cache_path}. Önce asama2_match_sources.py çalıştırın."
        )

    test_root = os.path.join(dataset_dir, "test", "test")
    if not os.path.isdir(test_root):
        raise FileNotFoundError(f"Resmi test klasörü bulunamadı: {test_root}")

    d = np.load(phash_cache_path, allow_pickle=False)
    clip_h_flat = d["clip_hashes"]
    clip_offs = d["clip_offsets"]
    clip_meta = d["clip_meta"]  # (N_clips, 4): key, origin, cls, fname
    raw_h_flat = d["raw_hashes"]
    raw_offs = d["raw_offsets"]
    raw_meta = d["raw_meta"]  # (N_raw, 3): origin, cls, fname

    # Hızlı vektörel arama için tüm pHash'leri tek seferde karşılaştır ve sahibi indekse map'le
    clip_owner = np.empty(len(clip_h_flat), dtype=np.int32)
    for idx in range(len(clip_offs) - 1):
        clip_owner[clip_offs[idx]:clip_offs[idx + 1]] = idx

    raw_owner = np.empty(len(raw_h_flat), dtype=np.int32)
    for idx in range(len(raw_offs) - 1):
        raw_owner[raw_offs[idx]:raw_offs[idx + 1]] = idx

    rows: List[Dict[str, Any]] = []
    overlap_cnt = 0

    for cls_dir in sorted(os.listdir(test_root)):
        full_cls = os.path.join(test_root, cls_dir)
        if not os.path.isdir(full_cls):
            continue
        cls_key = cls_dir.strip().lower()
        for fname in sorted(os.listdir(full_cls)):
            if os.path.splitext(fname)[1].lower() not in VIDEO_EXTS:
                continue
            tpath = os.path.join(full_cls, fname)
            th, _, tdur, _ = sample_clip_phashes(tpath)
            if len(th) == 0:
                continue

            # 1. Tüm eğitim klipleriyle (1571) karşılaştır
            d_clip = hamming_dist_matrix(th, clip_h_flat)  # (5, total_clip_hashes)
            # Her eğitim klibi için 5 test karesinin o klibe min mesafesi
            best_tr = None
            min_per_hash = d_clip.min(axis=0)
            top_cand_clips = np.unique(clip_owner[np.argsort(min_per_hash)[:25]])
            for c_i in top_cand_clips:
                s, e = int(clip_offs[c_i]), int(clip_offs[c_i + 1])
                sub = d_clip[:, s:e]
                per_t = sub.min(axis=1)
                med_h = float(np.median(per_t))
                min_h = int(per_t.min())
                cnt10 = int((per_t <= 10).sum())
                sc = (med_h, min_h, -cnt10)
                if best_tr is None or sc < best_tr[0]:
                    best_tr = (sc, int(c_i), med_h, min_h, cnt10)

            # 2. Tüm ham videolarla (986) karşılaştır
            d_raw = hamming_dist_matrix(th, raw_h_flat)
            best_rw = None
            min_per_rhash = d_raw.min(axis=0)
            top_cand_raw = np.unique(raw_owner[np.argsort(min_per_rhash)[:25]])
            for r_i in top_cand_raw:
                s, e = int(raw_offs[r_i]), int(raw_offs[r_i + 1])
                sub = d_raw[:, s:e]
                per_t = sub.min(axis=1)
                med_h = float(np.median(per_t))
                min_h = int(per_t.min())
                cnt10 = int((per_t <= 10).sum())
                sc = (med_h, min_h, -cnt10)
                if best_rw is None or sc < best_rw[0]:
                    best_rw = (sc, int(r_i), med_h, min_h, cnt10)

            tr_idx, tr_med, tr_min, tr_cnt10 = best_tr[1], best_tr[2], best_tr[3], best_tr[4]
            rw_idx, rw_med, rw_min, rw_cnt10 = best_rw[1], best_rw[2], best_rw[3], best_rw[4]

            tr_origin, tr_cls, tr_fname = str(clip_meta[tr_idx][1]), str(clip_meta[tr_idx][2]), str(clip_meta[tr_idx][3])
            rw_origin, rw_cls, rw_fname = str(raw_meta[rw_idx][0]), str(raw_meta[rw_idx][1]), str(raw_meta[rw_idx][2])

            is_overlap = (
                (tr_min <= 8 or tr_med <= 10.0)
                or (rw_min <= 8 or rw_med <= 10.0)
            )
            if is_overlap:
                overlap_cnt += 1

            rows.append({
                "test_class": cls_key,
                "test_filename": fname,
                "test_duration_sec": round(tdur, 2),
                "best_train_clip": tr_fname,
                "best_train_origin": tr_origin,
                "best_train_class": tr_cls,
                "train_min_hamming": tr_min,
                "train_med_hamming": round(tr_med, 2),
                "train_frames_le10": tr_cnt10,
                "best_raw_video": rw_fname,
                "best_raw_origin": rw_origin,
                "best_raw_class": rw_cls,
                "raw_min_hamming": rw_min,
                "raw_med_hamming": round(rw_med, 2),
                "raw_frames_le10": rw_cnt10,
                "overlap_detected": is_overlap,
            })

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[OK] {len(rows)} resmi test videosu denetlendi | Ortusen (overlap): {overlap_cnt}/{len(rows)}")
    for r in rows:
        if r["overlap_detected"]:
            print(
                f"  [OVERLAP] {r['test_class']}/{r['test_filename']} <-> "
                f"clip={r['best_train_class']}/{r['best_train_clip']} (H={r['train_min_hamming']}/{r['train_med_hamming']}) | "
                f"raw={r['best_raw_class']}/{r['best_raw_video']} (H={r['raw_min_hamming']}/{r['raw_med_hamming']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Resmi test videoları kaynak örtüşme denetimi")
    parser.add_argument("--dataset-dir", default=r"C:\Users\Emre Durak\Desktop\spordataset")
    parser.add_argument(
        "--phash-cache",
        default=os.path.join(REPO_ROOT, "dataset_cache_v6", "phash_index.npz"),
    )
    parser.add_argument(
        "--out-csv",
        default=os.path.join(REPO_ROOT, "experiments", "asama2", "test_overlap.csv"),
    )
    args = parser.parse_args()
    check_test_overlap(args.dataset_dir, args.phash_cache, args.out_csv)


if __name__ == "__main__":
    main()
