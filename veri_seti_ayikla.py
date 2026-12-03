#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Katman 2 — Otomatik Veri Seti Kalite Denetimi ve Ayıklama Modülü (v6.2)
Hazırlayan: Emre Durak (Öğrenci No: 232511049) — Kırşehir Ahi Evran Üniversitesi

Bu betik diskteki orijinal videoları SİLMEZ; `dataset_cache_v6/*.npz` ve diskteki MP4
çözünürlüklerini inceleyerek eğitim kalitesini düşüren bozuk klipleri tespit eder ve
`dataset_cache_v6/quality_manifest.json` dosyasını üretir:
  1. Çok düşük çözünürlük (< 360p)
  2. Çok kısa klip (< 48 kare veya < 2.0 sn)
  3. Düşük sporcu tespit oranı (`valid_pose_ratio < 0.70`)
  4. Aşırı iskelet sıçraması / gürültü (`vel_jitter > 0.35`)
  5. Hareketsiz / donmuş video (Plank dışındaki sınıflarda sıfıra yakın eklem değişimi)

`official_test` (held-out test seti) her zaman koruma altında tutulur ve hiç ayıklanmaz.
Her eğitim sınıfı için minimum güvenlik tabanı (`--min-per-class`, varsayılan 25) korunur.
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE_DIR = os.path.join(SCRIPT_DIR, "dataset_cache_v6")
DEFAULT_DATASET_ROOT = r"C:\Users\Emre Durak\Desktop\spordataset"

HORIZONTAL_CLASS_FOLDERS = {
    "bench press",
    "decline bench press",
    "incline bench press",
    "push-up",
    "plank",
    "hip thrust",
    "leg raises",
}


def build_source_roots(dataset_root: str) -> Dict[str, str]:
    return {
        "btc_10s": os.path.join(dataset_root, "verified_data", "verified_data", "data_btc_10s"),
        "crawl_10s": os.path.join(dataset_root, "verified_data", "verified_data", "data_crawl_10s"),
        "kaggle_test": os.path.join(dataset_root, "test", "test"),
    }


def curate_dataset(
    cache_dir: str = DEFAULT_CACHE_DIR,
    dataset_root: str = DEFAULT_DATASET_ROOT,
    min_res: int = 360,
    min_frames: int = 48,
    min_duration: float = 2.0,
    min_pose_ratio: float = 0.70,
    max_jitter: float = 0.35,
    min_per_class: int = 25,
) -> Dict[str, Any]:
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Önbellek klasörü bulunamadı: {cache_dir}")

    npzs = sorted(
        p for p in glob.glob(os.path.join(cache_dir, "*.npz"))
        if not os.path.basename(p).endswith(".tmp.npz")
    )
    if not npzs:
        raise RuntimeError(f"Önbellekte hiç .npz dosyası bulunamadı: {cache_dir}")

    src_roots = build_source_roots(dataset_root)

    official_test_count = 0
    per_class_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    reason_counts: Counter = Counter()

    for npz_path in npzs:
        cache_key = os.path.splitext(os.path.basename(npz_path))[0]
        try:
            with np.load(npz_path, allow_pickle=False) as d:
                split_str = str(d["split"])
                if split_str == "official_test":
                    official_test_count += 1
                    continue

                feats = np.asarray(d["features"], dtype=np.float32)
                source_str = str(d["source"])
                folder_str = str(d["folder"])
                orig_name = str(d["filename"])
                fps = float(d["fps"]) if "fps" in d else 30.0
                fps = fps if 5.0 <= fps <= 120.0 else 30.0
                n_frames = int(d["n_frames"]) if "n_frames" in d else int(feats.shape[0])
                valid_pose_ratio = float(d["valid_pose_ratio"]) if "valid_pose_ratio" in d else 1.0
        except Exception as e:
            per_class_items["_corrupt"].append({
                "cache_key": cache_key,
                "filename": os.path.basename(npz_path),
                "folder": "_corrupt",
                "resolution": [0, 0],
                "min_side": 0,
                "n_frames": 0,
                "duration_sec": 0.0,
                "valid_pose_ratio": 0.0,
                "vel_jitter": 999.0,
                "reasons": [f"corrupt_npz:{type(e).__name__}"],
            })
            reason_counts["corrupt_npz"] += 1
            continue

        base_dir = src_roots.get(source_str, "")
        vp = os.path.join(base_dir, folder_str, orig_name) if base_dir else ""
        w, h = 0, 0
        if vp and os.path.exists(vp):
            cap = cv2.VideoCapture(vp)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        min_side = min(w, h) if (w > 0 and h > 0) else 0

        dur = float(n_frames) / max(1.0, fps)
        vel_jitter = float(np.mean(np.abs(feats[:, 5:10]))) if (feats.ndim == 2 and feats.shape[0] > 0 and feats.shape[1] >= 10) else 0.0
        ang_std = float(np.mean(np.std(feats[:, :5], axis=0))) if (feats.ndim == 2 and feats.shape[0] > 1 and feats.shape[1] >= 5) else 0.0
        motion_mean = float(np.mean(feats[:, 31])) if (feats.ndim == 2 and feats.shape[0] > 0 and feats.shape[1] > 31) else 1.0

        reasons: List[str] = []
        if min_side > 0 and min_side < min_res:
            reasons.append("tiny_res")
        if n_frames < min_frames or dur < min_duration:
            reasons.append("too_short")
        if valid_pose_ratio < min_pose_ratio:
            reasons.append("low_pose_ratio")
        if vel_jitter > max_jitter:
            reasons.append("high_jitter")
        is_plank = "plank" in folder_str.lower()
        if (not is_plank) and (ang_std < 0.015 and motion_mean < 0.015):
            reasons.append("static_non_plank")

        for r in reasons:
            reason_counts[r] += 1

        per_class_items[folder_str].append({
            "cache_key": cache_key,
            "filename": f"{source_str}/{folder_str}/{orig_name}",
            "folder": folder_str,
            "resolution": [w, h],
            "min_side": min_side,
            "n_frames": n_frames,
            "duration_sec": round(dur, 2),
            "valid_pose_ratio": round(valid_pose_ratio, 4),
            "vel_jitter": round(vel_jitter, 4),
            "reasons": reasons,
        })

    rejected_videos: List[Dict[str, Any]] = []
    rejected_cache_keys: List[str] = []
    horizontal_clean_keys: List[str] = []
    per_class_summary: Dict[str, Dict[str, int]] = {}
    sub_480p_kept_count = 0
    total_train_pool = 0
    kept_train_pool = 0

    for folder_str in sorted(per_class_items.keys()):
        items = per_class_items[folder_str]
        total_train_pool += len(items)

        clean = [it for it in items if len(it["reasons"]) == 0]
        flagged = [it for it in items if len(it["reasons"]) > 0]

        # Güvenlik tabanı: sınıf sayısı min_per_class altına düşecekse en az sorunlu klipleri koru
        if len(clean) < min_per_class and flagged:
            need = min(len(flagged), min_per_class - len(clean))
            flagged_sorted = sorted(
                flagged,
                key=lambda x: (len(x["reasons"]), -x["valid_pose_ratio"], x["vel_jitter"]),
            )
            rescued = flagged_sorted[:need]
            final_rejected = flagged_sorted[need:]
            final_kept = clean + rescued
        else:
            final_kept = clean
            final_rejected = flagged

        kept_train_pool += len(final_kept)
        per_class_summary[folder_str] = {
            "total": len(items),
            "kept": len(final_kept),
            "rejected": len(final_rejected),
        }

        is_horiz = folder_str.strip().lower() in HORIZONTAL_CLASS_FOLDERS
        for it in final_kept:
            if 0 < it["min_side"] < 480:
                sub_480p_kept_count += 1
            if is_horiz:
                horizontal_clean_keys.append(it["cache_key"])

        for it in final_rejected:
            rejected_cache_keys.append(it["cache_key"])
            rejected_videos.append({
                "cache_key": it["cache_key"],
                "filename": it["filename"],
                "folder": it["folder"],
                "resolution": it["resolution"],
                "duration_sec": it["duration_sec"],
                "valid_pose_ratio": it["valid_pose_ratio"],
                "vel_jitter": it["vel_jitter"],
                "reasons": it["reasons"],
            })

    rejected_cache_keys.sort()
    horizontal_clean_keys.sort()

    manifest = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "criteria": {
            "min_res": int(min_res),
            "min_frames": int(min_frames),
            "min_duration": float(min_duration),
            "min_pose_ratio": float(min_pose_ratio),
            "max_jitter": float(max_jitter),
            "min_per_class": int(min_per_class),
        },
        "summary": {
            "total_train_pool": int(total_train_pool),
            "kept_train_pool": int(kept_train_pool),
            "rejected_train_pool": int(len(rejected_cache_keys)),
            "official_test_count": int(official_test_count),
            "reason_counts": dict(reason_counts),
            "sub_480p_kept_count": int(sub_480p_kept_count),
            "horizontal_clean_count": int(len(horizontal_clean_keys)),
        },
        "per_class_summary": per_class_summary,
        "rejected_cache_keys": rejected_cache_keys,
        "rejected_videos": rejected_videos,
        "horizontal_clean_keys": horizontal_clean_keys,
    }

    out_path = os.path.join(cache_dir, "quality_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Katman 2 Veri Seti Kalite Denetimi ve Ayıklama")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Önbellek klasörü (.npz)")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="Ham/verified veri seti kök klasörü")
    parser.add_argument("--min-res", type=int, default=360, help="Minimum kısa kenar piksel çözünürlüğü")
    parser.add_argument("--min-frames", type=int, default=48, help="Minimum kare sayısı")
    parser.add_argument("--min-duration", type=float, default=2.0, help="Minimum video süresi (saniye)")
    parser.add_argument("--min-pose-ratio", type=float, default=0.70, help="Minimum sporcu tespit oranı (0-1)")
    parser.add_argument("--max-jitter", type=float, default=0.35, help="Maksimum ortalama açısal hız sıçraması")
    parser.add_argument("--min-per-class", type=int, default=25, help="Sınıf başına korunacak minimum klip tabanı")
    args = parser.parse_args()

    manifest = curate_dataset(
        cache_dir=args.cache_dir,
        dataset_root=args.dataset_root,
        min_res=args.min_res,
        min_frames=args.min_frames,
        min_duration=args.min_duration,
        min_pose_ratio=args.min_pose_ratio,
        max_jitter=args.max_jitter,
        min_per_class=args.min_per_class,
    )

    s = manifest["summary"]
    print("=" * 78)
    print("VERİ SETİ KALİTE DENETİMİ VE AYIKLAMA RAPORU (v6.2)")
    print("=" * 78)
    print(f"Eğitim Havuzu (train_pool) : {s['total_train_pool']} -> {s['kept_train_pool']} korundu "
          f"({s['rejected_train_pool']} bozuk klip ayıklandı)")
    print(f"Resmi Test Seti (korunan)  : {s['official_test_count']} klip (hiç dokunulmadı)")
    print(f"Sebep Dağılımı (ham uyarı) : {s['reason_counts']}")
    print(f"Korunan <480p (360-479p)   : {s['sub_480p_kept_count']} klip (bilgi notu)")
    print(f"Yatay/Eğimli Temiz Klip    : {s['horizontal_clean_count']} klip (v6.2 yeniden çıkarım adayı)")
    print("-" * 78)
    for cls_name, cs in manifest["per_class_summary"].items():
        if cs["rejected"] > 0:
            print(f"  {cls_name:24s}: {cs['total']:3d} -> {cs['kept']:3d} (ayıklanan: {cs['rejected']})")
    print("-" * 78)
    print(f"Manifest kaydedildi: {os.path.join(args.cache_dir, 'quality_manifest.json')}")


if __name__ == "__main__":
    main()
