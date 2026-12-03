#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
v6.0 Toplu Veri Seti Pose ve Biyomekanik Öznitelik Çıkarıcı (0 Token — Yerel Çalışır)
Hazırlayan: Emre Durak (Öğrenci No: 232511049) — Kırşehir Ahi Evran Üniversitesi

Özellikler:
1. Veri sızıntısını önlemek amacıyla yalnızca doğrulanmış kesitleri (verified_data/data_btc_10s,
   verified_data/data_crawl_10s) eğitim havuzu olarak, test/test klasörünü ise bağımsız resmi
   test seti olarak tarar (raw_data hariç tutulur).
2. Her video için SHA-1 tabanlı benzersiz önbellek anahtarı üretir ve atomik .npz yazar;
   elektrik kesintisi veya durdurma sonrasında kaldığı yerden devam eder (Checkpoint / Resume).
3. Windows çoklu süreç (ProcessPoolExecutor) güvenliğiyle işçi başına tek seferlik
   YOLOv11-Pose + MediaPipe füzyon motoru başlatır ve thread çakışmasını önler.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from kas_analiz_sistemi import (  # noqa: E402
    EXERCISE_CLASSES,
    EXERCISE_FOLDER_TO_ID,
    EXERCISE_SHORT_NAMES,
    PoseAndKinematicPipeline,
    extract_biomechanical_feature_matrix,
)

DEFAULT_DATASET_DIR = r"C:\Users\Emre Durak\Desktop\spordataset"
DEFAULT_CACHE_DIR = os.path.join(SCRIPT_DIR, "dataset_cache_v6")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

_WORKER_PIPELINE: Optional[PoseAndKinematicPipeline] = None
_WORKER_POSE_STRIDE: int = 2


def _init_worker(engine_mode: str, pose_stride: int) -> None:
    """Her işçi süreçte tek seferlik pose motorunu başlatır ve thread çakışmasını önler."""
    global _WORKER_PIPELINE, _WORKER_POSE_STRIDE
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    _WORKER_POSE_STRIDE = max(1, int(pose_stride))
    _WORKER_PIPELINE = PoseAndKinematicPipeline(
        visibility_threshold=0.75,
        frame_skip=1,
        engine_mode=engine_mode,
        load_ml=False,
    )


def _compute_cache_key(split: str, source: str, folder: str, filename: str) -> str:
    raw = f"{split}|{source}|{folder}|{filename}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _resolve_subroot(base_dir: str, candidates: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    """İç içe klasör yapısını (verified_data/verified_data/... veya verified_data/...) esnek çözer."""
    found: List[Tuple[str, str, str]] = []
    for rel_path, split_name, source_name in candidates:
        full = os.path.join(base_dir, rel_path)
        if os.path.isdir(full):
            found.append((full, split_name, source_name))
    return found


def discover_dataset_videos(dataset_dir: str) -> List[Dict[str, Any]]:
    """
    Sızıntısız kaynaklardan (verified_data + test/test) 22 egzersiz sınıfına ait videoları toplar.
    raw_data ve spordataset2 bilinçli olarak hariç tutulur.
    """
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Veri seti klasörü bulunamadı: {dataset_dir}")

    sources: List[Tuple[str, str, str]] = []

    btc_dirs = _resolve_subroot(dataset_dir, [
        (os.path.join("verified_data", "verified_data", "data_btc_10s"), "train_pool", "btc_10s"),
        (os.path.join("verified_data", "data_btc_10s"), "train_pool", "btc_10s"),
    ])
    if btc_dirs:
        sources.append(btc_dirs[0])

    crawl_dirs = _resolve_subroot(dataset_dir, [
        (os.path.join("verified_data", "verified_data", "data_crawl_10s"), "train_pool", "crawl_10s"),
        (os.path.join("verified_data", "data_crawl_10s"), "train_pool", "crawl_10s"),
    ])
    if crawl_dirs:
        sources.append(crawl_dirs[0])

    test_dirs = _resolve_subroot(dataset_dir, [
        (os.path.join("test", "test"), "official_test", "kaggle_test"),
        ("test", "official_test", "kaggle_test"),
    ])
    if test_dirs:
        sources.append(test_dirs[0])

    items: List[Dict[str, Any]] = []
    for root_dir, split_name, source_name in sources:
        for class_dir in sorted(os.listdir(root_dir)):
            full_class_dir = os.path.join(root_dir, class_dir)
            if not os.path.isdir(full_class_dir):
                continue
            folder_key = class_dir.strip().lower()
            label_id = EXERCISE_FOLDER_TO_ID.get(folder_key)
            if label_id is None:
                continue
            for fname in sorted(os.listdir(full_class_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in VIDEO_EXTS:
                    continue
                fpath = os.path.join(full_class_dir, fname)
                key = _compute_cache_key(split_name, source_name, folder_key, fname)
                items.append({
                    "key": key,
                    "path": fpath,
                    "split": split_name,
                    "source": source_name,
                    "folder": folder_key,
                    "filename": fname,
                    "label_id": int(label_id),
                })
    return items


def _extract_single_video(task: Dict[str, Any]) -> Dict[str, Any]:
    """Tek bir videodan YOLOv11 + MediaPipe füzyonuyla (N, 32) öznitelik çıkarır ve atomik .npz yazar."""
    global _WORKER_PIPELINE, _WORKER_POSE_STRIDE
    assert _WORKER_PIPELINE is not None

    key = task["key"]
    video_path = task["path"]
    cache_dir = task["cache_dir"]
    out_path = os.path.join(cache_dir, f"{key}.npz")
    tmp_path = os.path.join(cache_dir, f"{key}.tmp.npz")

    if os.path.exists(out_path) and not task.get("force", False):
        return {"key": key, "status": "cached", "label_id": task["label_id"], "split": task["split"]}

    _WORKER_PIPELINE.subject_agent.reset()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"key": key, "status": "error_open", "label_id": task["label_id"], "split": task["split"], "path": video_path}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    raw_kps: List[Optional[List[Tuple[int, float, float, float, float]]]] = []
    aspect_hw = 1.7778
    idx = 0
    sampled_count = 0
    valid_model_frames = 0
    stride = _WORKER_POSE_STRIDE

    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break
            frame = _WORKER_PIPELINE._ensure_upright(raw_frame)
            fh, fw = frame.shape[:2]
            aspect_hw = float(fh) / max(1.0, float(fw))

            if idx % stride == 0:
                sampled_count += 1
                kp = _WORKER_PIPELINE.extract_fused_frame_keypoints(frame)
                if kp is not None:
                    valid_model_frames += 1
                raw_kps.append(kp)
            else:
                raw_kps.append(None)
            idx += 1
    finally:
        cap.release()

    n_frames = len(raw_kps)
    valid_pose_ratio = float(valid_model_frames / max(1, sampled_count))

    if n_frames < 12 or valid_model_frames < 4 or valid_pose_ratio < 0.25:
        return {
            "key": key,
            "status": "skipped_low_pose",
            "label_id": task["label_id"],
            "split": task["split"],
            "n_frames": n_frames,
            "valid_pose_ratio": round(valid_pose_ratio, 3),
        }

    all_kps = _WORKER_PIPELINE._smooth_and_interpolate_keypoints(raw_kps, n_frames, fps)
    feats = extract_biomechanical_feature_matrix(
        all_kps,
        angles_dict=None,
        fps=fps,
        aspect_hw=aspect_hw,
    )

    if feats.shape[0] < 12 or not np.isfinite(feats).all():
        return {
            "key": key,
            "status": "skipped_nan",
            "label_id": task["label_id"],
            "split": task["split"],
        }

    with open(tmp_path, "wb") as f:
        np.savez_compressed(
            f,
            features=feats.astype(np.float32),
            label_id=np.int64(task["label_id"]),
            split=np.str_(task["split"]),
            source=np.str_(task["source"]),
            folder=np.str_(task["folder"]),
            filename=np.str_(task["filename"]),
            fps=np.float32(fps),
            aspect_hw=np.float32(aspect_hw),
            n_frames=np.int64(n_frames),
            valid_pose_ratio=np.float32(valid_pose_ratio),
        )
    os.replace(tmp_path, out_path)

    return {
        "key": key,
        "status": "ok",
        "label_id": task["label_id"],
        "split": task["split"],
        "n_frames": n_frames,
        "valid_pose_ratio": round(valid_pose_ratio, 3),
    }


def _select_balanced_subset(items: List[Dict[str, Any]], max_videos: int) -> List[Dict[str, Any]]:
    """--max-videos verildiğinde hem train_pool hem official_test içinden dengeli örnek seçer."""
    if max_videos <= 0 or max_videos >= len(items):
        return items
    selected: List[Dict[str, Any]] = []
    by_split_cls: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for it in items:
        by_split_cls.setdefault((it["split"], it["label_id"]), []).append(it)
    keys = sorted(by_split_cls.keys())
    pos = 0
    while len(selected) < max_videos and any(by_split_cls.values()):
        added = False
        for k in keys:
            bucket = by_split_cls[k]
            if pos < len(bucket):
                selected.append(bucket[pos])
                added = True
                if len(selected) >= max_videos:
                    break
        if not added:
            break
        pos += 1
    return selected


def _build_manifest(cache_dir: str, skipped_records: List[Dict[str, Any]], elapsed_sec: float) -> Dict[str, Any]:
    npz_files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    split_counts: Counter = Counter()
    class_counts: Counter = Counter()
    source_counts: Counter = Counter()
    total_frames = 0

    for fname in npz_files:
        fpath = os.path.join(cache_dir, fname)
        try:
            with np.load(fpath, allow_pickle=False) as d:
                lbl = int(d["label_id"])
                spl = str(d["split"])
                src = str(d["source"])
                nf = int(d["n_frames"])
            split_counts[spl] += 1
            class_counts[lbl] += 1
            source_counts[src] += 1
            total_frames += nf
        except Exception:
            continue

    manifest = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(elapsed_sec, 2),
        "cached_videos": len(npz_files),
        "total_cached_frames": int(total_frames),
        "split_counts": dict(split_counts),
        "source_counts": dict(source_counts),
        "class_counts": {
            EXERCISE_SHORT_NAMES[k]: int(class_counts.get(k, 0))
            for k in range(len(EXERCISE_CLASSES))
        },
        "skipped_count": len(skipped_records),
        "skipped_summary": dict(Counter(r.get("status", "unknown") for r in skipped_records)),
    }
    manifest_path = os.path.join(cache_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def _set_windows_keep_awake(enable: bool) -> None:
    """Windows'ta uzun yerel işlem sırasında sistemin uykuya geçmesini engeller."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000001 if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="v6.0 Toplu Pose & Biyomekanik Öznitelik Çıkarıcı")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Kaggle spordataset ana klasörü")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Öznitelik .npz önbellek klasörü")
    parser.add_argument("--engine", default="HYBRID", choices=["HYBRID", "YOLO", "MEDIAPIPE"], help="Poz çıkarım motoru")
    parser.add_argument("--pose-stride", type=int, default=2, help="Her kaç karede bir derin poz çıkarımı yapılacağı")
    parser.add_argument("--workers", type=int, default=6, help="Paralel işçi süreç sayısı")
    parser.add_argument("--max-videos", type=int, default=0, help="Test için maksimum video sayısı (0 = tümü)")
    parser.add_argument("--reextract-folders", default="", help="Yeniden çıkarılacak virgülle ayrılmış küçük harf klasör adları")
    parser.add_argument("--reextract-test", action="store_true", help="Tüm official_test videolarını zorla yeniden çıkar")
    args = parser.parse_args()

    _set_windows_keep_awake(True)
    try:
        os.makedirs(args.cache_dir, exist_ok=True)
        # Yarım kalmış geçici dosyaları temizle
        for fn in os.listdir(args.cache_dir):
            if fn.endswith(".tmp.npz"):
                try:
                    os.remove(os.path.join(args.cache_dir, fn))
                except Exception:
                    pass

        all_items = discover_dataset_videos(args.dataset_dir)
        if args.max_videos > 0:
            all_items = _select_balanced_subset(all_items, args.max_videos)

        reextract_set = {x.strip().lower() for x in args.reextract_folders.split(",") if x.strip()}
        pending: List[Dict[str, Any]] = []
        already_cached = 0
        forced_cnt = 0
        for it in all_items:
            it["cache_dir"] = args.cache_dir
            force_it = (it["folder"] in reextract_set) or (args.reextract_test and it["split"] == "official_test")
            out_path = os.path.join(args.cache_dir, f"{it['key']}.npz")
            if os.path.exists(out_path) and not force_it:
                already_cached += 1
            else:
                if force_it:
                    it["force"] = True
                    forced_cnt += 1
                pending.append(it)

        print("=" * 92)
        print("KAS ANALİZ SİSTEMİ v6.3 — TOPLU ÖZNİTELİK ÇIKARICI (CHECKPOINT / RESUME DESTEKLİ)")
        print("=" * 92)
        print(f"Veri Seti Klasörü : {args.dataset_dir}")
        print(f"Önbellek Klasörü  : {args.cache_dir}")
        print(f"Motor / Stride    : {args.engine} | pose_stride={args.pose_stride} | workers={args.workers}")
        print(f"Toplam Video      : {len(all_items)} (Hazır: {already_cached} | Yeniden Çıkarılacak: {forced_cnt} | İşlenecek: {len(pending)})")
        print("-" * 92)

        t0 = time.time()
        status_counter: Counter = Counter()
        skipped_records: List[Dict[str, Any]] = []

        if pending:
            workers = max(1, min(int(args.workers), len(pending)))
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(args.engine, args.pose_stride),
            ) as ex:
                futures = [ex.submit(_extract_single_video, item) for item in pending]
                done_n = 0
                total_n = len(futures)
                for fut in as_completed(futures):
                    done_n += 1
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {"status": f"exception:{type(exc).__name__}"}
                    st = res.get("status", "unknown")
                    status_counter[st] += 1
                    if st not in ("ok", "cached"):
                        skipped_records.append(res)

                    if done_n % 5 == 0 or done_n == total_n or done_n <= 3:
                        elapsed = max(0.1, time.time() - t0)
                        rate = done_n / elapsed
                        eta_min = ((total_n - done_n) / max(1e-4, rate)) / 60.0
                        print(
                            f"[{done_n:4d}/{total_n}] ok={status_counter['ok']} skip={sum(v for k, v in status_counter.items() if k not in ('ok', 'cached'))} "
                            f"| Hız: {rate:.2f} vid/sn | Kalan ETA: {eta_min:.1f} dk",
                            flush=True,
                        )
        else:
            print("Tüm videolar zaten önbellekte hazır — çıkarım adımı anında tamamlandı.")

        elapsed_total = time.time() - t0
        manifest = _build_manifest(args.cache_dir, skipped_records, elapsed_total)
        print("-" * 92)
        print(
            f"TAMAMLANDI ({elapsed_total:.1f} sn) | Önbellekteki Geçerli Video: {manifest['cached_videos']} "
            f"| Toplam Kare: {manifest['total_cached_frames']:,}"
        )
        print(f"Split Dağılımı   : {manifest['split_counts']}")
        print(f"Kaynak Dağılımı  : {manifest['source_counts']}")
        if skipped_records:
            print(f"Atlanan Videolar : {manifest['skipped_summary']}")
        print(f"Manifest Kaydedildi: {os.path.join(args.cache_dir, 'manifest.json')}")
    finally:
        _set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
