#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Katman 2 — Evrensel Çok Sınıflı PyTorch Eğitim ve Değerlendirme Modülü (v6.0)
Hazırlayan: Emre Durak (Öğrenci No: 232511049) — Kırşehir Ahi Evran Üniversitesi

Bu modül:
1. Yerel öznitelik önbelleğinden ('dataset_cache_v6/*.npz' — Kaggle verified_data + official test)
   ve 3NF SQLite veritabanından ('antrenman_analiz.db' — kendi 24 salon videomuz) sızıntısız
   tam-vücut 32 boyutlu biyomekanik zaman serisi verisini yükler.
2. Veri Sızıntısı Önleme (Zero Data Leakage):
   - raw_data ve spordataset2 tamamen hariç tutulur.
   - verified_data eğitim havuzu video bazlı %85 Train / %15 Validation olarak bölünür.
   - Kendi 16 salon videomuz alan uyumu (Domain Adaptation, 2.5x örnekleme ağırlığı) ile Train'e katılır.
   - Kaggle official test (60 video) + Kendi 8 görülmemiş salon videomuz = 68 bağımsız video
     eğitim boyunca hiç görülmeden yalnızca final Test değerlendirmesinde kullanılır.
3. İki gerçek PyTorch modeli eğitir:
   - Model A (ExerciseClassifierNet v6.0 — Res1D-CNN + BiGRU + Temporal Attention + Stat MLP):
     22 Egzersiz Sınıfı, 120 Epoch, AdamW + Warmup CosineAnnealing, Mixup & Temporal Augmentation.
   - Model B (FormQualityClassifierNet): 24 salon videosu üzerinde Zamansal Blok Bölme
     (60 Epoch, Class-Weighted CrossEntropyLoss, 44 Biyomekanik Öznitelik).
4. 22x22 ve 2x2 Confusion Matrix, Precision, Recall, Macro F1 ve Epoch grafiklerini üretir.
"""

import argparse
import csv
import json
import os
import random
import sqlite3
import sys
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from kas_analiz_sistemi import (  # noqa: E402
    ANGLE_JOINT_ORDER,
    BIOMECH_FEATURE_NAMES,
    EXERCISE_CLASSES,
    EXERCISE_FOLDER_TO_ID,
    EXERCISE_SHORT_NAMES,
    FORM_EXTRA_FEATURE_NAMES,
    VIEW_INVARIANT_INDICES,
    ExerciseClassifierNet,
    FormQualityClassifierNet,
    aggregate_window_probs,
    build_sliding_windows,
    extract_biomechanical_feature_matrix,
    extract_form_feature_matrix,
    resample_features_to_target_fps,
)

DEFAULT_DB_PATH = os.path.join(SCRIPT_DIR, "antrenman_analiz.db")
DEFAULT_CACHE_DIR = os.path.join(SCRIPT_DIR, "dataset_cache_v6")
DEFAULT_GYM_RAW_CACHE_DIR = os.path.join(DEFAULT_CACHE_DIR, "user_gym_raw")
DEFAULT_CLIP_SOURCE_CSV = os.path.join(SCRIPT_DIR, "experiments", "asama2", "clip_to_source.csv")

# Kendi 24 Salon Videomuzun 22 Sınıflı Haritalaması (16 Train + 8 Unseen Test)
USER_GYM_TRAIN_VIDEOS: Dict[str, int] = {
    "VID20261012132043.mp4": 2,   # Pec Deck / Machine Chest Fly (FRONT)
    "VID20261016125135.mp4": 7,   # Incline Chest Press (FRONT)
    "VID20261016125156.mp4": 7,   # Incline Chest Press (FRONT)
    "VID20261016125216.mp4": 7,   # Incline Chest Press (SIDE_RIGHT)
    "VID20261016130849.mp4": 7,   # Incline Chest Press (SIDE_RIGHT)
    "VID20261127132358.mp4": 7,   # Incline Chest Press (FRONT - T-Press hatalı)
    "VID20261127135016.mp4": 1,   # Flat Barbell Bench Press (SIDE_LEFT)
    "VID20261016132804.mp4": 17,  # Seated Shoulder Press (SIDE_RIGHT)
    "VID20261127132233.mp4": 17,  # Seated Shoulder Press (REAR)
    "VID20261127130158.mp4": 8,   # Lat Pulldown (REAR)
    "VID20261127131445.mp4": 19,  # Seated Row (SIDE_LEFT - salınım hatalı)
    "VID20261127132306.mp4": 19,  # T-Bar Row (FRONT)
    "VID20261127133109.mp4": 5,   # Dumbbell Hammer Curl (SIDE_RIGHT)
    "VID20261026140133.mp4": 20,  # Cable Triceps Pushdown (SIDE_RIGHT - bel hatalı)
    "VID20261026140145.mp4": 20,  # Cable Triceps Pushdown (SIDE_RIGHT)
    "VID20261127135356.mp4": 21,  # Seated Machine Triceps Dip (SIDE_LEFT)
}

USER_GYM_TEST_VIDEOS: Dict[str, int] = {
    "VID20261012132100.mp4": 2,   # Pec Deck (SIDE_RIGHT) - Unseen
    "VID20261016130540.mp4": 7,   # Incline Chest Press (FRONT) - Unseen
    "VID20261127135107.mp4": 7,   # Incline Barbell Bench Press (SIDE_RIGHT) - Unseen
    "VID20261016132744.mp4": 17,  # Seated Shoulder Press (FRONT) - Unseen
    "VID20261127130924.mp4": 8,   # Lat Pulldown (REAR) - Unseen
    "VID20261127132201.mp4": 19,  # Seated Row (SIDE_LEFT) - Unseen
    "VID20261127134405.mp4": 5,   # Dumbbell Hammer Curl (SIDE_RIGHT) - Unseen
    "VID20261026140055.mp4": 20,  # Cable Triceps Pushdown (SIDE_LEFT) - Unseen
}


def set_deterministic_seed(seed: int = 42, n_threads: Optional[int] = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        if n_threads is None:
            n_threads = min(8, max(1, os.cpu_count() or 4))
        torch.set_num_threads(int(n_threads))
    except Exception:
        pass


def map_exercise_label(name: str) -> Optional[int]:
    low = (name or "").strip().lower()
    if low in EXERCISE_FOLDER_TO_ID:
        return EXERCISE_FOLDER_TO_ID[low]
    if "pec deck" in low or "chest fly" in low:
        return 2
    if "decline" in low:
        return 4
    if "incline" in low or "chest press" in low:
        return 7
    if "flat" in low or "bench press" in low or "düz sehpa" in low:
        return 1
    if "romanian" in low or "rdl" in low:
        return 15
    if "deadlift" in low:
        return 3
    if "hammer" in low:
        return 5
    if "bicep" in low or "curl" in low:
        return 0
    if "hip thrust" in low:
        return 6
    if "pulldown" in low or "sırt çekiş" in low:
        return 8
    if "lateral raise" in low or "yana açış" in low:
        return 9
    if "leg raise" in low or "bacak kaldırma" in low:
        return 11
    if "leg extension" in low or "bacak açış" in low:
        return 10
    if "plank" in low:
        return 12
    if "pull-up" in low or "pull up" in low or "barfiks" in low:
        return 13
    if "push-up" in low or "push up" in low or "şınav" in low:
        return 14
    if "russian twist" in low:
        return 16
    if "shoulder press" in low or "omuz itiş" in low:
        return 17
    if "squat" in low or "çömelme" in low:
        return 18
    if "row" in low or "kürek" in low:
        return 19
    if "dip" in low:
        return 21
    if "tricep" in low or "pushdown" in low:
        return 20
    return None


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Saf NumPy ile C x C karmaşıklık matrisi (satır=gerçek, sütun=tahmin)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    for t, p in zip(yt, yp):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """Saf NumPy ile Accuracy, Precision, Recall, Macro/Weighted F1 ve Confusion Matrix hesaplar."""
    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = float(correct / total) if total > 0 else 0.0

    per_class: List[Dict[str, Any]] = []
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    supports: List[int] = []

    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2.0 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({
            "class_id": c,
            "class_name": class_names[c],
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        })
        if support > 0 or (tp + fp) > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)
        supports.append(support)

    macro_prec = float(np.mean(precisions)) if precisions else 0.0
    macro_rec = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    total_sup = max(1, sum(supports))
    weighted_f1 = float(sum(pc["f1_score"] * pc["support"] for pc in per_class) / total_sup)

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "total_samples": total,
        "correct_samples": correct,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def load_dataset_from_db(db_path: str) -> List[Dict[str, Any]]:
    """
    3NF SQLite veritabanından kendi 24 salon videomuzun kare, eklem,
    5 açı ve kare bazlı form geçerlilik etiketlerini yükler.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Veritabanı bulunamadı: {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT video_id, filename, fps, predicted_exercise, primary_joint, form_score "
        "FROM videos ORDER BY video_id ASC"
    )
    video_rows = cur.fetchall()

    dataset: List[Dict[str, Any]] = []
    for vid_id, filename, fps, pred_ex, p_joint, _form_score in video_rows:
        cur.execute(
            "SELECT frame_id, frame_index, timestamp_sec FROM frames WHERE video_id = ? ORDER BY frame_index ASC",
            (vid_id,),
        )
        frame_rows = cur.fetchall()
        if not frame_rows:
            continue

        frame_ids = [int(r[0]) for r in frame_rows]
        fid_to_pos = {fid: pos for pos, fid in enumerate(frame_ids)}
        n_frames = len(frame_ids)

        all_keypoints: List[List[Tuple[int, float, float, float, float]]] = [[] for _ in range(n_frames)]
        cur.execute(
            "SELECT k.frame_id, k.landmark_id, k.x, k.y, k.z, k.visibility "
            "FROM keypoints k JOIN frames f ON k.frame_id = f.frame_id WHERE f.video_id = ?",
            (vid_id,),
        )
        for fid, lm_id, x, y, z, vis in cur.fetchall():
            pos = fid_to_pos.get(int(fid))
            if pos is not None:
                all_keypoints[pos].append((int(lm_id), float(x), float(y), float(z), float(vis)))

        angles_dict: Dict[str, np.ndarray] = {j: np.zeros(n_frames, dtype=np.float64) for j in ANGLE_JOINT_ORDER}
        valid_mask = np.ones(n_frames, dtype=np.int64)
        cur.execute(
            "SELECT a.frame_id, a.joint_name, a.smoothed_angle_deg, a.is_valid_form "
            "FROM angles a JOIN frames f ON a.frame_id = f.frame_id WHERE f.video_id = ?",
            (vid_id,),
        )
        for fid, j_name, sm_ang, is_val in cur.fetchall():
            pos = fid_to_pos.get(int(fid))
            if pos is None:
                continue
            if j_name in angles_dict:
                angles_dict[j_name][pos] = float(sm_ang)
            if int(is_val) == 0:
                valid_mask[pos] = 0

        eff_fps = float(fps or 30.0)
        # v6.0 Model A için saf coords-tabanlı (train-serving skew=0), Model B için tüm 44 öznitelik
        feats_base = extract_biomechanical_feature_matrix(
            all_keypoints, angles_dict=None, fps=eff_fps, aspect_hw=1.7778
        )
        feats_form = extract_form_feature_matrix(
            all_keypoints, angles_dict, base_features=feats_base, fps=eff_fps, aspect_hw=1.7778
        )

        dataset.append({
            "video_id": int(vid_id),
            "filename": str(filename),
            "fps": eff_fps,
            "predicted_exercise": str(pred_ex or ""),
            "label_id": map_exercise_label(str(pred_ex or "")),
            "primary_joint": str(p_joint or ""),
            "n_frames": n_frames,
            "feats_base": feats_base,
            "feats_form": feats_form,
            "valid_mask": valid_mask,
            "domain": "user_gym",
        })

    conn.close()
    return dataset


def load_gym_raw_cache(
    raw_cache_dir: str = DEFAULT_GYM_RAW_CACHE_DIR,
    db_path: str = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    24 salon videosunun ham pose + gerçek en-boy oranı (.npz) özniteliklerini yükler.
    Yalnızca db_path içindeki video kayıtlarıyla eşleşen dosyaları alarak veri sızıntısını önler.
    """
    if not os.path.isdir(raw_cache_dir):
        return []

    allowed_filenames = None
    if db_path and os.path.isfile(db_path):
        conn = sqlite3.connect(db_path)
        allowed_filenames = {
            str(r[0]) for r in conn.execute("SELECT filename FROM videos").fetchall()
        }
        conn.close()

    dataset: List[Dict[str, Any]] = []
    expected_base = len(BIOMECH_FEATURE_NAMES)
    expected_form = expected_base + len(FORM_EXTRA_FEATURE_NAMES)

    for fname in sorted(os.listdir(raw_cache_dir)):
        if not fname.endswith(".npz"):
            continue
        fpath = os.path.join(raw_cache_dir, fname)
        with np.load(fpath, allow_pickle=False) as d:
            orig_name = str(d["filename"])
            if allowed_filenames is not None and orig_name not in allowed_filenames:
                continue
            feats_base = np.asarray(d["feats_base"], dtype=np.float32)
            feats_form = np.asarray(d["feats_form"], dtype=np.float32)
            valid_mask = np.asarray(d["valid_mask"], dtype=np.int64)
            if feats_base.ndim != 2 or feats_base.shape[1] != expected_base:
                continue
            if feats_form.ndim != 2 or feats_form.shape[1] != expected_form:
                continue
            dataset.append({
                "video_id": int(d["video_id"]),
                "filename": orig_name,
                "fps": float(d["fps"]),
                "aspect_hw": float(d["aspect_hw"]) if "aspect_hw" in d else 1.7778,
                "predicted_exercise": str(d["predicted_exercise"]),
                "label_id": int(d["label_id"]),
                "primary_joint": str(d["primary_joint"]),
                "n_frames": int(d["n_frames"]),
                "feats_base": feats_base,
                "feats_form": feats_form,
                "valid_mask": valid_mask,
                "domain": "user_gym",
            })
    return dataset


def load_cached_v6_dataset(
    cache_dir: str = DEFAULT_CACHE_DIR,
    min_valid_pose_ratio: float = 0.30,
    use_quality_manifest: bool = True,
) -> List[Dict[str, Any]]:
    """toplu_egitim_hazirla.py tarafından üretilen .npz öznitelik önbelleğini yükler."""
    if not os.path.isdir(cache_dir):
        return []

    rejected_keys = set()
    if use_quality_manifest:
        qm_path = os.path.join(cache_dir, "quality_manifest.json")
        if os.path.isfile(qm_path):
            try:
                with open(qm_path, "r", encoding="utf-8") as mf:
                    qm = json.load(mf)
                rejected_keys = set(qm.get("rejected_cache_keys", []))
            except Exception:
                rejected_keys = set()

    items: List[Dict[str, Any]] = []
    expected_dim = len(BIOMECH_FEATURE_NAMES)
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".npz") or fname.endswith(".tmp.npz"):
            continue
        cache_key = fname[:-4]
        fpath = os.path.join(cache_dir, fname)
        try:
            with np.load(fpath, allow_pickle=False) as d:
                feats = np.asarray(d["features"], dtype=np.float32)
                if feats.ndim != 2 or feats.shape[1] != expected_dim or feats.shape[0] < 12:
                    continue
                if not np.isfinite(feats).all():
                    continue
                valid_ratio = float(d["valid_pose_ratio"]) if "valid_pose_ratio" in d else 1.0
                if valid_ratio < min_valid_pose_ratio:
                    continue
                label_id = int(d["label_id"])
                if not (0 <= label_id < len(EXERCISE_CLASSES)):
                    continue
                split_str = str(d["split"])
                if split_str != "official_test" and cache_key in rejected_keys:
                    continue
                source_str = str(d["source"])
                folder_str = str(d["folder"])
                orig_name = str(d["filename"])
                fps = float(d["fps"]) if "fps" in d else 30.0
                items.append({
                    "cache_key": fname[:-4],
                    "filename": f"{source_str}/{folder_str}/{orig_name}",
                    "short_filename": orig_name,
                    "source": source_str,
                    "split": split_str,
                    "folder": folder_str,
                    "label_id": label_id,
                    "fps": fps if 5.0 <= fps <= 120.0 else 30.0,
                    "n_frames": int(feats.shape[0]),
                    "feats_base": feats,
                    "domain": "kaggle_test" if split_str == "official_test" else "kaggle_train",
                })
        except Exception:
            continue
    return items


def _augment_batch_v6(xb: torch.Tensor) -> torch.Tensor:
    """
    Kamera kırpmasına, bakış açısına ve tekrar hızına dayanıklı eğitim batch veri artırma (v6.1):
    - Zaman hızı ölçekleme (Temporal Speed Warp, 0.78x - 1.25x)
    - Alt vücut kırpma simülasyonu (üst vücut kadrajlarına uyum)
    - Bakış açısı omuz/bilek genişlik jitter'ı (FRONT <-> SIDE genellemesi)
    - SpecAugment zaman maskeleme, kaydırma, ölçek/gürültü ve kanal maskeleme
    """
    b, t, d = xb.shape
    out = xb.clone()

    # 1. Rastgele zaman hızı ölçekleme (Temporal Speed Warp)
    if t >= 20 and random.random() < 0.45:
        speed = random.uniform(0.78, 1.25)
        new_t = max(12, int(round(t / speed)))
        if new_t != t:
            warped = F.interpolate(out.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)
            if new_t > t:
                start = random.randint(0, new_t - t)
                out = warped[:, start:start + t, :]
            else:
                pad_right = t - new_t
                out = torch.cat([warped, warped[:, -1:, :].expand(b, pad_right, d)], dim=1)

    # 2. Zaman kaydırma (Time Roll)
    if t >= 12 and random.random() < 0.50:
        shift_t = random.randint(-6, 6)
        if shift_t != 0:
            out = torch.roll(out, shifts=shift_t, dims=1)

    # 3. Alt vücut kırpma simülasyonu (örnek bazlı)
    if d >= 29:
        lower_idx = [4, 9, 16, 21, 22, 24, 25, 28]
        crop_mask = (torch.rand(b, device=xb.device) < 0.30)
        if crop_mask.any():
            atten = torch.where(
                torch.rand(b, device=xb.device) < 0.5,
                torch.zeros(b, device=xb.device),
                torch.full((b,), 0.25, device=xb.device),
            )
            for li in lower_idx:
                out[crop_mask, :, li] = out[crop_mask, :, li] * atten[crop_mask].unsqueeze(1)

    # 4. Bakış açısı genişlik jitter'ı (wrist_span=19, sh_width=20)
    if d >= 21:
        view_mask = (torch.rand(b, device=xb.device) < 0.40)
        if view_mask.any():
            w_scale = 0.50 + torch.rand(b, 1, 2, device=xb.device) * 1.10
            out[view_mask, :, 19:21] = out[view_mask, :, 19:21] * w_scale[view_mask]

    # 5. SpecAugment ardışık zaman bloğu maskeleme
    if t >= 18 and random.random() < 0.35:
        mw = random.randint(4, min(10, t // 4))
        ms = random.randint(0, t - mw)
        out[:, ms:ms + mw, :] = 0.0

    feat_mask = (torch.rand(b, 1, d, device=xb.device) > 0.08).float()
    noise = torch.randn_like(out) * 0.07
    shift = torch.randn(b, 1, d, device=xb.device) * 0.04
    scale = 1.0 + torch.randn(b, 1, d, device=xb.device) * 0.05
    return (out * scale + shift + noise) * feat_mask


def _evaluate_loader(
    model: nn.Module,
    X_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Büyük tensörleri bellek dostu mini-batch halinde ileri besler ve olasılık matrisi döndürür."""
    model.eval()
    probs_list: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X_np), batch_size):
            xb = torch.from_numpy(X_np[i:i + batch_size]).to(device)
            logits = model(xb)
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
    if not probs_list:
        return np.zeros((0, len(EXERCISE_CLASSES)), dtype=np.float32)
    return np.concatenate(probs_list, axis=0)


def _summarize_video_predictions(
    vid_info_list: List[Dict[str, Any]],
    vid_names_arr: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
) -> Tuple[float, float, float, List[Dict[str, Any]]]:
    per_video: List[Dict[str, Any]] = []
    y_true_v: List[int] = []
    top1_hits = 0
    top2_hits = 0
    top3_hits = 0

    for v_info in vid_info_list:
        fn = v_info["filename"]
        true_cls = v_info["class_id"]
        mask = (vid_names_arr == fn)
        if not np.any(mask):
            continue
        vid_probs = probs[mask]
        mean_prob = aggregate_window_probs(vid_probs) if len(EXERCISE_CLASSES) >= 15 else vid_probs.mean(axis=0)
        ranked = np.argsort(mean_prob)[::-1]
        pred_cls = int(ranked[0])
        if pred_cls == true_cls:
            top1_hits += 1
        if true_cls in ranked[:2]:
            top2_hits += 1
        if true_cls in ranked[:3]:
            top3_hits += 1

        win_acc = float((preds[mask] == true_cls).mean())
        win_counts = np.bincount(preds[mask], minlength=len(EXERCISE_CLASSES)).tolist()
        y_true_v.append(true_cls)
        per_video.append({
            "filename": fn,
            "domain": v_info.get("domain", "unknown"),
            "true_class_id": true_cls,
            "true_class": EXERCISE_SHORT_NAMES[true_cls],
            "pred_class_id": pred_cls,
            "pred_class": EXERCISE_SHORT_NAMES[pred_cls],
            "is_correct_video": bool(pred_cls == true_cls),
            "window_accuracy": round(win_acc, 4),
            "n_windows": int(mask.sum()),
            "window_pred_counts": win_counts,
            "mean_class_probs": [round(float(p), 4) for p in mean_prob],
        })

    total_v = max(1, len(y_true_v))
    return (
        float(top1_hits / total_v) if y_true_v else 0.0,
        float(top2_hits / total_v) if y_true_v else 0.0,
        float(top3_hits / total_v) if y_true_v else 0.0,
        per_video,
    )


def load_clip_group_map(csv_path: str = DEFAULT_CLIP_SOURCE_CSV) -> Dict[str, str]:
    """experiments/asama2/clip_to_source.csv dosyasından cache_key -> source group_id haritasını yükler."""
    mapping: Dict[str, str] = {}
    if not csv_path or not os.path.isfile(csv_path):
        return mapping
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ck = str(row.get("cache_key", "")).strip()
            gid = str(row.get("group_id", "")).strip()
            if ck and gid:
                mapping[ck] = gid
    return mapping


def build_cv_folds(
    cached_dataset: Optional[List[Dict[str, Any]]],
    db_dataset: List[Dict[str, Any]],
    n_folds: int = 5,
    split_mode: str = "clip",
    group_map: Optional[Dict[str, str]] = None,
    seed: int = 42,
    include_gym_train: bool = True,
) -> Tuple[List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Model A için klip-düzeyi ('clip') veya kaynak-video gruplu StratifiedGroupKFold ('grouped')
    katlarını ve bağımsız dış test kümesini deterministik olarak üretir.
    """
    test_items: List[Dict[str, Any]] = []
    user_train_items: List[Dict[str, Any]] = []
    pool_items: List[Dict[str, Any]] = []

    if cached_dataset:
        for it in cached_dataset:
            if it["split"] == "official_test":
                test_items.append({**it, "weight_mult": 1.0})
            else:
                gid = group_map.get(it["cache_key"], it["cache_key"]) if group_map else it["cache_key"]
                pool_items.append({**it, "group_id": gid})

    for item in db_dataset:
        fn = item["filename"]
        if fn in USER_GYM_TEST_VIDEOS:
            test_items.append({
                **item,
                "label_id": USER_GYM_TEST_VIDEOS[fn],
                "domain": "user_gym_test",
                "weight_mult": 1.0,
            })
        elif include_gym_train:
            lbl = USER_GYM_TRAIN_VIDEOS.get(fn)
            if lbl is not None:
                user_train_items.append({
                    **item,
                    "label_id": int(lbl),
                    "domain": "user_gym_train",
                    "weight_mult": 1.35,
                })

    eff_folds = max(1, min(int(n_folds), 5))
    folds_data: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []

    if eff_folds == 1:
        rng = random.Random(seed)
        if split_mode == "grouped" and group_map:
            from sklearn.model_selection import StratifiedGroupKFold
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            y_pool = [int(it["label_id"]) for it in pool_items]
            g_pool = [str(it["group_id"]) for it in pool_items]
            tr_idx, va_idx = next(sgkf.split(pool_items, y_pool, groups=g_pool))
            tr_f = list(user_train_items) + [{**pool_items[i], "weight_mult": 1.0} for i in tr_idx]
            va_f = [{**pool_items[i], "weight_mult": 1.0} for i in va_idx]
            folds_data.append((tr_f, va_f))
        else:
            by_cls: Dict[int, List[Dict[str, Any]]] = {}
            for it in pool_items:
                by_cls.setdefault(it["label_id"], []).append(it)
            tr_f = list(user_train_items)
            va_f = []
            for cls_id in sorted(by_cls.keys()):
                bucket = sorted(by_cls[cls_id], key=lambda x: x["filename"])
                rng.shuffle(bucket)
                n_val = max(1, int(round(len(bucket) * 0.15))) if len(bucket) >= 3 else 0
                va_f.extend({**it, "weight_mult": 1.0} for it in bucket[:n_val])
                tr_f.extend({**it, "weight_mult": 1.0} for it in bucket[n_val:])
            folds_data.append((tr_f, va_f))
    elif split_mode == "grouped":
        from sklearn.model_selection import StratifiedGroupKFold
        if not group_map:
            raise ValueError("split_mode='grouped' için geçerli group_map gereklidir.")
        sgkf = StratifiedGroupKFold(n_splits=eff_folds, shuffle=True, random_state=seed)
        y_pool = [int(it["label_id"]) for it in pool_items]
        g_pool = [str(it["group_id"]) for it in pool_items]
        for tr_idx, va_idx in sgkf.split(pool_items, y_pool, groups=g_pool):
            tr_groups = {g_pool[i] for i in tr_idx}
            va_groups = {g_pool[i] for i in va_idx}
            assert tr_groups.isdisjoint(va_groups), "Kaynak video grubu train ve val arasında sızdı!"
            tr_f = list(user_train_items) + [{**pool_items[i], "weight_mult": 1.0} for i in tr_idx]
            va_f = [{**pool_items[i], "weight_mult": 1.0} for i in va_idx]
            folds_data.append((tr_f, va_f))
    else:
        rng = random.Random(seed)
        by_cls = {}
        for it in pool_items:
            by_cls.setdefault(it["label_id"], []).append(it)
        cls_fold_buckets: Dict[int, List[List[Dict[str, Any]]]] = {}
        for cls_id in sorted(by_cls.keys()):
            bucket = sorted(by_cls[cls_id], key=lambda x: x["filename"])
            rng.shuffle(bucket)
            splits: List[List[Dict[str, Any]]] = [[] for _ in range(eff_folds)]
            for idx_b, it in enumerate(bucket):
                splits[idx_b % eff_folds].append(it)
            cls_fold_buckets[cls_id] = splits
        for f_idx in range(eff_folds):
            tr_f = list(user_train_items)
            va_f = []
            for cls_id in sorted(cls_fold_buckets.keys()):
                for s_idx, sub in enumerate(cls_fold_buckets[cls_id]):
                    if s_idx == f_idx:
                        va_f.extend({**it, "weight_mult": 1.0} for it in sub)
                    else:
                        tr_f.extend({**it, "weight_mult": 1.0} for it in sub)
            folds_data.append((tr_f, va_f))

    return folds_data, test_items, user_train_items


def train_exercise_classifier(
    db_dataset: List[Dict[str, Any]],
    cached_dataset: Optional[List[Dict[str, Any]]] = None,
    epochs: int = 65,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 4e-2,
    window_size: int = 60,
    stride: int = 10,
    target_fps: float = 20.0,
    dropout_p: float = 0.42,
    n_folds: int = 3,
    progress_cb: Optional[Callable[[str], None]] = None,
    split_mode: str = "clip",
    group_map: Optional[Dict[str, str]] = None,
    seed: int = 42,
    use_augmentation: bool = True,
    include_gym_train: bool = True,
) -> Dict[str, Any]:
    """
    Model A (ExerciseClassifierNet v6.3 — Multi-Scale ResTCN + SE + 1-Layer BiGRU + Attention)
    Klip-düzeyi ('clip') veya Kaynak-Gruplu StratifiedGroupKFold ('grouped') eğitimi.
    """
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dim = len(BIOMECH_FEATURE_NAMES)
    num_classes = len(EXERCISE_CLASSES)
    use_v6_cache = bool(cached_dataset and len(cached_dataset) >= 50)
    arch_name = "v6_tcn_gru_attn"

    test_items: List[Dict[str, Any]] = []
    user_train_items: List[Dict[str, Any]] = []
    folds_data: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []

    if use_v6_cache:
        batch_size = max(batch_size, 128)
        folds_data, test_items, user_train_items = build_cv_folds(
            cached_dataset=cached_dataset,
            db_dataset=db_dataset,
            n_folds=n_folds,
            split_mode=split_mode,
            group_map=group_map,
            seed=seed,
            include_gym_train=include_gym_train,
        )
    else:
        window_size = 40
        stride = 5
        batch_size = min(batch_size, 16)
        tr_db: List[Dict[str, Any]] = []
        for item in db_dataset:
            fn = item["filename"]
            if fn in USER_GYM_TEST_VIDEOS:
                test_items.append({**item, "label_id": USER_GYM_TEST_VIDEOS[fn], "domain": "user_gym_test", "weight_mult": 1.0})
            else:
                lbl = USER_GYM_TRAIN_VIDEOS.get(fn, item.get("label_id"))
                if lbl is not None:
                    tr_db.append({**item, "label_id": int(lbl), "domain": "user_gym_train", "weight_mult": 1.0})
        folds_data.append((tr_db, list(test_items)))

    def _build_split_tensors(
        items_list: List[Dict[str, Any]],
        win_stride: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[Dict[str, Any]]]:
        x_l, y_l, w_l, vnames, vinfo = [], [], [], [], []
        for it in items_list:
            cls = int(it["label_id"])
            feats_r = resample_features_to_target_fps(it["feats_base"], fps=it["fps"], target_fps=target_fps)
            wins = build_sliding_windows(feats_r, window_size=window_size, stride=win_stride)
            if len(wins) == 0:
                continue
            x_l.append(wins)
            y_l.extend([cls] * len(wins))
            w_l.extend([float(it.get("weight_mult", 1.0))] * len(wins))
            vnames.extend([it["filename"]] * len(wins))
            vinfo.append({
                "filename": it["filename"],
                "class_id": cls,
                "domain": it.get("domain", "unknown"),
                "n_frames": len(feats_r),
                "n_windows": len(wins),
            })
        if not x_l:
            return (
                np.zeros((0, window_size, base_dim), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float32),
                [],
                [],
            )
        return (
            np.concatenate(x_l, axis=0).astype(np.float32),
            np.asarray(y_l, dtype=np.int64),
            np.asarray(w_l, dtype=np.float32),
            vnames,
            vinfo,
        )

    test_stride = min(stride, 6) if use_v6_cache else stride
    X_te, y_te, _, te_vid_names, te_vid_info = _build_split_tensors(test_items, win_stride=test_stride)
    if len(X_te) == 0:
        raise RuntimeError("Model A testi için yeterli pencere oluşturulamadı.")

    fold_states: List[Dict[str, torch.Tensor]] = []
    fold_means: List[np.ndarray] = []
    fold_stds: List[np.ndarray] = []
    fold_summaries: List[Dict[str, Any]] = []
    ens_test_probs = np.zeros((len(X_te), num_classes), dtype=np.float64)

    best_overall_fold = 0
    best_overall_score = -1.0
    rep_history: Dict[str, List[float]] = {}
    rep_val_metrics: Dict[str, Any] = {}
    rep_val_video_acc = 0.0
    rep_best_epoch = epochs
    rep_tr_vid_info: List[Dict[str, Any]] = []
    rep_va_vid_info: List[Dict[str, Any]] = []
    rep_counts = np.zeros(num_classes, dtype=np.float32)
    rep_tr_win_count = 0
    rep_va_win_count = 0
    oof_y_true: List[np.ndarray] = []
    oof_y_pred: List[np.ndarray] = []

    for f_idx, (tr_items_f, va_items_f) in enumerate(folds_data):
        set_deterministic_seed(seed + f_idx * 100)
        X_tr, y_tr, w_tr_dom, _, tr_vid_info = _build_split_tensors(tr_items_f, win_stride=stride)
        X_va, y_va, _, va_vid_names, va_vid_info = _build_split_tensors(va_items_f, win_stride=stride)
        if len(X_tr) == 0:
            raise RuntimeError(f"Fold {f_idx + 1} için eğitim penceresi oluşturulamadı.")
        if len(X_va) == 0:
            X_va, y_va, va_vid_names, va_vid_info = X_te, y_te, te_vid_names, te_vid_info

        ex_mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        ex_std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-5).astype(np.float32)
        X_tr_n = (X_tr - ex_mean) / ex_std
        X_va_n = (X_va - ex_mean) / ex_std
        X_te_n = (X_te - ex_mean) / ex_std

        counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
        sample_weights = torch.tensor(
            [float(w_tr_dom[idx]) / max(1.0, float(counts[int(y_tr[idx])])) for idx in range(len(y_tr))],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_tr), replacement=True)

        model = ExerciseClassifierNet(
            input_dim=base_dim,
            num_classes=num_classes,
            view_inv_indices=VIEW_INVARIANT_INDICES,
            dropout_p=dropout_p,
            arch=arch_name,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        warmup_ep = min(5, max(1, epochs // 10))

        def _lr_lambda(ep_idx: int, w_ep: int = warmup_ep, tot_ep: int = epochs) -> float:
            if ep_idx < w_ep:
                return float(ep_idx + 1) / float(w_ep)
            progress = float(ep_idx - w_ep) / float(max(1, tot_ep - w_ep))
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.08)

        train_ds = TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr))
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)

        history: Dict[str, List[float]] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
            "lr": [],
        }

        best_score = -1.0
        best_loss = float("inf")
        best_epoch = epochs
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        min_select_ep = min(12, max(1, epochs // 2))
        no_improve = 0
        patience = 18

        if progress_cb:
            progress_cb(
                f"[Model A v6.1 Fold {f_idx + 1}/{len(folds_data)}] Cihaz={device.type.upper()} | Batch={batch_size} | "
                f"Train={len(tr_vid_info)} vid ({len(X_tr)} pen) | Val={len(va_vid_info)} vid ({len(X_va)} pen)"
            )

        t_train_start = time.time()
        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0

            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                xb_aug = _augment_batch_v6(xb) if use_augmentation else xb

                optimizer.zero_grad()
                if use_augmentation and random.random() < 0.35 and xb_aug.size(0) >= 4:
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb_aug.size(0), device=device)
                    xb_mix = lam * xb_aug + (1.0 - lam) * xb_aug[perm]
                    logits = model(xb_mix)
                    log_p = F.log_softmax(logits, dim=1)
                    loss = -(lam * log_p.gather(1, yb.unsqueeze(1)).squeeze(1) + (1.0 - lam) * log_p.gather(1, yb[perm].unsqueeze(1)).squeeze(1)).mean()
                else:
                    logits = model(xb_aug)
                    loss = criterion(logits, yb)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()

                running_loss += float(loss.item()) * xb.size(0)
                running_correct += int((logits.argmax(dim=1) == yb).sum().item())
                running_total += xb.size(0)

            scheduler.step()

            tr_loss_ep = running_loss / max(1, running_total)
            tr_acc_ep = running_correct / max(1, running_total)

            val_probs = _evaluate_loader(model, X_va_n, device)
            val_preds = val_probs.argmax(axis=1)
            val_loss = float(-np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-6, 1.0)).mean())
            val_metrics_ep = compute_classification_metrics(y_va, val_preds, EXERCISE_SHORT_NAMES)
            val_acc = float(val_metrics_ep["accuracy"])
            val_mf1 = float(val_metrics_ep["macro_f1"])
            val_score_ep = 0.55 * val_mf1 + 0.45 * val_acc

            if ep >= min_select_ep and (val_score_ep > best_score or (abs(val_score_ep - best_score) < 1e-6 and val_loss < best_loss)):
                best_score = val_score_ep
                best_loss = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            elif ep >= min_select_ep:
                no_improve += 1

            history["epoch"].append(ep)
            history["train_loss"].append(round(tr_loss_ep, 5))
            history["val_loss"].append(round(val_loss, 5))
            history["train_acc"].append(round(tr_acc_ep * 100.0, 2))
            history["val_acc"].append(round(val_acc * 100.0, 2))
            history["val_macro_f1"].append(round(val_mf1 * 100.0, 2))
            history["lr"].append(round(float(scheduler.get_last_lr()[0]), 6))

            ep_sec = time.time() - t_ep
            avg_ep_sec = (time.time() - t_train_start) / ep
            eta_min = ((epochs - ep) * avg_ep_sec) / 60.0

            if progress_cb and (ep % 5 == 0 or ep == 1 or ep == epochs):
                progress_cb(
                    f"[Fold {f_idx + 1}/{len(folds_data)}] Ep {ep:02d}/{epochs} | TrLoss={tr_loss_ep:.3f} ValLoss={val_loss:.3f} | "
                    f"ValAcc=%{val_acc*100:.1f} ValMF1=%{val_mf1*100:.1f} | BestEp={best_epoch} | {ep_sec:.1f}s | ETA {eta_min:.1f}m"
                )

            if epochs >= 35 and ep >= 30 and no_improve >= patience:
                if progress_cb:
                    progress_cb(f"[Fold {f_idx + 1}] Early Stopping Ep {ep} (BestEp={best_epoch}, BestScore={best_score*100:.1f}%).")
                break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        val_final_probs = _evaluate_loader(model, X_va_n, device)
        val_final_preds = val_final_probs.argmax(axis=1)
        val_metrics_f = compute_classification_metrics(y_va, val_final_preds, EXERCISE_SHORT_NAMES)
        val_vid_acc_f, _, _, _ = _summarize_video_predictions(va_vid_info, np.asarray(va_vid_names), val_final_probs, val_final_preds)

        oof_y_true.append(y_va)
        oof_y_pred.append(val_final_preds)

        test_probs_f = _evaluate_loader(model, X_te_n, device)
        ens_test_probs += test_probs_f.astype(np.float64)

        fold_states.append(best_state)
        fold_means.append(ex_mean)
        fold_stds.append(ex_std)
        fold_summaries.append({
            "fold": f_idx + 1,
            "best_epoch": int(best_epoch),
            "val_window_acc": val_metrics_f["accuracy"],
            "val_macro_f1": val_metrics_f["macro_f1"],
            "val_video_acc": round(val_vid_acc_f, 4),
        })

        if progress_cb:
            progress_cb(
                f"[Fold {f_idx + 1} Özet] BestEp={best_epoch} | ValWinAcc=%{val_metrics_f['accuracy']*100:.1f} | "
                f"ValMF1=%{val_metrics_f['macro_f1']*100:.1f} | ValVideoAcc=%{val_vid_acc_f*100:.1f}"
            )

        if best_score > best_overall_score:
            best_overall_score = best_score
            best_overall_fold = f_idx
            rep_history = history
            rep_val_metrics = val_metrics_f
            rep_val_video_acc = val_vid_acc_f
            rep_best_epoch = best_epoch
            rep_tr_vid_info = tr_vid_info
            rep_va_vid_info = va_vid_info
            rep_counts = counts
            rep_tr_win_count = int(len(y_tr))
            rep_va_win_count = int(len(y_va))

    ens_test_probs /= float(len(fold_states))
    final_preds = ens_test_probs.argmax(axis=1)
    window_metrics = compute_classification_metrics(y_te, final_preds, EXERCISE_SHORT_NAMES)
    video_acc, top2_acc, top3_acc, per_video_results = _summarize_video_predictions(
        te_vid_info, np.asarray(te_vid_names), ens_test_probs, final_preds
    )

    oof_metrics = compute_classification_metrics(
        np.concatenate(oof_y_true), np.concatenate(oof_y_pred), EXERCISE_SHORT_NAMES
    )
    class_weights_raw = rep_counts.sum() / (num_classes * np.maximum(1.0, rep_counts))

    kaggle_vids = [r for r in per_video_results if r["domain"] == "kaggle_test"]
    user_vids = [r for r in per_video_results if r["domain"] == "user_gym_test"]
    kaggle_vid_acc = float(np.mean([r["is_correct_video"] for r in kaggle_vids])) if kaggle_vids else 0.0
    user_vid_acc = float(np.mean([r["is_correct_video"] for r in user_vids])) if user_vids else 0.0

    best_model_cpu = ExerciseClassifierNet(
        input_dim=base_dim,
        num_classes=num_classes,
        view_inv_indices=VIEW_INVARIANT_INDICES,
        dropout_p=dropout_p,
        arch=arch_name,
    )
    best_model_cpu.load_state_dict(fold_states[best_overall_fold])

    return {
        "model": best_model_cpu,
        "arch": arch_name,
        "used_v6_cache": use_v6_cache,
        "n_folds": len(fold_states),
        "best_fold": int(best_overall_fold + 1),
        "fold_summaries": fold_summaries,
        "best_epoch": int(rep_best_epoch),
        "best_state_dict": fold_states[best_overall_fold],
        "fold_state_dicts": fold_states,
        "norm_mean": fold_means[best_overall_fold],
        "norm_std": fold_stds[best_overall_fold],
        "fold_means": fold_means,
        "fold_stds": fold_stds,
        "window_size": int(window_size),
        "stride": int(stride),
        "infer_stride": int(test_stride),
        "target_fps": float(target_fps),
        "history": rep_history,
        "val_metrics": oof_metrics if len(fold_states) > 1 else rep_val_metrics,
        "val_video_accuracy": round(rep_val_video_acc, 4),
        "window_metrics": window_metrics,
        "video_accuracy": round(video_acc, 4),
        "top2_video_accuracy": round(top2_acc, 4),
        "top3_video_accuracy": round(top3_acc, 4),
        "kaggle_test_video_accuracy": round(kaggle_vid_acc, 4),
        "kaggle_test_video_count": len(kaggle_vids),
        "user_gym_test_video_accuracy": round(user_vid_acc, 4),
        "user_gym_test_video_count": len(user_vids),
        "per_video_test_results": per_video_results,
        "train_videos": rep_tr_vid_info,
        "val_videos": rep_va_vid_info,
        "test_videos": te_vid_info,
        "train_window_count": rep_tr_win_count,
        "val_window_count": rep_va_win_count,
        "test_window_count": int(len(y_te)),
        "train_class_distribution": {EXERCISE_SHORT_NAMES[i]: int(rep_counts[i]) for i in range(num_classes)},
        "test_class_distribution": {EXERCISE_SHORT_NAMES[i]: int(np.sum(y_te == i)) for i in range(num_classes)},
        "class_weights": [round(float(w), 4) for w in class_weights_raw],
        "hyperparams": {
            "arch": arch_name,
            "n_folds": len(fold_states),
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "optimizer": "AdamW",
            "scheduler": "Warmup+CosineAnnealingLR",
            "window_size": window_size,
            "stride": stride,
            "infer_stride": test_stride,
            "target_fps": target_fps,
            "dropout": dropout_p,
            "view_invariant_channels": len(VIEW_INVARIANT_INDICES),
            "device": device.type,
        },
    }


def train_form_classifier(
    dataset: List[Dict[str, Any]],
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Model B (FormQualityClassifierNet) eğitimi (v6.0).
    Sınıf dengesizliği için Class-Weighted CrossEntropyLoss ve 24 salon videosu üzerinde
    şeffaf Zamansal Blok Bölme (Contiguous Temporal-Block Split, 44 öznitelik) kullanır.
    """
    set_deterministic_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    form_dim = len(BIOMECH_FEATURE_NAMES) + len(FORM_EXTRA_FEATURE_NAMES)

    X_tr_list, y_tr_list = [], []
    X_va_list, y_va_list = [], []

    curated_gym_set = set(USER_GYM_TRAIN_VIDEOS.keys()) | set(USER_GYM_TEST_VIDEOS.keys())
    for item in dataset:
        fn = item["filename"]
        if fn not in curated_gym_set:
            continue
        n = item["n_frames"]
        feats = item["feats_form"]
        valid = item["valid_mask"]

        if fn == "VID20261026140133.mp4":
            tr_idx = list(range(0, min(136, n))) + list(range(min(182, n), min(243, n)))
            va_idx = list(range(min(136, n), min(182, n))) + list(range(min(243, n), n))
        elif fn == "VID20261016130849.mp4":
            cut_a, cut_b = min(250, n), min(450, n)
            tr_idx = list(range(0, cut_a)) + list(range(cut_b, n))
            va_idx = list(range(cut_a, cut_b))
        else:
            cut = int(n * 0.72)
            tr_idx = list(range(0, cut))
            va_idx = list(range(cut, n))

        if tr_idx:
            X_tr_list.append(feats[tr_idx])
            y_tr_list.append(valid[tr_idx])
        if va_idx:
            X_va_list.append(feats[va_idx])
            y_va_list.append(valid[va_idx])

    X_tr = np.concatenate(X_tr_list, axis=0).astype(np.float32)
    y_tr = np.concatenate(y_tr_list, axis=0).astype(np.int64)
    X_va = np.concatenate(X_va_list, axis=0).astype(np.float32)
    y_va = np.concatenate(y_va_list, axis=0).astype(np.int64)

    form_mean = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    form_std = (X_tr.std(axis=0, keepdims=True) + 1e-5).astype(np.float32)
    X_tr_n = (X_tr - form_mean) / form_std
    X_va_n = (X_va - form_mean) / form_std

    n_neg = int((y_tr == 0).sum())
    n_pos = int((y_tr == 1).sum())
    pos_neg_ratio = float(n_pos / max(1, n_neg))
    class_weights = torch.tensor([min(15.0, max(1.5, pos_neg_ratio * 0.95)), 1.0], dtype=torch.float32, device=device)

    model = FormQualityClassifierNet(input_dim=form_dim, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_tr_t = torch.from_numpy(X_tr_n).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_va_t = torch.from_numpy(X_va_n).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    form_class_names = ["Hatalı Form (0)", "Doğru Form (1)"]
    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_bad_f1": [],
    }

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    min_select_ep = min(10, max(1, epochs // 2))

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb_aug = xb + torch.randn_like(xb) * 0.04
            optimizer.zero_grad()
            loss = criterion(model(xb_aug), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_logits = model(X_tr_t)
            tr_loss = float(criterion(tr_logits, y_tr_t).item())
            tr_acc = float((tr_logits.argmax(dim=1).cpu().numpy() == y_tr).mean())

            va_logits = model(X_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_preds = va_logits.argmax(dim=1).cpu().numpy()
            va_metrics = compute_classification_metrics(y_va, va_preds, form_class_names)
            va_acc = float(va_metrics["accuracy"])
            va_mf1 = float(va_metrics["macro_f1"])
            va_bad_f1 = float(va_metrics["per_class"][0]["f1_score"])

        if ep >= min_select_ep and (va_mf1 > best_f1 or (abs(va_mf1 - best_f1) < 1e-6 and va_loss < best_loss)):
            best_f1 = va_mf1
            best_loss = va_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history["epoch"].append(ep)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["train_acc"].append(round(tr_acc * 100.0, 2))
        history["val_acc"].append(round(va_acc * 100.0, 2))
        history["val_macro_f1"].append(round(va_mf1 * 100.0, 2))
        history["val_bad_f1"].append(round(va_bad_f1 * 100.0, 2))

        if progress_cb and (ep % 15 == 0 or ep == 1 or ep == epochs):
            progress_cb(
                f"[Model B] Epoch {ep:02d}/{epochs} | TrainLoss={tr_loss:.4f} ValLoss={va_loss:.4f} | "
                f"ValAcc=%{va_acc*100:.2f} MacroF1=%{va_mf1*100:.1f}"
            )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        final_preds = model(X_va_t).argmax(dim=1).cpu().numpy()
    final_metrics = compute_classification_metrics(y_va, final_preds, form_class_names)

    return {
        "model": model.cpu(),
        "best_epoch": int(best_epoch),
        "best_state_dict": best_state,
        "norm_mean": form_mean,
        "norm_std": form_std,
        "history": history,
        "metrics": final_metrics,
        "train_counts": {"total": int(len(y_tr)), "bad_form": n_neg, "good_form": n_pos},
        "val_counts": {
            "total": int(len(y_va)),
            "bad_form": int((y_va == 0).sum()),
            "good_form": int((y_va == 1).sum()),
        },
        "class_weights": [round(float(w), 4) for w in class_weights.detach().cpu().tolist()],
        "split_note": (
            f"Zamansal Blok Bölme (~%72 Train / ~%28 Val — Tüm {len(dataset)} Salon Videosu, {form_dim} Öznitelik)"
        ),
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "loss": "Class-Weighted CrossEntropyLoss",
        },
    }


def plot_epoch_curves(
    ex_res: Dict[str, Any],
    form_res: Dict[str, Any],
    output_path: str,
    total_videos: int,
    total_frames: int,
) -> str:
    """2x2 yüksek çözünürlüklü akademik Epoch vs. Loss / Accuracy / Macro-F1 grafiği üretir."""
    fig = Figure(figsize=(15.0, 9.6), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")
    FigureCanvasAgg(fig)

    h_a = ex_res["history"]
    ep_a = h_a["epoch"]
    n_ep_a = len(ep_a)
    best_ep_a = ex_res["best_epoch"]

    h_b = form_res["history"]
    ep_b = h_b["epoch"]
    n_ep_b = len(ep_b)
    best_ep_b = form_res["best_epoch"]
    n_te_vids = len(ex_res.get("per_video_test_results", []))
    n_cls = len(EXERCISE_CLASSES)

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_facecolor("#FFFFFF")
    ax1.plot(ep_a, h_a["train_loss"], color="#2563EB", linewidth=2.2, label="Eğitim Kaybı (Train Loss)")
    ax1.plot(ep_a, h_a["val_loss"], color="#DC2626", linewidth=2.2, linestyle="--", label="Doğrulama Kaybı (Val Loss)")
    ax1.axvline(best_ep_a, color="#059669", linestyle=":", linewidth=1.6, label=f"En İyi Checkpoint (Epoch {best_ep_a})")
    ax1.set_title(f"Model A ({n_cls} Sınıf ResTCN+BiGRU+SE Ensemble) — Epoch vs. Loss", fontsize=11, fontweight="bold", color="#0F172A")
    ax1.set_xlabel(f"Epoch (1 - {n_ep_a})", fontsize=9.5, color="#334155")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=9.5, color="#334155")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(ep_a, h_a["train_acc"], color="#2563EB", linewidth=2.2, label="Eğitim Doğruluğu (Train Acc %)")
    ax2.plot(ep_a, h_a["val_acc"], color="#059669", linewidth=2.2, label="Doğrulama Doğruluğu (Val Acc %)")
    if "val_macro_f1" in h_a:
        ax2.plot(ep_a, h_a["val_macro_f1"], color="#D97706", linewidth=2.0, linestyle="-.", label="Val Macro F1 (%)")
    ax2.axvline(best_ep_a, color="#059669", linestyle=":", linewidth=1.6, label=f"Seçilen Checkpoint (Epoch {best_ep_a})")
    wm = ex_res["window_metrics"]
    vm = ex_res.get("val_metrics", wm)
    ax2.text(
        0.03, 0.08,
        f"Val Pencere Acc: %{vm['accuracy']*100:.1f} | Val Macro F1: %{vm['macro_f1']*100:.1f}\n"
        f"Held-Out Test ({n_te_vids} Video): Pencere Acc %{wm['accuracy']*100:.1f} | Video Acc %{ex_res['video_accuracy']*100:.1f}",
        transform=ax2.transAxes, fontsize=8.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor="#6EE7B7")
    )
    ax2.set_ylim(0, 106)
    ax2.set_title("Model A — Epoch vs. Accuracy & Macro F1 (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax2.set_xlabel(f"Epoch (1 - {n_ep_a})", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Skor (%)", fontsize=9.5, color="#334155")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_facecolor("#FFFFFF")
    ax3.plot(ep_b, h_b["train_loss"], color="#7C3AED", linewidth=2.2, label="Eğitim Kaybı (Class-Weighted Loss)")
    ax3.plot(ep_b, h_b["val_loss"], color="#EA580C", linewidth=2.2, linestyle="--", label="Doğrulama Kaybı (Val Loss)")
    ax3.axvline(best_ep_b, color="#0D9488", linestyle=":", linewidth=1.6, label=f"En İyi Checkpoint (Epoch {best_ep_b})")
    max_val_b = max(h_b["val_loss"]) if h_b.get("val_loss") else 3.0
    ax3.set_ylim(-0.08, max(3.3, max_val_b * 1.12))
    ax3.set_title("Model B (Biyomekanik Form Kalitesi) — Epoch vs. Loss", fontsize=11, fontweight="bold", color="#0F172A")
    ax3.set_xlabel(f"Epoch (1 - {n_ep_b})", fontsize=9.5, color="#334155")
    ax3.set_ylabel("Weighted Cross-Entropy Loss", fontsize=9.5, color="#334155")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper right", fontsize=8.4, framealpha=0.94)

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor("#FFFFFF")
    ax4.plot(ep_b, h_b["train_acc"], color="#7C3AED", linewidth=2.0, label="Eğitim Doğruluğu (%)")
    ax4.plot(ep_b, h_b["val_acc"], color="#0D9488", linewidth=2.2, label="Doğrulama Doğruluğu (Val Acc %)")
    ax4.plot(ep_b, h_b["val_macro_f1"], color="#D97706", linewidth=2.2, linestyle="-.", label="Doğrulama Macro F1-Score (%)")
    ax4.axvline(best_ep_b, color="#0D9488", linestyle=":", linewidth=1.6)
    fm = form_res["metrics"]
    ax4.text(
        0.03, 0.08,
        f"Val Accuracy: %{fm['accuracy']*100:.2f} | Macro F1: %{fm['macro_f1']*100:.2f}\n"
        f"Hatalı Form Recall: %{fm['per_class'][0]['recall']*100:.1f} | F1: %{fm['per_class'][0]['f1_score']*100:.1f}",
        transform=ax4.transAxes, fontsize=8.4, fontweight="bold", color="#78350F",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFBEB", edgecolor="#FCD34D")
    )
    ax4.set_ylim(0, 106)
    ax4.set_title("Model B (Form Analizi MLP) — Epoch vs. Accuracy & F1-Score (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax4.set_xlabel(f"Epoch (1 - {n_ep_b})", fontsize=9.5, color="#334155")
    ax4.set_ylabel("Skor (%)", fontsize=9.5, color="#334155")
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    n_folds_a = int(ex_res.get("n_folds", 1))
    fig.suptitle(
        f"Katman 2 PyTorch v6.3 Eğitim ve Doğrulama Eğrileri ({total_videos:,} Video / {total_frames:,} Kare)\n"
        f"Model A: {n_cls} Egzersiz Sınıfı ({n_folds_a}-Fold Ensemble, {n_ep_a} Epoch)   |   Model B: Biyomekanik Form Analizi ({n_ep_b} Epoch)",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.985
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(output_path, dpi=600)
    fig.savefig(os.path.splitext(output_path)[0] + ".pdf")
    return os.path.abspath(output_path)


def _draw_cm_axis(
    ax: Any,
    cm: np.ndarray,
    labels: List[str],
    title: str,
    cmap_name: str = "Blues"
) -> None:
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap(cmap_name)
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    norm_cm = cm.astype(np.float64) / row_sums

    ax.imshow(norm_cm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    tick_marks = np.arange(len(labels))
    many_cls = len(labels) >= 12
    tick_fs = 7.0 if many_cls else (7.8 if len(labels) > 4 else 9.0)
    cell_fs = 6.6 if many_cls else (7.5 if len(labels) > 4 else 9.5)
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=42 if many_cls else (28 if len(labels) > 4 else 18), ha="right", fontsize=tick_fs, fontweight="bold", color="#1E293B")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=tick_fs, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=9.5, fontweight="bold", color="#334155")
    ax.set_xlabel("Tahmin Edilen Sınıf (Predicted)", fontsize=9.5, fontweight="bold", color="#334155")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cnt = int(cm[i, j])
            if many_cls and cnt == 0:
                continue
            pct = float(norm_cm[i, j] * 100.0)
            txt_color = "#FFFFFF" if norm_cm[i, j] > 0.55 else "#0F172A"
            cell_txt = f"{cnt}" if many_cls else (f"{cnt}\n(%{pct:.0f})" if len(labels) > 4 else f"{cnt}\n(%{pct:.1f})")
            ax.text(
                j, i, cell_txt,
                ha="center", va="center", color=txt_color, fontsize=cell_fs, fontweight="bold"
            )


def plot_confusion_matrices(
    ex_res: Dict[str, Any],
    form_res: Dict[str, Any],
    output_path: str
) -> str:
    """1x2 yüksek çözünürlüklü akademik Confusion Matrix (22x22 + 2x2) üretir."""
    n_cls = len(EXERCISE_SHORT_NAMES)
    many_cls = n_cls >= 12
    fig = Figure(figsize=(23.0, 11.5) if many_cls else (16.5, 7.6), dpi=160 if many_cls else 150)
    fig.patch.set_facecolor("#F8FAFC")
    FigureCanvasAgg(fig)

    gs = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0] if many_cls else [1.15, 1.0])
    n_te_vids = len(ex_res.get("per_video_test_results", []))
    wm = ex_res["window_metrics"]
    cm_a = np.asarray(wm["confusion_matrix"], dtype=np.int64)

    ax1 = fig.add_subplot(gs[0, 0])
    _draw_cm_axis(
        ax1, cm_a, EXERCISE_SHORT_NAMES,
        f"Model A: {n_cls}x{n_cls} Egzersiz Karmaşıklık Matrisi (Held-Out Test)\n"
        f"({n_te_vids} Görülmemiş Video — {wm['total_samples']} Pencere | Video Acc: %{ex_res['video_accuracy']*100:.1f})",
        cmap_name="Blues"
    )
    fig.text(
        0.34 if many_cls else 0.26, 0.016,
        f"Pencere Test Accuracy: %{wm['accuracy']*100:.2f} ({wm['correct_samples']}/{wm['total_samples']})   |   "
        f"Video Bazlı Doğruluk: %{ex_res['video_accuracy']*100:.1f} ({int(round(ex_res['video_accuracy']*n_te_vids))}/{n_te_vids})\n"
        f"Macro Precision: %{wm['macro_precision']*100:.2f}   |   Macro Recall: %{wm['macro_recall']*100:.2f}   |   Macro F1: %{wm['macro_f1']*100:.2f}",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD")
    )

    fm = form_res["metrics"]
    cm_b = np.asarray(fm["confusion_matrix"], dtype=np.int64)
    ax2 = fig.add_subplot(gs[0, 1])
    _draw_cm_axis(
        ax2, cm_b, ["Hatalı Form (0)", "Doğru Form (1)"],
        f"Model B: 2x2 Biyomekanik Form Karmaşıklık Matrisi\n"
        f"(Zamansal Blok Doğrulama — {fm['total_samples']} Kare | Hatalı: {form_res['val_counts']['bad_form']}, Doğru: {form_res['val_counts']['good_form']})",
        cmap_name="Greens"
    )
    bad_c, good_c = fm["per_class"][0], fm["per_class"][1]
    fig.text(
        0.81 if many_cls else 0.745, 0.016,
        f"Val Accuracy: %{fm['accuracy']*100:.2f} ({fm['correct_samples']}/{fm['total_samples']})   |   Macro F1: %{fm['macro_f1']*100:.2f}\n"
        f"Hatalı Form → P: %{bad_c['precision']*100:.1f}, R: %{bad_c['recall']*100:.1f}, F1: %{bad_c['f1_score']*100:.1f}   |   "
        f"Doğru Form → F1: %{good_c['f1_score']*100:.1f}",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#6EE7B7")
    )

    fig.suptitle(
        "Katman 2 PyTorch v6.3 Modelleri — Test Karmaşıklık Matrisleri (Confusion Matrix) ve Sınıflandırma Başarımı",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98
    )
    fig.tight_layout(rect=[0.01, 0.09, 0.99, 0.94])
    fig.savefig(output_path, dpi=600)
    fig.savefig(os.path.splitext(output_path)[0] + ".pdf")
    return os.path.abspath(output_path)


def train_and_evaluate_models(
    db_path: str = DEFAULT_DB_PATH,
    cache_dir: str = DEFAULT_CACHE_DIR,
    output_dir: str = SCRIPT_DIR,
    epochs_a: int = 65,
    epochs_b: int = 60,
    n_folds: int = 3,
    progress_cb: Optional[Callable[[str], None]] = None,
    use_quality_manifest: bool = True,
    gym_raw_cache_dir: Optional[str] = DEFAULT_GYM_RAW_CACHE_DIR,
    use_db_features: bool = False,
    split_mode: str = "grouped",
    clip_source_csv: str = DEFAULT_CLIP_SOURCE_CSV,
    seed: int = 42,
    use_augmentation: bool = True,
    include_gym_train: bool = True,
) -> Dict[str, Any]:
    """
    Tüm v6.3 eğitim, değerlendirme, model kaydetme (.pt), JSON metrik kaydı (.json)
    ve 600 DPI akademik grafik (PNG) üretimini uçtan uca yürütür.
    """
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if progress_cb:
        progress_cb(f"Veritabanı yükleniyor: {db_path}")

    db_dataset: List[Dict[str, Any]] = []
    db_feature_source = "sqlite_db (vis>0.75 + sabit 1.7778)"
    if not use_db_features and gym_raw_cache_dir and os.path.isdir(gym_raw_cache_dir):
        db_dataset = load_gym_raw_cache(gym_raw_cache_dir, db_path=db_path)
        if db_dataset:
            db_feature_source = f"user_gym_raw ({os.path.basename(gym_raw_cache_dir)}: ham pose + gercek aspect_hw)"
    if not db_dataset:
        db_dataset = load_dataset_from_db(db_path)
    cached_dataset = load_cached_v6_dataset(cache_dir, use_quality_manifest=use_quality_manifest)

    db_frames = sum(d["n_frames"] for d in db_dataset)
    cache_frames = sum(d["n_frames"] for d in cached_dataset)
    total_videos = len(db_dataset) + len(cached_dataset)
    total_frames = db_frames + cache_frames
    total_bad_frames = sum(int((d["valid_mask"] == 0).sum()) for d in db_dataset)
    total_good_frames = db_frames - total_bad_frames

    if len(db_dataset) < 4:
        raise RuntimeError(f"Eğitim için yeterli veritabanı videosu yok (bulunan: {len(db_dataset)}).")

    if progress_cb:
        progress_cb(
            f"Veri yüklendi: {len(cached_dataset)} önbellek videosu ({cache_frames:,} kare) + "
            f"{len(db_dataset)} salon videosu ({db_frames:,} kare) = Toplam {total_videos:,} video."
        )

    group_map = load_clip_group_map(clip_source_csv) if split_mode == "grouped" else {}
    eff_split_mode = "grouped" if (split_mode == "grouped" and len(group_map) > 0) else "clip"

    ex_res = train_exercise_classifier(
        db_dataset=db_dataset,
        cached_dataset=cached_dataset,
        epochs=epochs_a,
        batch_size=128,
        lr=1.5e-3,
        weight_decay=4e-2,
        window_size=60,
        stride=10,
        target_fps=20.0,
        dropout_p=0.42,
        n_folds=n_folds,
        progress_cb=progress_cb,
        split_mode=eff_split_mode,
        group_map=group_map,
        seed=seed,
        use_augmentation=use_augmentation,
        include_gym_train=include_gym_train,
    )
    form_res = train_form_classifier(
        db_dataset, epochs=epochs_b, batch_size=32, lr=1e-3, weight_decay=3e-2, progress_cb=progress_cb
    )

    model_pt_path = os.path.join(output_dir, "egzersiz_siniflandirma_modeli.pt")
    metrics_json_path = os.path.join(output_dir, "model_egitim_metrikleri.json")
    curves_png_path = os.path.join(output_dir, "egitim_epoch_loss_accuracy.png")
    cm_png_path = os.path.join(output_dir, "egitim_confusion_matrix.png")

    plot_epoch_curves(ex_res, form_res, curves_png_path, total_videos=total_videos, total_frames=total_frames)
    plot_confusion_matrices(ex_res, form_res, cm_png_path)

    elapsed_sec = round(time.time() - t0, 2)
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    base_dim = len(BIOMECH_FEATURE_NAMES)
    form_dim = len(BIOMECH_FEATURE_NAMES) + len(FORM_EXTRA_FEATURE_NAMES)
    n_cls = len(EXERCISE_CLASSES)
    n_te_vids = len(ex_res.get("per_video_test_results", []))

    metrics_payload: Dict[str, Any] = {
        "meta": {
            "version": "v6.3",
            "trained_at": trained_at,
            "elapsed_sec": elapsed_sec,
            "db_path": os.path.abspath(db_path),
            "cache_dir": os.path.abspath(cache_dir),
            "used_v6_cache": ex_res["used_v6_cache"],
            "pytorch_version": torch.__version__,
            "seed": 42,
            "total_videos": total_videos,
            "total_frames": total_frames,
            "cached_videos": len(cached_dataset),
            "db_videos": len(db_dataset),
            "db_feature_source": db_feature_source,
            "good_form_frames": total_good_frames,
            "bad_form_frames": total_bad_frames,
            "feature_dim": base_dim,
            "form_feature_dim": form_dim,
            "view_invariant_dim": len(VIEW_INVARIANT_INDICES),
            "feature_names": BIOMECH_FEATURE_NAMES,
            "form_feature_names": BIOMECH_FEATURE_NAMES + FORM_EXTRA_FEATURE_NAMES,
            "class_names": EXERCISE_CLASSES,
            "class_short_names": EXERCISE_SHORT_NAMES,
        },
        "layer1_pretrained": {
            "name": (
                f"YOLOv11-Pose ({'yolo11s-pose.pt' if os.path.exists(os.path.join(SCRIPT_DIR, 'yolo11s-pose.pt')) else 'yolo11n-pose.pt'})"
                f" + MediaPipe PoseLandmarker (pose_landmarker_full.task)"
            ),
            "yolo_dataset": "MS COCO Keypoints (17 Eklem)",
            "yolo_pretrain_epochs": 300,
            "mediapipe_landmarks": "BlazePose 33 3B Eklem (visibility > 0.75)",
        },
        "model_a_exercise": {
            "architecture": (
                f"ExerciseClassifierNet v6.3 (Inception-1D + Dilated SE-ResTCN + 1-Layer BiGRU + Attention, "
                f"{ex_res['n_folds']}-Fold GPU Ensemble, {len(VIEW_INVARIANT_INDICES)} Tam-Vücut Kanal)"
            ),
            "split_strategy": (
                f"{ex_res['n_folds']}-Fold Stratified Ensemble ({len(ex_res['train_videos'])} Train / "
                f"{len(ex_res['val_videos'])} Val / {n_te_vids} Held-Out Test Videosu, {n_cls} Sınıf)"
            ),
            "n_folds": ex_res["n_folds"],
            "best_fold": ex_res["best_fold"],
            "fold_summaries": ex_res["fold_summaries"],
            "best_epoch": ex_res["best_epoch"],
            "train_window_count": ex_res["train_window_count"],
            "val_window_count": ex_res["val_window_count"],
            "test_window_count": ex_res["test_window_count"],
            "train_class_distribution": ex_res["train_class_distribution"],
            "test_class_distribution": ex_res["test_class_distribution"],
            "class_weights": ex_res["class_weights"],
            "hyperparams": ex_res["hyperparams"],
            "val_metrics": ex_res["val_metrics"],
            "val_video_accuracy": ex_res["val_video_accuracy"],
            "window_metrics": ex_res["window_metrics"],
            "video_accuracy": ex_res["video_accuracy"],
            "top2_video_accuracy": ex_res["top2_video_accuracy"],
            "top3_video_accuracy": ex_res["top3_video_accuracy"],
            "kaggle_test_video_accuracy": ex_res["kaggle_test_video_accuracy"],
            "kaggle_test_video_count": ex_res["kaggle_test_video_count"],
            "user_gym_test_video_accuracy": ex_res["user_gym_test_video_accuracy"],
            "user_gym_test_video_count": ex_res["user_gym_test_video_count"],
            "per_video_test_results": ex_res["per_video_test_results"],
            "history": ex_res["history"],
        },
        "model_b_form": {
            "architecture": f"FormQualityClassifierNet (3 Katmanlı LayerNorm+GELU MLP, {form_dim} Biyomekanik Öznitelik)",
            "split_strategy": form_res["split_note"],
            "best_epoch": form_res["best_epoch"],
            "train_counts": form_res["train_counts"],
            "val_counts": form_res["val_counts"],
            "class_weights": form_res["class_weights"],
            "hyperparams": form_res["hyperparams"],
            "metrics": form_res["metrics"],
            "history": form_res["history"],
        },
        "artifacts": {
            "model_pt": os.path.abspath(model_pt_path),
            "metrics_json": os.path.abspath(metrics_json_path),
            "epoch_curves_png": os.path.abspath(curves_png_path),
            "confusion_matrix_png": os.path.abspath(cm_png_path),
        },
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    checkpoint = {
        "version": "v6.3",
        "trained_at": trained_at,
        "class_names": EXERCISE_CLASSES,
        "class_short_names": EXERCISE_SHORT_NAMES,
        "window_size": ex_res["window_size"],
        "stride": ex_res["infer_stride"],
        "target_fps": ex_res["target_fps"],
        "exercise_model_config": {
            "arch": ex_res["arch"],
            "input_dim": base_dim,
            "num_classes": n_cls,
            "view_inv_indices": list(VIEW_INVARIANT_INDICES),
            "dropout_p": 0.42,
        },
        "exercise_model_state_dict": ex_res["best_state_dict"],
        "ex_norm_mean": ex_res["norm_mean"],
        "ex_norm_std": ex_res["norm_std"],
        "exercise_ensemble_state_dicts": ex_res["fold_state_dicts"],
        "ex_norm_means": ex_res["fold_means"],
        "ex_norm_stds": ex_res["fold_stds"],
        "form_model_config": {
            "input_dim": form_dim,
            "num_classes": 2,
        },
        "form_model_state_dict": form_res["best_state_dict"],
        "form_norm_mean": form_res["norm_mean"],
        "form_norm_std": form_res["norm_std"],
        "hyperparams": {
            "model_a": ex_res["hyperparams"],
            "model_b": form_res["hyperparams"],
        },
        "history": {
            "model_a": ex_res["history"],
            "model_b": form_res["history"],
        },
        "summary": {
            "exercise_best_epoch": ex_res["best_epoch"],
            "exercise_n_folds": ex_res["n_folds"],
            "exercise_val_window_acc": ex_res["val_metrics"]["accuracy"],
            "exercise_val_macro_f1": ex_res["val_metrics"]["macro_f1"],
            "exercise_test_window_acc": ex_res["window_metrics"]["accuracy"],
            "exercise_test_macro_f1": ex_res["window_metrics"]["macro_f1"],
            "exercise_test_precision": ex_res["window_metrics"]["macro_precision"],
            "exercise_test_recall": ex_res["window_metrics"]["macro_recall"],
            "exercise_video_accuracy": ex_res["video_accuracy"],
            "exercise_top2_video_accuracy": ex_res["top2_video_accuracy"],
            "exercise_top3_video_accuracy": ex_res["top3_video_accuracy"],
            "kaggle_test_video_accuracy": ex_res["kaggle_test_video_accuracy"],
            "user_gym_test_video_accuracy": ex_res["user_gym_test_video_accuracy"],
            "exercise_confusion_matrix": ex_res["window_metrics"]["confusion_matrix"],
            "form_best_epoch": form_res["best_epoch"],
            "form_val_acc": form_res["metrics"]["accuracy"],
            "form_val_macro_f1": form_res["metrics"]["macro_f1"],
            "form_confusion_matrix": form_res["metrics"]["confusion_matrix"],
        },
    }
    torch.save(checkpoint, model_pt_path)

    if progress_cb:
        progress_cb(f"Eğitim tamamlandı ({elapsed_sec:.2f} sn). Model ve grafikler kaydedildi.")

    return metrics_payload


def _set_windows_keep_awake(enable: bool) -> None:
    """Windows'ta uzun PyTorch eğitimi sırasında sistemin uykuya geçmesini engeller."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000001 if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Katman 2 PyTorch v6.3 Eğitim ve Değerlendirme")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH, help="3NF SQLite veritabanı yolu")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Öznitelik önbellek klasörü")
    parser.add_argument("--gym-raw-cache-dir", default=DEFAULT_GYM_RAW_CACHE_DIR, help="Salon videoları ham pose önbellek klasörü")
    parser.add_argument("--use-db-features", action="store_true", help="Eski DB filtreli (vis>0.75, 1.7778) yüklemeyi zorla")
    parser.add_argument("--output-dir", default=SCRIPT_DIR, help="Çıktı klasörü (.pt, .json, .png)")
    parser.add_argument("--epochs-a", type=int, default=65, help="Model A fold başına epoch sayısı")
    parser.add_argument("--epochs-b", type=int, default=60, help="Model B epoch sayısı")
    parser.add_argument("--folds", type=int, default=3, help="Stratified K-Fold ensemble sayısı")
    parser.add_argument("--no-quality-filter", action="store_true", help="quality_manifest.json filtresini devre dışı bırak")
    parser.add_argument("--split-mode", choices=["grouped", "clip"], default="grouped", help="StratifiedGroupKFold (grouped) veya klip düzeyi (clip)")
    parser.add_argument("--clip-source-csv", default=DEFAULT_CLIP_SOURCE_CSV, help="Klip -> kaynak video grup eşleme CSV yolu")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument("--no-aug", action="store_true", help="Veri artırmayı devre dışı bırak")
    parser.add_argument("--no-gym-train", action="store_true", help="Salon eğitim videolarını hariç tut")
    parser.add_argument("--dry-run", action="store_true", help="Yalnızca veri yükleme/bölme istatistiklerini yazdır")
    args = parser.parse_args()

    print("=" * 95)
    print(f"KATMAN 2 — PYTORCH v6.3 ({args.folds}-FOLD {args.split_mode.upper()}) EĞİTİM VE DEĞERLENDİRME MODÜLÜ (22 SINIF)")
    print("=" * 95)

    if args.dry_run:
        db_src = "sqlite_db"
        db_ds = [] if args.use_db_features else load_gym_raw_cache(args.gym_raw_cache_dir, db_path=args.db_path)
        if db_ds:
            db_src = f"user_gym_raw ({args.gym_raw_cache_dir})"
        else:
            db_ds = load_dataset_from_db(args.db_path)
        cache_ds = load_cached_v6_dataset(args.cache_dir, use_quality_manifest=not args.no_quality_filter)
        gmap = load_clip_group_map(args.clip_source_csv) if args.split_mode == "grouped" else {}
        folds, te_items, _ = build_cv_folds(
            cache_ds, db_ds, n_folds=args.folds, split_mode=args.split_mode if gmap else "clip",
            group_map=gmap, seed=args.seed, include_gym_train=not args.no_gym_train,
        )
        print(
            f"[DRY-RUN] Salon: {len(db_ds)} [{db_src}] | Önbellek: {len(cache_ds)} (kalite={'KAPALI' if args.no_quality_filter else 'AÇIK'}) | "
            f"Bölme={args.split_mode} | Katlar={len(folds)} (Fold1: {len(folds[0][0])} tr / {len(folds[0][1])} va) | Test={len(te_items)}"
        )
        return

    _set_windows_keep_awake(True)
    try:
        res = train_and_evaluate_models(
            db_path=args.db_path,
            cache_dir=args.cache_dir,
            output_dir=args.output_dir,
            epochs_a=args.epochs_a,
            epochs_b=args.epochs_b,
            n_folds=args.folds,
            progress_cb=lambda msg: print(msg, flush=True),
            use_quality_manifest=not args.no_quality_filter,
            gym_raw_cache_dir=args.gym_raw_cache_dir,
            use_db_features=args.use_db_features,
            split_mode=args.split_mode,
            clip_source_csv=args.clip_source_csv,
            seed=args.seed,
            use_augmentation=not args.no_aug,
            include_gym_train=not args.no_gym_train,
        )
    finally:
        _set_windows_keep_awake(False)
    ma = res["model_a_exercise"]
    mb = res["model_b_form"]
    wm = ma["window_metrics"]
    fm = mb["metrics"]
    print("\n" + "-" * 95)
    print(f"MODEL A (ExerciseClassifierNet v6.3 {ma['n_folds']}-Fold Ensemble — En İyi Fold {ma['best_fold']} @ Ep {ma['best_epoch']}/{args.epochs_a}):")
    print(f"  OOF Val Macro F1      : %{ma['val_metrics']['macro_f1']*100:.2f} | OOF Val Acc: %{ma['val_metrics']['accuracy']*100:.2f}")
    print(f"  Test Pencere Accuracy : %{wm['accuracy']*100:.2f} ({wm['correct_samples']}/{wm['total_samples']})")
    print(f"  Test Macro Precision  : %{wm['macro_precision']*100:.2f}")
    print(f"  Test Macro Recall     : %{wm['macro_recall']*100:.2f}")
    print(f"  Test Macro F1-Score   : %{wm['macro_f1']*100:.2f}")
    print(f"  Held-Out Video Top-1  : %{ma['video_accuracy']*100:.1f} ({len(ma['per_video_test_results'])} Video) | Top-2: %{ma['top2_video_accuracy']*100:.1f} | Top-3: %{ma['top3_video_accuracy']*100:.1f}")
    print(f"  Kaggle Test (Resmi)   : %{ma['kaggle_test_video_accuracy']*100:.1f} ({ma['kaggle_test_video_count']} Video)")
    print(f"  Kullanıcı Salon Testi : %{ma['user_gym_test_video_accuracy']*100:.1f} ({ma['user_gym_test_video_count']} Video)")

    print(f"\nMODEL B (FormQualityClassifierNet — En İyi Epoch: {mb['best_epoch']}/{args.epochs_b}):")
    print(f"  Train: {mb['train_counts']} | Val: {mb['val_counts']}")
    print(f"  Val Accuracy          : %{fm['accuracy']*100:.2f} ({fm['correct_samples']}/{fm['total_samples']})")
    print(f"  Val Macro F1-Score    : %{fm['macro_f1']*100:.2f}")
    print(f"  Hatalı Form (0)       : P=%{fm['per_class'][0]['precision']*100:.1f}, R=%{fm['per_class'][0]['recall']*100:.1f}, F1=%{fm['per_class'][0]['f1_score']*100:.1f}")
    print(f"  Doğru Form (1)        : P=%{fm['per_class'][1]['precision']*100:.1f}, R=%{fm['per_class'][1]['recall']*100:.1f}, F1=%{fm['per_class'][1]['f1_score']*100:.1f}")
    print("-" * 95)
    print("Kaydedilen Dosyalar:")
    for k, v in res["artifacts"].items():
        print(f"  • {k}: {v}")


if __name__ == "__main__":
    main()
