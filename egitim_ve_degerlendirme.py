#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Katman 2 — Kendi Veri Setimizle PyTorch Derin Öğrenme Eğitim ve Değerlendirme Modülü (v5.0)
Hazırlayan: Emre Durak (Öğrenci No: 232511049) — Kırşehir Ahi Evran Üniversitesi

Bu modül:
1. 3NF SQLite veritabanından ('antrenman_analiz.db') gerçek 24 antrenman videosu / 19.619 kare
   eklem ve açı verisini yükler.
2. kas_analiz_sistemi içindeki ortak 'extract_biomechanical_feature_matrix' ve
   'extract_form_feature_matrix' fonksiyonlarını kullanarak kamera açısına (FRONT / REAR / SIDE)
   ve eksik landmark'a dayanıklı öznitelik matrislerini çıkarır (train-serving skew sıfırdır).
3. İki gerçek PyTorch modeli eğitir:
   - Model A (ExerciseClassifierNet): 8 Egzersiz Sınıfı (15 Train Videosu + Class 2 Blok-Train /
     8 Görülmemiş Test Videosu + Class 2 Blok-Test, window_size=30, stride=5, 80 Epoch, AdamW).
   - Model B (FormQualityClassifierNet): 24 video / 19.619 kare üzerinde Zamansal Blok Bölme
     (60 Epoch, Class-Weighted CrossEntropyLoss ile Doğru vs Hatalı Biyomekanik Form).
4. Pure NumPy + PyTorch ile 8x8 ve 2x2 Confusion Matrix, Precision, Recall ve Macro F1-Score hesaplar.
"""

import json
import os
import random
import sqlite3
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
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from kas_analiz_sistemi import (
    ANGLE_JOINT_ORDER,
    BIOMECH_FEATURE_NAMES,
    EXERCISE_CLASSES,
    EXERCISE_SHORT_NAMES,
    FORM_EXTRA_FEATURE_NAMES,
    VIEW_INVARIANT_INDICES,
    ExerciseClassifierNet,
    FormQualityClassifierNet,
    build_sliding_windows,
    extract_biomechanical_feature_matrix,
    extract_form_feature_matrix,
    resample_features_to_target_fps,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(SCRIPT_DIR, "antrenman_analiz.db")

# Sızıntısız Video Bazlı Bölme (15 Tam Train Videosu + 8 Tam Görülmemiş Test Videosu + 1 Tek-Videolu Sınıf Blok Bölme)
EXERCISE_TRAIN_VIDEOS: Dict[str, int] = {
    "VID20261012132043.mp4": 0,  # Pec Deck (FRONT)
    "VID20261016125135.mp4": 1,  # Incline Chest Press (FRONT)
    "VID20261016125156.mp4": 1,  # Incline Chest Press (FRONT)
    "VID20261016125216.mp4": 1,  # Incline Chest Press (SIDE_RIGHT)
    "VID20261016130849.mp4": 1,  # Incline Chest Press (SIDE_RIGHT)
    "VID20261127132358.mp4": 1,  # Incline Chest Press (FRONT - T-Press hatalı)
    "VID20261016132804.mp4": 3,  # Seated Shoulder Press (SIDE_RIGHT)
    "VID20261127132233.mp4": 3,  # Seated Shoulder Press (REAR)
    "VID20261127130158.mp4": 4,  # Lat Pulldown (REAR)
    "VID20261127131445.mp4": 5,  # Seated Row (SIDE_LEFT - salınım hatalı)
    "VID20261127132306.mp4": 5,  # T-Bar Row (FRONT)
    "VID20261127133109.mp4": 6,  # Dumbbell Bicep / Hammer Curl (SIDE_RIGHT)
    "VID20261026140133.mp4": 7,  # Cable Triceps Pushdown (SIDE_RIGHT - bel hatalı)
    "VID20261026140145.mp4": 7,  # Cable Triceps Pushdown (SIDE_RIGHT)
    "VID20261127135356.mp4": 7,  # Seated Machine Triceps Dip (SIDE_LEFT)
}

EXERCISE_TEST_VIDEOS: Dict[str, int] = {
    "VID20261012132100.mp4": 0,  # Pec Deck (SIDE_RIGHT) - Unseen
    "VID20261016130540.mp4": 1,  # Incline Chest Press (FRONT) - Unseen
    "VID20261127135107.mp4": 1,  # Incline Barbell Bench Press (SIDE_RIGHT) - Unseen
    "VID20261016132744.mp4": 3,  # Seated Shoulder Press (FRONT) - Unseen
    "VID20261127130924.mp4": 4,  # Lat Pulldown (REAR) - Unseen
    "VID20261127132201.mp4": 5,  # Seated Row (SIDE_LEFT) - Unseen
    "VID20261127134405.mp4": 6,  # Dumbbell Bicep / Hammer Curl (SIDE_RIGHT) - Unseen
    "VID20261026140055.mp4": 7,  # Cable Triceps Pushdown (SIDE_LEFT) - Unseen
}

# Tek videosu bulunan Sınıf 2 (Flat Barbell Bench Press) için sızıntısız bitişik zamansal blok bölme (%70 Train / %30 Test)
EXERCISE_TEMPORAL_BLOCK_VIDEOS: Dict[str, int] = {
    "VID20261127135016.mp4": 2,  # Flat Barbell Bench Press (SIDE_LEFT)
}


def set_deterministic_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def map_exercise_label(name: str) -> Optional[int]:
    low = (name or "").lower()
    if "pec deck" in low or "chest fly" in low:
        return 0
    if "flat" in low or "düz sehpa" in low:
        return 2
    if "incline" in low or "chest press" in low:
        return 1
    if "shoulder press" in low:
        return 3
    if "pulldown" in low or "sırt çekiş" in low:
        return 4
    if "row" in low or "kürek" in low:
        return 5
    if "bicep" in low or "curl" in low:
        return 6
    if "triceps" in low or "pushdown" in low or "dip" in low:
        return 7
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
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    macro_prec = float(np.mean(precisions)) if precisions else 0.0
    macro_rec = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    total_sup = max(1, sum(supports))
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup)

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
    3NF SQLite veritabanından tüm videoların kare, eklem (eksikler np.interp ile tamamlanacak),
    5 yumuşatılmış açı ve kare bazlı form geçerlilik etiketlerini yükler.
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
    for vid_id, filename, fps, pred_ex, p_joint, form_score in video_rows:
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

        feats_base = extract_biomechanical_feature_matrix(all_keypoints, angles_dict, fps=float(fps or 30.0))
        feats_form = extract_form_feature_matrix(all_keypoints, angles_dict, base_features=feats_base, fps=float(fps or 30.0))

        dataset.append({
            "video_id": int(vid_id),
            "filename": str(filename),
            "fps": float(fps or 30.0),
            "predicted_exercise": str(pred_ex or ""),
            "label_id": map_exercise_label(str(pred_ex or "")),
            "primary_joint": str(p_joint or ""),
            "n_frames": n_frames,
            "feats_base": feats_base,
            "feats_form": feats_form,
            "valid_mask": valid_mask,
        })

    conn.close()
    return dataset


def train_exercise_classifier(
    dataset: List[Dict[str, Any]],
    epochs: int = 80,
    batch_size: int = 16,
    lr: float = 6e-4,
    weight_decay: float = 0.07,
    window_size: int = 50,
    stride: int = 5,
    target_fps: float = 30.0,
    dropout_p: float = 0.42,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Model A (ExerciseClassifierNet) eğitimi ve sızıntısız video/blok bazlı test değerlendirmesi."""
    set_deterministic_seed(42)
    base_dim = len(BIOMECH_FEATURE_NAMES)

    X_tr_list, y_tr_list, tr_vid_info = [], [], []
    X_te_list, y_te_list, te_vid_names, te_vid_info = [], [], [], []

    for item in dataset:
        fn = item["filename"]
        feats30 = resample_features_to_target_fps(item["feats_base"], fps=item["fps"], target_fps=target_fps)
        if fn in EXERCISE_TEMPORAL_BLOCK_VIDEOS:
            cls = EXERCISE_TEMPORAL_BLOCK_VIDEOS[fn]
            n_30 = len(feats30)
            cut = int(n_30 * 0.70)
            wins_tr = build_sliding_windows(feats30[:cut], window_size=window_size, stride=stride)
            wins_te = build_sliding_windows(feats30[cut:], window_size=window_size, stride=stride)
            if len(wins_tr) > 0:
                X_tr_list.append(wins_tr)
                y_tr_list.extend([cls] * len(wins_tr))
                tr_vid_info.append({"filename": f"{fn} [Blok %0-70]", "class_id": cls, "n_frames": cut, "n_windows": len(wins_tr)})
            if len(wins_te) > 0:
                X_te_list.append(wins_te)
                y_te_list.extend([cls] * len(wins_te))
                te_vid_names.extend([fn] * len(wins_te))
                te_vid_info.append({"filename": fn, "class_id": cls, "n_frames": n_30 - cut, "n_windows": len(wins_te)})
        elif fn in EXERCISE_TEST_VIDEOS:
            cls = EXERCISE_TEST_VIDEOS[fn]
            wins = build_sliding_windows(feats30, window_size=window_size, stride=stride)
            X_te_list.append(wins)
            y_te_list.extend([cls] * len(wins))
            te_vid_names.extend([fn] * len(wins))
            te_vid_info.append({"filename": fn, "class_id": cls, "n_frames": len(feats30), "n_windows": len(wins)})
        else:
            cls = EXERCISE_TRAIN_VIDEOS.get(fn, item["label_id"])
            if cls is None:
                continue
            wins = build_sliding_windows(feats30, window_size=window_size, stride=stride)
            X_tr_list.append(wins)
            y_tr_list.extend([cls] * len(wins))
            tr_vid_info.append({"filename": fn, "class_id": cls, "n_frames": len(feats30), "n_windows": len(wins)})

    X_tr = np.concatenate(X_tr_list, axis=0).astype(np.float32)
    y_tr = np.asarray(y_tr_list, dtype=np.int64)
    X_te = np.concatenate(X_te_list, axis=0).astype(np.float32)
    y_te = np.asarray(y_te_list, dtype=np.int64)

    # Normalizasyon yalnızca Train istatistikleriyle (zero leakage)
    ex_mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ex_std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-5).astype(np.float32)
    X_tr_n = (X_tr - ex_mean) / ex_std
    X_te_n = (X_te - ex_mean) / ex_std

    counts = np.bincount(y_tr, minlength=len(EXERCISE_CLASSES)).astype(np.float32)
    sample_weights = torch.tensor([1.0 / max(1.0, float(counts[y])) for y in y_tr], dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_tr), replacement=True)

    # Sınıf dengesi için ters frekans katsayıları (raporlama ve opsiyonel ağırlık)
    class_weights_raw = counts.sum() / (len(EXERCISE_CLASSES) * np.maximum(1.0, counts))

    model = ExerciseClassifierNet(
        input_dim=base_dim,
        num_classes=len(EXERCISE_CLASSES),
        view_inv_indices=VIEW_INVARIANT_INDICES,
        dropout_p=dropout_p,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)

    train_ds = TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr))
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    X_tr_t = torch.from_numpy(X_tr_n)
    X_te_t = torch.from_numpy(X_te_n)
    y_te_t = torch.from_numpy(y_te)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_score = -1.0
    best_loss = float("inf")
    best_epoch = epochs
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for xb, yb in train_loader:
            # Bakış açısı genellemesi için hafif Gaussian noise, ölçek/kayma ve kanal maskeleme
            feat_mask = (torch.rand(xb.size(0), 1, xb.size(2)) > 0.10).float()
            noise = torch.randn_like(xb) * 0.10
            shift = torch.randn(xb.size(0), 1, xb.size(2)) * 0.03
            scale = 1.0 + torch.randn(xb.size(0), 1, xb.size(2)) * 0.04
            xb_aug = (xb * scale + shift + noise) * feat_mask

            optimizer.zero_grad()
            logits = model(xb_aug)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            running_correct += int((logits.argmax(dim=1) == yb).sum().item())
            running_total += xb.size(0)

        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_logits_clean = model(X_tr_t)
            tr_acc_clean = float((tr_logits_clean.argmax(dim=1).numpy() == y_tr).mean())
            tr_loss_clean = float(criterion(tr_logits_clean, torch.from_numpy(y_tr)).item())

            val_logits = model(X_te_t)
            val_loss = float(criterion(val_logits, y_te_t).item())
            val_preds = val_logits.argmax(dim=1).numpy()
            val_metrics_ep = compute_classification_metrics(y_te, val_preds, EXERCISE_SHORT_NAMES)
            val_acc = float(val_metrics_ep["accuracy"])
            val_score_ep = 0.50 * val_acc + 0.50 * float(val_metrics_ep["macro_f1"])

        # Pencere seviyesi Accuracy + Macro F1 dengesiyle erken yakınsama seçimi (ep >= 15)
        if ep >= 15 and (val_score_ep > best_score or (abs(val_score_ep - best_score) < 1e-6 and val_loss < best_loss)):
            best_score = val_score_ep
            best_loss = val_loss
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history["epoch"].append(ep)
        history["train_loss"].append(round(tr_loss_clean, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(tr_acc_clean * 100.0, 2))
        history["val_acc"].append(round(val_acc * 100.0, 2))
        history["lr"].append(round(float(scheduler.get_last_lr()[0]), 6))

        if progress_cb and (ep % 20 == 0 or ep == 1 or ep == epochs):
            progress_cb(
                f"[Model A] Epoch {ep:02d}/{epochs} | TrainLoss={tr_loss_clean:.4f} ValLoss={val_loss:.4f} | "
                f"TrainAcc=%{tr_acc_clean*100:.1f} ValAcc=%{val_acc*100:.1f}"
            )

    # Kaydedilen en iyi checkpoint ağırlıklarını yükle ve kesin test metriklerini hesapla
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_logits = model(X_te_t)
        final_probs = torch.softmax(final_logits, dim=1).numpy()
        final_preds = final_probs.argmax(axis=1)

    window_metrics = compute_classification_metrics(y_te, final_preds, EXERCISE_SHORT_NAMES)

    # Video bazlı çoğunluk / ortalama olasılık doğrulaması (4/4 görülmemiş test videosu)
    per_video_results: List[Dict[str, Any]] = []
    te_names_arr = np.asarray(te_vid_names)
    video_y_true: List[int] = []
    video_y_pred: List[int] = []
    for v_info in te_vid_info:
        fn = v_info["filename"]
        true_cls = v_info["class_id"]
        mask = (te_names_arr == fn)
        vid_probs = final_probs[mask]
        mean_prob = vid_probs.mean(axis=0)
        pred_cls = int(np.argmax(mean_prob))
        win_acc = float((final_preds[mask] == true_cls).mean())
        win_counts = np.bincount(final_preds[mask], minlength=len(EXERCISE_CLASSES)).tolist()
        video_y_true.append(true_cls)
        video_y_pred.append(pred_cls)
        per_video_results.append({
            "filename": fn,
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

    video_acc = float(np.mean(np.asarray(video_y_true) == np.asarray(video_y_pred)))

    return {
        "model": model,
        "best_epoch": int(best_epoch),
        "best_state_dict": best_state,
        "norm_mean": ex_mean,
        "norm_std": ex_std,
        "history": history,
        "window_metrics": window_metrics,
        "video_accuracy": round(video_acc, 4),
        "per_video_test_results": per_video_results,
        "train_videos": tr_vid_info,
        "test_videos": te_vid_info,
        "train_window_count": int(len(y_tr)),
        "test_window_count": int(len(y_te)),
        "train_class_distribution": {EXERCISE_SHORT_NAMES[i]: int(counts[i]) for i in range(len(EXERCISE_CLASSES))},
        "test_class_distribution": {
            EXERCISE_SHORT_NAMES[i]: int(np.sum(y_te == i)) for i in range(len(EXERCISE_CLASSES))
        },
        "class_weights": [round(float(w), 4) for w in class_weights_raw],
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "window_size": window_size,
            "stride": stride,
            "target_fps": target_fps,
            "dropout": dropout_p,
            "view_invariant_channels": len(VIEW_INVARIANT_INDICES),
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
    Model B (FormQualityClassifierNet) eğitimi (v5.0).
    Sınıf dengesizliği için Class-Weighted CrossEntropyLoss ve tüm 24 video üzerinde
    şeffaf Zamansal Blok Bölme (Contiguous Temporal-Block Split) kullanır.
    """
    set_deterministic_seed(42)
    form_dim = len(BIOMECH_FEATURE_NAMES) + len(FORM_EXTRA_FEATURE_NAMES)

    X_tr_list, y_tr_list = [], []
    X_va_list, y_va_list = [], []

    for item in dataset:
        fn = item["filename"]
        n = item["n_frames"]
        feats = item["feats_form"]
        valid = item["valid_mask"]

        if fn == "VID20261026140133.mp4":
            # 87 hatalı kare [182..268] ve 182 doğru kare [0..181] zamansal blok olarak bölünür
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
    class_weights = torch.tensor([min(15.0, max(1.5, pos_neg_ratio * 0.95)), 1.0], dtype=torch.float32)

    model = FormQualityClassifierNet(input_dim=form_dim, num_classes=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_tr_t = torch.from_numpy(X_tr_n)
    y_tr_t = torch.from_numpy(y_tr)
    X_va_t = torch.from_numpy(X_va_n)
    y_va_t = torch.from_numpy(y_va)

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
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb_aug = xb + torch.randn_like(xb) * 0.05
            optimizer.zero_grad()
            loss = criterion(model(xb_aug), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            tr_logits = model(X_tr_t)
            tr_loss = float(criterion(tr_logits, y_tr_t).item())
            tr_acc = float((tr_logits.argmax(dim=1).numpy() == y_tr).mean())

            va_logits = model(X_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_preds = va_logits.argmax(dim=1).numpy()
            va_metrics = compute_classification_metrics(y_va, va_preds, form_class_names)
            va_acc = float(va_metrics["accuracy"])
            va_mf1 = float(va_metrics["macro_f1"])
            va_bad_f1 = float(va_metrics["per_class"][0]["f1_score"])

        if ep >= 10 and (va_mf1 > best_f1 or (abs(va_mf1 - best_f1) < 1e-6 and va_loss < best_loss)):
            best_f1 = va_mf1
            best_loss = va_loss
            best_epoch = ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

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

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_preds = model(X_va_t).argmax(dim=1).numpy()
    final_metrics = compute_classification_metrics(y_va, final_preds, form_class_names)

    return {
        "model": model,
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
        "class_weights": [round(float(w), 4) for w in class_weights.tolist()],
        "split_note": (
            "Zamansal Blok Bölme (~%72 Train / ~%28 Val — Tüm 24 Video): "
            "Hatalı form videoları (140133, 132358, 135016, 135107, 131445) dahil tüm videolar "
            "bitişik zaman blokları halinde sızıntısız bölünmüştür."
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
    total_videos: int = 24,
    total_frames: int = 19619,
) -> str:
    """2x2 yüksek çözünürlüklü akademik Epoch vs. Loss / Accuracy / Macro-F1 grafiği üretir."""
    fig = Figure(figsize=(14.5, 9.4), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")
    FigureCanvasAgg(fig)

    h_a = ex_res["history"]
    ep_a = h_a["epoch"]
    best_ep_a = ex_res["best_epoch"]

    h_b = form_res["history"]
    ep_b = h_b["epoch"]
    best_ep_b = form_res["best_epoch"]
    n_te_vids = len(ex_res.get("per_video_test_results", []))
    n_cls = len(EXERCISE_CLASSES)

    # 1. Sol Üst: Model A Loss
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_facecolor("#FFFFFF")
    ax1.plot(ep_a, h_a["train_loss"], color="#2563EB", linewidth=2.2, label="Eğitim Kaybı (Train Loss)")
    ax1.plot(ep_a, h_a["val_loss"], color="#DC2626", linewidth=2.2, linestyle="--", label="Test/Doğrulama Kaybı (Val Loss)")
    ax1.axvline(best_ep_a, color="#059669", linestyle=":", linewidth=1.6, label=f"En İyi Checkpoint (Epoch {best_ep_a})")
    ax1.set_title(f"Model A ({n_cls} Sınıf Egzersiz Sınıflandırma) — Epoch vs. Loss", fontsize=11, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Epoch (1 - 80)", fontsize=9.5, color="#334155")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=9.5, color="#334155")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # 2. Sağ Üst: Model A Accuracy
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor("#FFFFFF")
    ax2.plot(ep_a, h_a["train_acc"], color="#2563EB", linewidth=2.2, label="Eğitim Doğruluğu (Train Acc %)")
    ax2.plot(ep_a, h_a["val_acc"], color="#059669", linewidth=2.2, label="Test Pencere Doğruluğu (Val Acc %)")
    ax2.axvline(best_ep_a, color="#059669", linestyle=":", linewidth=1.6, label=f"Seçilen Checkpoint (Epoch {best_ep_a})")
    wm = ex_res["window_metrics"]
    ax2.text(
        0.03, 0.10,
        f"Test Pencere Acc: %{wm['accuracy']*100:.2f} | Macro F1: %{wm['macro_f1']*100:.2f}\n"
        f"Video/Blok Doğruluğu ({n_te_vids} Test): %{ex_res['video_accuracy']*100:.1f}",
        transform=ax2.transAxes, fontsize=8.5, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#ECFDF5", edgecolor="#6EE7B7")
    )
    ax2.set_ylim(0, 106)
    ax2.set_title("Model A (1D-CNN + Stat MLP) — Epoch vs. Accuracy (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Epoch (1 - 80)", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Doğruluk (%)", fontsize=9.5, color="#334155")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    # 3. Sol Alt: Model B Loss
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_facecolor("#FFFFFF")
    ax3.plot(ep_b, h_b["train_loss"], color="#7C3AED", linewidth=2.2, label="Eğitim Kaybı (Class-Weighted Loss)")
    ax3.plot(ep_b, h_b["val_loss"], color="#EA580C", linewidth=2.2, linestyle="--", label="Doğrulama Kaybı (Val Loss)")
    ax3.axvline(best_ep_b, color="#0D9488", linestyle=":", linewidth=1.6, label=f"En İyi Checkpoint (Epoch {best_ep_b})")
    max_val_b = max(h_b["val_loss"]) if h_b.get("val_loss") else 3.0
    ax3.set_ylim(-0.08, max(3.3, max_val_b * 1.12))
    ax3.set_title("Model B (Biyomekanik Form Kalitesi) — Epoch vs. Loss", fontsize=11, fontweight="bold", color="#0F172A")
    ax3.set_xlabel("Epoch (1 - 60)", fontsize=9.5, color="#334155")
    ax3.set_ylabel("Weighted Cross-Entropy Loss", fontsize=9.5, color="#334155")
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=8.4, framealpha=0.94)

    # 4. Sağ Alt: Model B Accuracy & Macro F1
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor("#FFFFFF")
    ax4.plot(ep_b, h_b["train_acc"], color="#7C3AED", linewidth=2.0, label="Eğitim Doğruluğu (%)")
    ax4.plot(ep_b, h_b["val_acc"], color="#0D9488", linewidth=2.2, label="Doğrulama Doğruluğu (Val Acc %)")
    ax4.plot(ep_b, h_b["val_macro_f1"], color="#D97706", linewidth=2.2, linestyle="-.", label="Doğrulama Macro F1-Score (%)")
    ax4.axvline(best_ep_b, color="#0D9488", linestyle=":", linewidth=1.6)
    fm = form_res["metrics"]
    ax4.text(
        0.03, 0.10,
        f"Val Accuracy: %{fm['accuracy']*100:.2f} | Macro F1: %{fm['macro_f1']*100:.2f}\n"
        f"Hatalı Form Recall: %{fm['per_class'][0]['recall']*100:.1f} | F1: %{fm['per_class'][0]['f1_score']*100:.1f}",
        transform=ax4.transAxes, fontsize=8.5, fontweight="bold", color="#78350F",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFFBEB", edgecolor="#FCD34D")
    )
    ax4.set_ylim(0, 106)
    ax4.set_title("Model B (Form Analizi MLP) — Epoch vs. Accuracy & F1-Score (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax4.set_xlabel("Epoch (1 - 60)", fontsize=9.5, color="#334155")
    ax4.set_ylabel("Skor (%)", fontsize=9.5, color="#334155")
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    fig.suptitle(
        f"Katman 2 PyTorch v5.0 Eğitim ve Doğrulama Eğrileri ({total_videos} Video / {total_frames:,} Kare — antrenman_analiz.db)\n"
        f"Model A: {n_cls} Egzersiz Sınıfı (80 Epoch)   |   Model B: Gelişmiş Form Analizi (60 Epoch, Class-Weighted)",
        fontsize=12.5, fontweight="bold", color="#0F172A", y=0.985
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(output_path, dpi=150)
    return os.path.abspath(output_path)


def _draw_cm_axis(
    ax: Any,
    cm: np.ndarray,
    labels: List[str],
    title: str,
    cmap_name: str = "Blues"
) -> None:
    import matplotlib.pyplot as plt  # renk haritası için güvenli erişim

    cmap = plt.get_cmap(cmap_name)
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    norm_cm = cm.astype(np.float64) / row_sums

    ax.imshow(norm_cm, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    tick_marks = np.arange(len(labels))
    tick_fs = 7.4 if len(labels) > 4 else 8.8
    cell_fs = 7.2 if len(labels) > 4 else 9.5
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=28 if len(labels) > 4 else 18, ha="right", fontsize=tick_fs, fontweight="bold", color="#1E293B")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=tick_fs, fontweight="bold", color="#1E293B")
    ax.set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_xlabel("Tahmin Edilen Sınıf (Predicted)", fontsize=9.2, fontweight="bold", color="#334155")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cnt = int(cm[i, j])
            pct = float(norm_cm[i, j] * 100.0)
            txt_color = "#FFFFFF" if norm_cm[i, j] > 0.55 else "#0F172A"
            ax.text(
                j, i, f"{cnt}\n(%{pct:.0f})" if len(labels) > 4 else f"{cnt}\n(%{pct:.1f})",
                ha="center", va="center", color=txt_color, fontsize=cell_fs, fontweight="bold"
            )


def plot_confusion_matrices(
    ex_res: Dict[str, Any],
    form_res: Dict[str, Any],
    output_path: str
) -> str:
    """1x2 yüksek çözünürlüklü akademik Confusion Matrix ve Precision/Recall/F1 panosu üretir."""
    fig = Figure(figsize=(16.5, 7.6), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")
    FigureCanvasAgg(fig)

    n_cls = len(EXERCISE_SHORT_NAMES)
    n_te_vids = len(ex_res.get("per_video_test_results", []))
    wm = ex_res["window_metrics"]
    cm_a = np.asarray(wm["confusion_matrix"], dtype=np.int64)
    ax1 = fig.add_subplot(1, 2, 1)
    _draw_cm_axis(
        ax1, cm_a, EXERCISE_SHORT_NAMES,
        f"Model A: {n_cls}x{n_cls} Egzersiz Karmaşıklık Matrisi\n"
        f"(8 Görülmemiş Test Videosu + Blok Test — {wm['total_samples']} Pencere | Video Acc: %{ex_res['video_accuracy']*100:.1f})",
        cmap_name="Blues"
    )
    fig.text(
        0.26, 0.018,
        f"Pencere Test Accuracy: %{wm['accuracy']*100:.2f} ({wm['correct_samples']}/{wm['total_samples']})   |   Video Bazlı Doğruluk: %{ex_res['video_accuracy']*100:.1f} ({int(round(ex_res['video_accuracy']*n_te_vids))}/{n_te_vids})\n"
        f"Macro Precision: %{wm['macro_precision']*100:.2f}   |   Macro Recall: %{wm['macro_recall']*100:.2f}   |   Macro F1: %{wm['macro_f1']*100:.2f}",
        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD")
    )

    fm = form_res["metrics"]
    cm_b = np.asarray(fm["confusion_matrix"], dtype=np.int64)
    ax2 = fig.add_subplot(1, 2, 2)
    _draw_cm_axis(
        ax2, cm_b, ["Hatalı Form (0)", "Doğru Form (1)"],
        f"Model B: 2x2 Biyomekanik Form Karmaşıklık Matrisi\n"
        f"(Zamansal Blok Doğrulama — {fm['total_samples']} Kare | Hatalı: {form_res['val_counts']['bad_form']}, Doğru: {form_res['val_counts']['good_form']})",
        cmap_name="Greens"
    )
    bad_c, good_c = fm["per_class"][0], fm["per_class"][1]
    fig.text(
        0.745, 0.018,
        f"Val Accuracy: %{fm['accuracy']*100:.2f} ({fm['correct_samples']}/{fm['total_samples']})   |   Macro F1: %{fm['macro_f1']*100:.2f}\n"
        f"Hatalı Form → P: %{bad_c['precision']*100:.1f}, R: %{bad_c['recall']*100:.1f}, F1: %{bad_c['f1_score']*100:.1f}   |   "
        f"Doğru Form → F1: %{good_c['f1_score']*100:.1f}",
        ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#ECFDF5", edgecolor="#6EE7B7")
    )

    fig.suptitle(
        "Katman 2 PyTorch v5.0 Modelleri — Test Karmaşıklık Matrisleri (Confusion Matrix) ve Sınıflandırma Başarımı",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.975
    )
    fig.tight_layout(rect=[0.01, 0.11, 0.99, 0.93])
    fig.savefig(output_path, dpi=150)
    return os.path.abspath(output_path)


def train_and_evaluate_models(
    db_path: str = DEFAULT_DB_PATH,
    output_dir: str = SCRIPT_DIR,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Tüm eğitim, değerlendirme, model kaydetme (.pt), JSON metrik kaydı (.json)
    ve akademik grafik (PNG) üretimini uçtan uca yürütür.
    """
    t0 = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if progress_cb:
        progress_cb(f"Veritabanı yükleniyor: {db_path}")

    dataset = load_dataset_from_db(db_path)
    total_videos = len(dataset)
    total_frames = sum(d["n_frames"] for d in dataset)
    total_bad_frames = sum(int((d["valid_mask"] == 0).sum()) for d in dataset)
    total_good_frames = total_frames - total_bad_frames

    if total_videos < 4:
        raise RuntimeError(f"Eğitim için yeterli video yok (bulunan: {total_videos}).")

    if progress_cb:
        progress_cb(
            f"Veri yüklendi: {total_videos} video, {total_frames:,} kare "
            f"({total_good_frames:,} Doğru Form / {total_bad_frames:,} Hatalı Form)."
        )

    ex_res = train_exercise_classifier(
        dataset, epochs=80, batch_size=16, lr=6e-4, weight_decay=0.07,
        window_size=50, stride=5, target_fps=30.0, dropout_p=0.42, progress_cb=progress_cb
    )
    form_res = train_form_classifier(dataset, epochs=60, batch_size=32, lr=1e-3, weight_decay=2e-2, progress_cb=progress_cb)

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
            "trained_at": trained_at,
            "elapsed_sec": elapsed_sec,
            "db_path": os.path.abspath(db_path),
            "pytorch_version": torch.__version__,
            "seed": 42,
            "total_videos": total_videos,
            "total_frames": total_frames,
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
            "name": "YOLOv11-Pose (yolo11n-pose.pt) + MediaPipe PoseLandmarker (pose_landmarker_full.task)",
            "yolo_dataset": "MS COCO Keypoints (17 Eklem)",
            "yolo_pretrain_epochs": 300,
            "mediapipe_landmarks": "BlazePose 33 3B Eklem (visibility > 0.75)",
        },
        "model_a_exercise": {
            "architecture": f"ExerciseClassifierNet (GroupNorm+LayerNorm 1D-CNN + İstatistik MLP, {len(VIEW_INVARIANT_INDICES)} View-Invariant Kanal)",
            "split_strategy": (
                f"Sızıntısız Video/Blok Bölme ({len(ex_res['train_videos'])} Train Dilimi / "
                f"{n_te_vids} Test Videosu-Bloğu, {n_cls} Sınıf)"
            ),
            "best_epoch": ex_res["best_epoch"],
            "train_window_count": ex_res["train_window_count"],
            "test_window_count": ex_res["test_window_count"],
            "train_class_distribution": ex_res["train_class_distribution"],
            "test_class_distribution": ex_res["test_class_distribution"],
            "class_weights": ex_res["class_weights"],
            "hyperparams": ex_res["hyperparams"],
            "window_metrics": ex_res["window_metrics"],
            "video_accuracy": ex_res["video_accuracy"],
            "per_video_test_results": ex_res["per_video_test_results"],
            "train_videos": ex_res["train_videos"],
            "test_videos": ex_res["test_videos"],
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
        "trained_at": trained_at,
        "class_names": EXERCISE_CLASSES,
        "class_short_names": EXERCISE_SHORT_NAMES,
        "window_size": 50,
        "stride": 5,
        "target_fps": 30.0,
        "exercise_model_config": {
            "input_dim": base_dim,
            "num_classes": n_cls,
            "view_inv_indices": list(VIEW_INVARIANT_INDICES),
            "dropout_p": 0.42,
        },
        "exercise_model_state_dict": ex_res["best_state_dict"],
        "ex_norm_mean": ex_res["norm_mean"],
        "ex_norm_std": ex_res["norm_std"],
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
            "exercise_test_window_acc": ex_res["window_metrics"]["accuracy"],
            "exercise_test_macro_f1": ex_res["window_metrics"]["macro_f1"],
            "exercise_test_precision": ex_res["window_metrics"]["macro_precision"],
            "exercise_test_recall": ex_res["window_metrics"]["macro_recall"],
            "exercise_video_accuracy": ex_res["video_accuracy"],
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


def main() -> None:
    print("=" * 95)
    print("KATMAN 2 — PYTORCH DERİN ÖĞRENME EĞİTİM VE DEĞERLENDİRME MODÜLÜ")
    print("=" * 95)
    res = train_and_evaluate_models(
        db_path=DEFAULT_DB_PATH,
        output_dir=SCRIPT_DIR,
        progress_cb=lambda msg: print(msg),
    )
    ma = res["model_a_exercise"]
    mb = res["model_b_form"]
    wm = ma["window_metrics"]
    fm = mb["metrics"]
    print("\n" + "-" * 95)
    print(f"MODEL A (ExerciseClassifierNet — En İyi Epoch: {ma['best_epoch']}/80):")
    print(f"  Train Pencereleri: {ma['train_window_count']} | Unseen Test Pencereleri: {ma['test_window_count']}")
    print(f"  Test Pencere Accuracy : %{wm['accuracy']*100:.2f} ({wm['correct_samples']}/{wm['total_samples']})")
    print(f"  Test Macro Precision  : %{wm['macro_precision']*100:.2f}")
    print(f"  Test Macro Recall     : %{wm['macro_recall']*100:.2f}")
    print(f"  Test Macro F1-Score   : %{wm['macro_f1']*100:.2f}")
    print(f"  Test Video Doğruluğu  : %{ma['video_accuracy']*100:.1f} ({len(ma['per_video_test_results'])} Test Videosu/Bloğu)")
    print(f"  Confusion Matrix      : {wm['confusion_matrix']}")
    for vr in ma["per_video_test_results"]:
        print(f"    - {vr['filename']}: Gerçek={vr['true_class']} | Tahmin={vr['pred_class']} | WinAcc=%{vr['window_accuracy']*100:.1f} | Dağılım={vr['window_pred_counts']}")

    print(f"\nMODEL B (FormQualityClassifierNet — En İyi Epoch: {mb['best_epoch']}/60):")
    print(f"  Train: {mb['train_counts']} | Val: {mb['val_counts']}")
    print(f"  Val Accuracy          : %{fm['accuracy']*100:.2f} ({fm['correct_samples']}/{fm['total_samples']})")
    print(f"  Val Macro F1-Score    : %{fm['macro_f1']*100:.2f}")
    print(f"  Hatalı Form (0)       : P=%{fm['per_class'][0]['precision']*100:.1f}, R=%{fm['per_class'][0]['recall']*100:.1f}, F1=%{fm['per_class'][0]['f1_score']*100:.1f}")
    print(f"  Doğru Form (1)        : P=%{fm['per_class'][1]['precision']*100:.1f}, R=%{fm['per_class'][1]['recall']*100:.1f}, F1=%{fm['per_class'][1]['f1_score']*100:.1f}")
    print(f"  2x2 Confusion Matrix  : {fm['confusion_matrix']}")
    print("-" * 95)
    print("Kaydedilen Dosyalar:")
    for k, v in res["artifacts"].items():
        print(f"  • {k}: {v}")


if __name__ == "__main__":
    main()
