#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 2 (Madde 4-9): Kapsamlı Model A Değerlendirme, Karşılaştırma ve Ablasyon Runner'ı.

Kurgu:
  1. CV Karşılaştırması (2 kurgu × 6 model × 5 tohum [42, 102, 202, 302, 402]):
     - clip_stratified vs source_grouped (StratifiedGroupKFold, grup = kaynak video)
     - Modeller: rf_win_stats, lgbm_win_stats, simple_1d_cnn, bilstm, stgcn_biomech, tcn_bigru_attn
  2. Ablasyonlar (source_grouped CV, tcn_bigru_attn, 3 tohum [42, 102, 202]):
     - full_baseline (kalite=Açık, YOLO=Açık, artırma=Açık, salon_egitim=Açık)
     - no_quality_filter
     - no_yolo_fusion (MediaPipe-only önbellek)
     - no_augmentation
     - no_gym_train

Her koşu experiments/asama2/runs/<run_id>.json olarak kaydedilir (kaldığı yerden devam destekli).
Tüm CSV ve istatistikler (Wilson %95 CI, video-düzeyi birincil + pencere-düzeyi ikincil metrikler,
8 örtüşen test videosu hariç test_clean_61 dahil) buradan deterministik üretilir.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kas_analiz_sistemi import (  # noqa: E402
    BIOMECH_FEATURE_NAMES,
    EXERCISE_CLASSES,
    EXERCISE_SHORT_NAMES,
    VIEW_INVARIANT_INDICES,
    ExerciseClassifierNet,
    aggregate_window_probs,
    build_sliding_windows,
    resample_features_to_target_fps,
)
from egitim_ve_degerlendirme import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_CLIP_SOURCE_CSV,
    DEFAULT_DB_PATH,
    DEFAULT_GYM_RAW_CACHE_DIR,
    _augment_batch_v6,
    _evaluate_loader,
    _set_windows_keep_awake,
    build_cv_folds,
    compute_classification_metrics,
    load_cached_v6_dataset,
    load_clip_group_map,
    load_dataset_from_db,
    load_gym_raw_cache,
    set_deterministic_seed,
)

SEEDS_5 = [42, 102, 202, 302, 402]
SEEDS_ABL = [42, 102, 202]
ALL_MODELS = ["rf_win_stats", "lgbm_win_stats", "simple_1d_cnn", "bilstm", "stgcn_biomech", "tcn_bigru_attn"]

DEFAULT_MP_CACHE_DIR = os.path.join(REPO_ROOT, "dataset_cache_v6_mp_only")
DEFAULT_MP_GYM_DIR = os.path.join(DEFAULT_MP_CACHE_DIR, "user_gym_raw")
DEFAULT_OVERLAP_CSV = os.path.join(REPO_ROOT, "experiments", "asama2", "test_overlap.csv")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "experiments", "asama2")


# ============================================================================
# İstatistiksel Yardımcılar (Wilson %95 Güven Aralığı & Video Düzeyi Metrikler)
# ============================================================================

def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """Binom oranı (k/n) için Wilson %95 güven aralığı (z = 1.959964)."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    z2 = z * z
    p = float(k) / float(n)
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 22) -> float:
    """Destek > 0 olan sınıflar üzerinden Macro F1 skoru."""
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        if tp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s)) if f1s else 0.0


def extract_window_stats_features(X_win: np.ndarray) -> np.ndarray:
    """(N, T, D) pencerelerden (N, D*8) [mean, std, min, max, range, q25, q75, mean(|dx|)] çıkarır."""
    if len(X_win) == 0:
        return np.zeros((0, 256), dtype=np.float32)
    dx = np.zeros_like(X_win)
    dx[:, 1:, :] = X_win[:, 1:, :] - X_win[:, :-1, :]
    mx = X_win.max(axis=1)
    mn = X_win.min(axis=1)
    stats = np.concatenate(
        [
            X_win.mean(axis=1),
            X_win.std(axis=1),
            mn,
            mx,
            mx - mn,
            np.percentile(X_win, 25, axis=1),
            np.percentile(X_win, 75, axis=1),
            np.abs(dx).mean(axis=1),
        ],
        axis=1,
    )
    return np.nan_to_num(stats, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def build_window_tensors(
    items_list: List[Dict[str, Any]],
    window_size: int = 60,
    win_stride: int = 10,
    target_fps: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    base_dim = len(BIOMECH_FEATURE_NAMES)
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
            "short_filename": it.get("short_filename", os.path.basename(it["filename"])),
            "cache_key": it.get("cache_key", ""),
            "class_id": cls,
            "domain": it.get("domain", "unknown"),
            "group_id": it.get("group_id", it["filename"]),
            "n_windows": len(wins),
        })
    if not x_l:
        return (
            np.zeros((0, window_size, base_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
            np.array([], dtype=object),
            [],
        )
    return (
        np.concatenate(x_l, axis=0).astype(np.float32),
        np.asarray(y_l, dtype=np.int64),
        np.asarray(w_l, dtype=np.float32),
        np.asarray(vnames, dtype=object),
        vinfo,
    )


def summarize_video_predictions(
    vid_info_list: List[Dict[str, Any]],
    win_vid_names: np.ndarray,
    win_probs: np.ndarray,
    overlap_test_names: Optional[set] = None,
    num_classes: int = 22,
) -> Dict[str, Any]:
    """Kare/pencere olasılıklarını video bazında birleştirip tüm birincil + ikincil metrikleri hesaplar."""
    records: List[Dict[str, Any]] = []
    y_true_v, y_pred_v = [], []
    top2_hits = 0
    top3_hits = 0
    win_correct = 0
    win_total = 0

    ov_set = overlap_test_names or set()

    for vi in vid_info_list:
        fn = vi["filename"]
        cls = int(vi["class_id"])
        mask = (win_vid_names == fn)
        if not np.any(mask):
            continue
        vp = win_probs[mask]
        vpreds = vp.argmax(axis=1)
        win_correct += int((vpreds == cls).sum())
        win_total += int(len(vpreds))

        mean_prob = aggregate_window_probs(vp)
        ranked = np.argsort(mean_prob)[::-1]
        pred_cls = int(ranked[0])
        if cls in ranked[:2]:
            top2_hits += 1
        if cls in ranked[:3]:
            top3_hits += 1

        y_true_v.append(cls)
        y_pred_v.append(pred_cls)

        is_overlap = (vi.get("domain") == "kaggle_test") and (
            (vi.get("short_filename", "") in ov_set)
            or (f"{vi.get('folder', '')}/{vi.get('short_filename', '')}" in ov_set)
            or (fn in ov_set)
        )
        records.append({
            "filename": fn,
            "domain": vi.get("domain", "unknown"),
            "group_id": vi.get("group_id", fn),
            "true_class_id": cls,
            "true_class": EXERCISE_SHORT_NAMES[cls],
            "pred_class_id": pred_cls,
            "pred_class": EXERCISE_SHORT_NAMES[pred_cls],
            "top2_hit": bool(cls in ranked[:2]),
            "top3_hit": bool(cls in ranked[:3]),
            "pred_confidence": round(float(mean_prob[pred_cls]), 4),
            "true_class_prob": round(float(mean_prob[cls]), 4),
            "is_correct": bool(pred_cls == cls),
            "overlap_with_train": bool(is_overlap),
            "n_windows": int(mask.sum()),
            "window_acc": round(float((vpreds == cls).mean()), 4),
        })

    yt = np.asarray(y_true_v, dtype=np.int64)
    yp = np.asarray(y_pred_v, dtype=np.int64)
    n_v = len(yt)
    k_v = int((yt == yp).sum())
    acc_v = float(k_v / max(1, n_v))
    ci_low, ci_high = wilson_ci_95(k_v, n_v)
    mf1_v = compute_macro_f1(yt, yp, num_classes)

    def _subset_stats(sub_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub_recs:
            return {"n": 0, "correct": 0, "acc": 0.0, "ci_low": 0.0, "ci_high": 0.0, "macro_f1": 0.0, "top2": 0.0, "top3": 0.0}
        s_yt = np.asarray([r["true_class_id"] for r in sub_recs], dtype=np.int64)
        s_yp = np.asarray([r["pred_class_id"] for r in sub_recs], dtype=np.int64)
        sn = len(sub_recs)
        sk = int((s_yt == s_yp).sum())
        sci_l, sci_h = wilson_ci_95(sk, sn)
        return {
            "n": sn,
            "correct": sk,
            "acc": round(sk / sn, 4),
            "ci_low": round(sci_l, 4),
            "ci_high": round(sci_h, 4),
            "macro_f1": round(compute_macro_f1(s_yt, s_yp, num_classes), 4),
            "top2": round(float(np.mean([r["top2_hit"] for r in sub_recs])), 4),
            "top3": round(float(np.mean([r["top3_hit"] for r in sub_recs])), 4),
        }

    # Karmaşıklık matrisi (video düzeyi)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_i, p_i in zip(yt, yp):
        cm[t_i, p_i] += 1

    clean_recs = [r for r in records if not r["overlap_with_train"]]
    kag_recs = [r for r in records if r["domain"] == "kaggle_test"]
    kag_clean_recs = [r for r in kag_recs if not r["overlap_with_train"]]
    gym_recs = [r for r in records if r["domain"] == "user_gym_test"]

    return {
        "n_videos": n_v,
        "correct_videos": k_v,
        "video_acc": round(acc_v, 4),
        "video_ci95_low": round(ci_low, 4),
        "video_ci95_high": round(ci_high, 4),
        "video_macro_f1": round(mf1_v, 4),
        "video_top2_acc": round(float(top2_hits / max(1, n_v)), 4),
        "video_top3_acc": round(float(top3_hits / max(1, n_v)), 4),
        "n_windows": win_total,
        "window_acc": round(float(win_correct / max(1, win_total)), 4),
        "clean_subset": _subset_stats(clean_recs),
        "kaggle_subset": _subset_stats(kag_recs),
        "kaggle_clean_subset": _subset_stats(kag_clean_recs),
        "gym_subset": _subset_stats(gym_recs),
        "video_confusion_matrix": cm.tolist(),
        "records": records,
    }


# ============================================================================
# Karşılaştırma Modelleri (1D-CNN, BiLSTM, Biyomekanik ST-GCN)
# ============================================================================

class Simple1DCNN(nn.Module):
    """Temel 1D Evrişimli Zaman Serisi Sınıflandırıcı ([x, dx] 64 kanal)."""

    def __init__(self, input_dim: int = 32, num_classes: int = 22, dropout_p: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_dim * 2, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.5),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.7),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        feats = torch.cat([x, dx], dim=2).transpose(1, 2)  # (B, 64, T)
        h = self.net(feats)
        pooled = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=1)
        return self.head(pooled)


class BiLSTMClassifier(nn.Module):
    """Temel 2-Katmanlı Çift Yönlü LSTM Sınıflandırıcı ([x, dx] 64 kanal)."""

    def __init__(self, input_dim: int = 32, num_classes: int = 22, dropout_p: float = 0.35):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim * 2,
            hidden_size=96,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_p,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(192 * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        seq = torch.cat([x, dx], dim=2)
        out, _ = self.lstm(seq)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        return self.head(pooled)


class _STGCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, A_hat: torch.Tensor, stride_t: int = 1, dropout_p: float = 0.25):
        super().__init__()
        self.register_buffer("A_hat", A_hat)
        self.gcn = nn.Conv2d(in_c, out_c, kernel_size=1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Conv2d(out_c, out_c, kernel_size=(5, 1), stride=(stride_t, 1), padding=(2, 0)),
            nn.BatchNorm2d(out_c),
        )
        self.res = (
            nn.Identity()
            if (in_c == out_c and stride_t == 1)
            else nn.Sequential(nn.Conv2d(in_c, out_c, kernel_size=1, stride=(stride_t, 1)), nn.BatchNorm2d(out_c))
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V)
        gx = torch.einsum("nctv,vw->nctw", x, self.A_hat)
        gx = self.gcn(gx)
        out = self.tcn(gx) + self.res(x)
        return self.act(out)


class BiomechSTGCN(nn.Module):
    """
    8 Anatomik Bölge Düğümü (V=8) üzerinde İskelet Uzaysal-Zamansal Grafik Evrişim Ağı (ST-GCN).
    Düğümler: 0=Wrist, 1=Elbow, 2=Shoulder, 3=ChestArm, 4=Torso, 5=Hip, 6=Knee, 7=AnkleMotion.
    Her düğüm 4 temel + 4 hız farkı kanalı = 8 özellik taşır.
    """

    NODE_CHANNELS = [
        [10, 11, 13, 18],  # 0: Wrist (rel Y)
        [0, 5, 17, 29],    # 1: Elbow (angle, vel, forearm_tilt, wrist_x_vel)
        [1, 6, 12, 20],    # 2: Shoulder (angle, vel, elbow_above_sh, sh_width)
        [2, 7, 19, 30],    # 3: ChestArm (fly_angle, fly_vel, wrist_span, wrist_y_vel)
        [3, 8, 15, 26],    # 4: Torso (hip_torso_ang/vel, torso_tilt, horiz_ratio)
        [14, 16, 23, 27],  # 5: Hip (min_wr_hip, hip_knee_dy, hip_above_sh, hip_y_vel)
        [4, 9, 21, 22],    # 6: Knee (knee_ang, knee_vel, ankle_hip_dy, knee_ankle_dy)
        [24, 25, 28, 31],  # 7: AnkleMotion (wrist_below_knee, wr_ankle_dist, ankle_y_vel, energy)
    ]

    def __init__(self, num_classes: int = 22, dropout_p: float = 0.30):
        super().__init__()
        V = len(self.NODE_CHANNELS)
        node_idx = torch.tensor(self.NODE_CHANNELS, dtype=torch.long)  # (V, 4)
        self.register_buffer("node_idx", node_idx)

        A = torch.eye(V, dtype=torch.float32)
        edges = [(0, 1), (1, 2), (2, 3), (2, 4), (3, 4), (4, 5), (5, 6), (6, 7), (0, 7)]
        for u, v in edges:
            A[u, v] = 1.0
            A[v, u] = 1.0
        deg_inv_sqrt = torch.pow(A.sum(dim=1), -0.5)
        A_hat = (deg_inv_sqrt[:, None] * A) * deg_inv_sqrt[None, :]

        self.data_bn = nn.BatchNorm1d(V * 8)
        self.b1 = _STGCNBlock(8, 64, A_hat, stride_t=1, dropout_p=dropout_p * 0.6)
        self.b2 = _STGCNBlock(64, 96, A_hat, stride_t=2, dropout_p=dropout_p * 0.8)
        self.b3 = _STGCNBlock(96, 128, A_hat, stride_t=2, dropout_p=dropout_p)
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, 32)
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        # Seçilen düğüm kanalları: (N, T, V, 4)
        xv_nodes = x[:, :, self.node_idx]
        dx_nodes = dx[:, :, self.node_idx]
        g = torch.cat([xv_nodes, dx_nodes], dim=3)  # (N, T, V, 8)
        n, t, v, c = g.shape
        g_bn = self.data_bn(g.permute(0, 2, 3, 1).reshape(n, v * c, t)).reshape(n, v, c, t).permute(0, 2, 3, 1)
        h = self.b3(self.b2(self.b1(g_bn)))  # (N, 128, T', V)
        # Uzaysal düğüm ortalaması -> zamansal avg + max pool
        hv = h.mean(dim=3)  # (N, 128, T')
        pooled = torch.cat([hv.mean(dim=2), hv.max(dim=2).values], dim=1)
        return self.head(pooled)


# ============================================================================
# Tek Bir Deney Çalıştırıcı (5-Fold CV + Tek Seferlik Dış Test Değerlendirmesi)
# ============================================================================

def _load_overlap_set(overlap_csv: str) -> set:
    ov = set()
    if not os.path.isfile(overlap_csv):
        return ov
    with open(overlap_csv, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("overlap_detected", "")).strip().lower() == "true":
                ov.add(f"{r['test_class']}/{r['test_filename']}")
                ov.add(r["test_filename"])
    return ov


def _train_neural_fold(
    model_name: str,
    X_tr_n: np.ndarray,
    y_tr: np.ndarray,
    w_tr_dom: np.ndarray,
    X_va_n: np.ndarray,
    y_va: np.ndarray,
    X_te_n: np.ndarray,
    seed_f: int,
    device: torch.device,
    use_augmentation: bool,
    epochs: int = 70,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    set_deterministic_seed(seed_f)
    num_classes = len(EXERCISE_CLASSES)
    base_dim = X_tr_n.shape[2]

    if model_name == "simple_1d_cnn":
        model = Simple1DCNN(input_dim=base_dim, num_classes=num_classes, dropout_p=0.35).to(device)
        lr, wd = 1.5e-3, 3e-2
    elif model_name == "bilstm":
        model = BiLSTMClassifier(input_dim=base_dim, num_classes=num_classes, dropout_p=0.35).to(device)
        lr, wd = 1.5e-3, 3e-2
    elif model_name == "stgcn_biomech":
        model = BiomechSTGCN(num_classes=num_classes, dropout_p=0.30).to(device)
        lr, wd = 1.5e-3, 3e-2
    elif model_name == "tcn_bigru_attn":
        model = ExerciseClassifierNet(
            input_dim=base_dim,
            num_classes=num_classes,
            view_inv_indices=VIEW_INVARIANT_INDICES,
            dropout_p=0.42,
            arch="v6_tcn_gru_attn",
        ).to(device)
        lr, wd = 1.5e-3, 4e-2
    else:
        raise ValueError(f"Bilinmeyen nöral model: {model_name}")

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    sample_weights = torch.tensor(
        [float(w_tr_dom[i]) / max(1.0, float(counts[int(y_tr[i])])) for i in range(len(y_tr))],
        dtype=torch.float32,
    )
    # GPU belleğine bir kez yükle (~160 MB toplam) -> DataLoader CPU->GPU darboğazını kaldırır
    X_tr_gpu = torch.from_numpy(X_tr_n).to(device)
    y_tr_gpu = torch.from_numpy(y_tr).to(device)
    X_va_gpu = torch.from_numpy(X_va_n).to(device)
    X_te_gpu = torch.from_numpy(X_te_n).to(device)
    n_tr = len(y_tr)
    sw_gpu = sample_weights.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup_ep = min(5, max(1, epochs // 10))

    def _lr_lambda(ep_i: int) -> float:
        if ep_i < warmup_ep:
            return float(ep_i + 1) / float(warmup_ep)
        prog = float(ep_i - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def _eval_gpu(X_g: torch.Tensor, eval_bs: int = 1024) -> np.ndarray:
        model.eval()
        out_l = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for s in range(0, len(X_g), eval_bs):
                out_l.append(torch.softmax(model(X_g[s:s + eval_bs]).float(), dim=1))
        return torch.cat(out_l, dim=0).cpu().numpy()

    best_score = -1.0
    best_loss = float("inf")
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    min_select_ep = min(12, max(1, epochs // 2))
    no_improve = 0
    patience = 16

    for ep in range(1, epochs + 1):
        model.train()
        ep_idx = torch.multinomial(sw_gpu, num_samples=n_tr, replacement=True)
        for s in range(0, n_tr, batch_size):
            b_idx = ep_idx[s:s + batch_size]
            xb = X_tr_gpu[b_idx]
            yb = y_tr_gpu[b_idx]
            xb_in = _augment_batch_v6(xb) if use_augmentation else xb
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_augmentation and random.random() < 0.35 and xb_in.size(0) >= 4:
                    lam = float(np.random.beta(0.25, 0.25))
                    perm = torch.randperm(xb_in.size(0), device=device)
                    xb_mix = lam * xb_in + (1.0 - lam) * xb_in[perm]
                    logits = model(xb_mix).float()
                    log_p = F.log_softmax(logits, dim=1)
                    loss = -(lam * log_p.gather(1, yb.unsqueeze(1)).squeeze(1) + (1.0 - lam) * log_p.gather(1, yb[perm].unsqueeze(1)).squeeze(1)).mean()
                else:
                    logits = model(xb_in).float()
                    loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if ep < min_select_ep:
            continue

        val_probs = _eval_gpu(X_va_gpu)
        val_preds = val_probs.argmax(axis=1)
        val_loss = float(-np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-6, 1.0)).mean())
        val_acc = float((val_preds == y_va).mean())
        val_mf1 = compute_macro_f1(y_va, val_preds, num_classes)
        score_ep = 0.55 * val_mf1 + 0.45 * val_acc

        if score_ep > best_score or (abs(score_ep - best_score) < 1e-6 and val_loss < best_loss):
            best_score = score_ep
            best_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep >= 28 and no_improve >= patience:
            break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    va_probs_best = _eval_gpu(X_va_gpu)
    te_probs_best = _eval_gpu(X_te_gpu)
    del X_tr_gpu, y_tr_gpu, X_va_gpu, X_te_gpu, sw_gpu, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return va_probs_best, te_probs_best, {"best_epoch": int(best_epoch), "state_dict": best_state}


def _train_tabular_fold(
    model_name: str,
    X_tr_n: np.ndarray,
    y_tr: np.ndarray,
    X_va_n: np.ndarray,
    X_te_n: np.ndarray,
    seed_f: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    Xtr_s = extract_window_stats_features(X_tr_n)
    Xva_s = extract_window_stats_features(X_va_n)
    Xte_s = extract_window_stats_features(X_te_n)

    if model_name == "rf_win_stats":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed_f,
        )
    elif model_name == "lgbm_win_stats":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.06,
            num_leaves=31,
            colsample_bytree=0.7,
            subsample=0.8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed_f,
            verbose=-1,
        )
    else:
        raise ValueError(f"Bilinmeyen tablo modeli: {model_name}")

    clf.fit(Xtr_s, y_tr)
    va_probs = clf.predict_proba(Xva_s).astype(np.float32)
    te_probs = clf.predict_proba(Xte_s).astype(np.float32)
    return va_probs, te_probs, {"best_epoch": 0}


def run_single_experiment(
    run_id: str,
    experiment_group: str,
    cv_mode: str,
    model_name: str,
    seed: int,
    cached_dataset: List[Dict[str, Any]],
    db_dataset: List[Dict[str, Any]],
    group_map: Dict[str, str],
    overlap_set: set,
    runs_dir: str,
    quality_filter: bool = True,
    yolo_fusion: bool = True,
    use_augmentation: bool = True,
    include_gym_train: bool = True,
    epochs_neural: int = 75,
    save_pt_path: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    out_json = os.path.join(runs_dir, f"{run_id}.json")
    if os.path.isfile(out_json) and not force and (not save_pt_path or os.path.isfile(save_pt_path)):
        print(f"[SKIP] {run_id:<42} | cached JSON exists", flush=True)
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RUN ] {run_id:<42} | device={device.type.upper()} | start...", flush=True)

    folds_data, test_items, _ = build_cv_folds(
        cached_dataset=cached_dataset,
        db_dataset=db_dataset,
        n_folds=5,
        split_mode="grouped" if cv_mode == "source_grouped" else "clip",
        group_map=group_map,
        seed=seed,
        include_gym_train=include_gym_train,
    )

    X_te, y_te, _, te_vid_names, te_vid_info = build_window_tensors(test_items, window_size=60, win_stride=6, target_fps=20.0)
    ens_test_probs = np.zeros((len(X_te), len(EXERCISE_CLASSES)), dtype=np.float64)

    oof_vid_infos: List[Dict[str, Any]] = []
    oof_vid_names_l: List[np.ndarray] = []
    oof_probs_l: List[np.ndarray] = []
    fold_states, fold_means, fold_stds, fold_epochs = [], [], [], []

    for f_idx, (tr_items_f, va_items_f) in enumerate(folds_data):
        X_tr, y_tr, w_tr_dom, _, _ = build_window_tensors(tr_items_f, window_size=60, win_stride=10, target_fps=20.0)
        X_va, y_va, _, va_vid_names, va_vid_info = build_window_tensors(va_items_f, window_size=60, win_stride=10, target_fps=20.0)

        ex_mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        ex_std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-5).astype(np.float32)
        X_tr_n = (X_tr - ex_mean) / ex_std
        X_va_n = (X_va - ex_mean) / ex_std
        X_te_n = (X_te - ex_mean) / ex_std

        seed_f = seed + f_idx * 100
        if model_name in ("rf_win_stats", "lgbm_win_stats"):
            va_probs, te_probs, meta_f = _train_tabular_fold(model_name, X_tr_n, y_tr, X_va_n, X_te_n, seed_f)
        else:
            va_probs, te_probs, meta_f = _train_neural_fold(
                model_name, X_tr_n, y_tr, w_tr_dom, X_va_n, y_va, X_te_n,
                seed_f=seed_f, device=device, use_augmentation=use_augmentation, epochs=epochs_neural,
            )

        oof_vid_infos.extend(va_vid_info)
        oof_vid_names_l.append(va_vid_names)
        oof_probs_l.append(va_probs)
        ens_test_probs += te_probs.astype(np.float64)
        fold_epochs.append(meta_f.get("best_epoch", 0))
        if save_pt_path and "state_dict" in meta_f:
            fold_states.append(meta_f["state_dict"])
            fold_means.append(ex_mean)
            fold_stds.append(ex_std)

    ens_test_probs /= float(len(folds_data))
    oof_win_names_all = np.concatenate(oof_vid_names_l)
    oof_probs_all = np.concatenate(oof_probs_l, axis=0)

    oof_summary = summarize_video_predictions(oof_vid_infos, oof_win_names_all, oof_probs_all, overlap_set)
    test_summary = summarize_video_predictions(te_vid_info, te_vid_names, ens_test_probs, overlap_set)

    elapsed = round(time.time() - t0, 2)
    payload = {
        "run_id": run_id,
        "experiment_group": experiment_group,
        "cv_mode": cv_mode,
        "model": model_name,
        "seed": int(seed),
        "ablation_flags": {
            "quality_filter": quality_filter,
            "yolo_fusion": yolo_fusion,
            "use_augmentation": use_augmentation,
            "include_gym_train": include_gym_train,
        },
        "elapsed_sec": elapsed,
        "fold_best_epochs": fold_epochs,
        "oof": oof_summary,
        "test": test_summary,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

    if save_pt_path and fold_states:
        torch.save(
            {
                "version": "v6.3-asama2-grouped",
                "run_id": run_id,
                "seed": seed,
                "cv_mode": cv_mode,
                "class_names": EXERCISE_CLASSES,
                "class_short_names": EXERCISE_SHORT_NAMES,
                "window_size": 60,
                "stride": 6,
                "target_fps": 20.0,
                "exercise_model_config": {
                    "arch": "v6_tcn_gru_attn",
                    "input_dim": len(BIOMECH_FEATURE_NAMES),
                    "num_classes": len(EXERCISE_CLASSES),
                    "view_inv_indices": list(VIEW_INVARIANT_INDICES),
                    "dropout_p": 0.42,
                },
                "exercise_model_state_dict": fold_states[0],
                "ex_norm_mean": fold_means[0],
                "ex_norm_std": fold_stds[0],
                "exercise_ensemble_state_dicts": fold_states,
                "ex_norm_means": fold_means,
                "ex_norm_stds": fold_stds,
            },
            save_pt_path,
        )

    print(
        f"[DONE] {run_id:<42} | {elapsed:6.1f}s | OOF Vid={oof_summary['video_acc']*100:5.1f}% "
        f"(MF1={oof_summary['video_macro_f1']*100:5.1f}%) | "
        f"Test69={test_summary['video_acc']*100:5.1f}% | Clean61={test_summary['clean_subset']['acc']*100:5.1f}%",
        flush=True,
    )
    return payload


# ============================================================================
# Tüm JSON Koşularından Tekrarlanabilir CSV Çıktıları Üretme
# ============================================================================

def _flatten_run_row(r: Dict[str, Any]) -> Dict[str, Any]:
    oof = r["oof"]
    te = r["test"]
    cln = te["clean_subset"]
    kag = te["kaggle_subset"]
    kcl = te["kaggle_clean_subset"]
    gym = te["gym_subset"]
    fl = r["ablation_flags"]
    return {
        "run_id": r["run_id"],
        "experiment_group": r["experiment_group"],
        "cv_mode": r["cv_mode"],
        "model": r["model"],
        "seed": r["seed"],
        "quality_filter": fl["quality_filter"],
        "yolo_fusion": fl["yolo_fusion"],
        "use_augmentation": fl["use_augmentation"],
        "include_gym_train": fl["include_gym_train"],
        "oof_n_videos": oof["n_videos"],
        "oof_vid_acc": oof["video_acc"],
        "oof_vid_ci95_low": oof["video_ci95_low"],
        "oof_vid_ci95_high": oof["video_ci95_high"],
        "oof_vid_macro_f1": oof["video_macro_f1"],
        "oof_vid_top2_acc": oof["video_top2_acc"],
        "oof_win_acc_secondary": oof["window_acc"],
        "test_all69_n": te["n_videos"],
        "test_all69_vid_acc": te["video_acc"],
        "test_all69_ci95_low": te["video_ci95_low"],
        "test_all69_ci95_high": te["video_ci95_high"],
        "test_all69_vid_macro_f1": te["video_macro_f1"],
        "test_all69_top2_acc": te["video_top2_acc"],
        "test_all69_top3_acc": te["video_top3_acc"],
        "test_all69_win_acc_secondary": te["window_acc"],
        "test_clean61_n": cln["n"],
        "test_clean61_vid_acc": cln["acc"],
        "test_clean61_ci95_low": cln["ci_low"],
        "test_clean61_ci95_high": cln["ci_high"],
        "test_clean61_vid_macro_f1": cln["macro_f1"],
        "test_kaggle61_vid_acc": kag["acc"],
        "test_kaggle_clean53_vid_acc": kcl["acc"],
        "test_gym8_vid_acc": gym["acc"],
        "elapsed_sec": r["elapsed_sec"],
    }


def _aggregate_summary(rows: List[Dict[str, Any]], group_cols: List[str]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        k = tuple(r[c] for c in group_cols)
        groups.setdefault(k, []).append(r)

    metrics = [
        "oof_vid_acc", "oof_vid_macro_f1", "oof_win_acc_secondary",
        "test_all69_vid_acc", "test_all69_vid_macro_f1", "test_all69_top2_acc", "test_all69_top3_acc",
        "test_all69_win_acc_secondary",
        "test_clean61_vid_acc", "test_clean61_vid_macro_f1",
        "test_kaggle61_vid_acc", "test_kaggle_clean53_vid_acc", "test_gym8_vid_acc",
    ]
    out = []
    for k, items in groups.items():
        row = {c: v for c, v in zip(group_cols, k)}
        row["n_seeds"] = len(items)
        for m in metrics:
            vals = np.array([float(x[m]) for x in items], dtype=np.float64)
            row[f"{m}_mean"] = round(float(vals.mean()), 4)
            row[f"{m}_std"] = round(float(vals.std(ddof=0)), 4)
        # Seed=42 Wilson 95% CI referansı da ekle
        s42 = [x for x in items if int(x["seed"]) == 42]
        ref = s42[0] if s42 else items[0]
        row["seed42_oof_ci95"] = f"[{ref['oof_vid_ci95_low']*100:.1f}, {ref['oof_vid_ci95_high']*100:.1f}]"
        row["seed42_clean61_ci95"] = f"[{ref['test_clean61_ci95_low']*100:.1f}, {ref['test_clean61_ci95_high']*100:.1f}]"
        out.append(row)
    return out


def export_all_csvs(out_dir: str, runs_dir: str, cached_filtered: List[Dict[str, Any]], group_map: Dict[str, str], overlap_set: set) -> None:
    json_files = sorted(f for f in os.listdir(runs_dir) if f.endswith(".json"))
    all_runs = []
    for jf in json_files:
        with open(os.path.join(runs_dir, jf), "r", encoding="utf-8") as f:
            all_runs.append(json.load(f))

    cv_runs = [r for r in all_runs if r["experiment_group"] == "cv_comparison"]
    # full_baseline ablasyon karşılaştırmasında da referans olarak yer alsın
    abl_runs = [
        r for r in all_runs
        if r["experiment_group"] == "ablation"
        or (r["experiment_group"] == "cv_comparison" and r["cv_mode"] == "source_grouped" and r["model"] == "tcn_bigru_attn" and int(r["seed"]) in SEEDS_ABL)
    ]

    if cv_runs:
        cv_flat = [_flatten_run_row(r) for r in cv_runs]
        with open(os.path.join(out_dir, "cv_comparison.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cv_flat[0].keys()))
            w.writeheader()
            w.writerows(cv_flat)
        cv_sum = _aggregate_summary(cv_flat, ["cv_mode", "model"])
        with open(os.path.join(out_dir, "cv_comparison_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cv_sum[0].keys()))
            w.writeheader()
            w.writerows(cv_sum)

    if abl_runs:
        abl_flat = []
        for r in abl_runs:
            row = _flatten_run_row(r)
            if r["experiment_group"] == "cv_comparison":
                row["ablation_name"] = "full_baseline"
            else:
                row["ablation_name"] = r["run_id"].rsplit("_s", 1)[0]
            abl_flat.append(row)
        with open(os.path.join(out_dir, "ablation_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(abl_flat[0].keys()))
            w.writeheader()
            w.writerows(abl_flat)
        abl_sum = _aggregate_summary(abl_flat, ["ablation_name", "quality_filter", "yolo_fusion", "use_augmentation", "include_gym_train"])
        with open(os.path.join(out_dir, "ablation_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(abl_sum[0].keys()))
            w.writeheader()
            w.writerows(abl_sum)

    # per_video_predictions.csv (tüm koşulardaki OOF + Test video tahminleri)
    pv_rows = []
    for r in all_runs:
        for split_tag in ("oof", "test"):
            for rec in r[split_tag]["records"]:
                pv_rows.append({
                    "run_id": r["run_id"],
                    "experiment_group": r["experiment_group"],
                    "cv_mode": r["cv_mode"],
                    "model": r["model"],
                    "seed": r["seed"],
                    "eval_split": split_tag,
                    **rec,
                })
    if pv_rows:
        with open(os.path.join(out_dir, "per_video_predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pv_rows[0].keys()))
            w.writeheader()
            w.writerows(pv_rows)

    # test_class_counts.csv (Madde 8: sınıf başına test video sayısı tabloda görünsün)
    gym_ds = load_gym_raw_cache(DEFAULT_GYM_RAW_CACHE_DIR, DEFAULT_DB_PATH)
    _, te_items, _ = build_cv_folds(cached_filtered, gym_ds, n_folds=5, split_mode="grouped", group_map=group_map, seed=42)
    cls_rows = []
    for cid, sname in enumerate(EXERCISE_SHORT_NAMES):
        tr_c = [it for it in cached_filtered if it["split"] != "official_test" and int(it["label_id"]) == cid]
        tr_g = {group_map.get(it["cache_key"], it["cache_key"]) for it in tr_c}
        te_kag = [it for it in te_items if it["domain"] == "kaggle_test" and int(it["label_id"]) == cid]
        te_kag_clean = [
            it for it in te_kag
            if it.get("short_filename", "") not in overlap_set
            and f"{it.get('folder', '')}/{it.get('short_filename', '')}" not in overlap_set
        ]
        te_gym = [it for it in te_items if it["domain"] == "user_gym_test" and int(it["label_id"]) == cid]
        cls_rows.append({
            "class_id": cid,
            "class_short_name": sname,
            "train_kaggle_clips": len(tr_c),
            "train_kaggle_unique_sources": len(tr_g),
            "test_kaggle_all": len(te_kag),
            "test_kaggle_clean": len(te_kag_clean),
            "test_gym": len(te_gym),
            "test_total_all69": len(te_kag) + len(te_gym),
            "test_total_clean61": len(te_kag_clean) + len(te_gym),
        })
    with open(os.path.join(out_dir, "test_class_counts.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cls_rows[0].keys()))
        w.writeheader()
        w.writerows(cls_rows)
    print(f"[OK] Tum Aşama 2 CSV ciktilari yazildi -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama 2 Model A Benchmark ve Ablasyon Çalıştırıcısı")
    parser.add_argument("--phase", choices=["all", "cv", "ablation", "export"], default="all")
    parser.add_argument("--models", default=",".join(ALL_MODELS), help="Çalıştırılacak model listesi (virgülle)")
    parser.add_argument("--cv-modes", default="clip_stratified,source_grouped")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS_5)))
    parser.add_argument("--epochs-neural", type=int, default=75)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runs_dir = os.path.join(args.out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    group_map = load_clip_group_map(DEFAULT_CLIP_SOURCE_CSV)
    overlap_set = _load_overlap_set(DEFAULT_OVERLAP_CSV)
    cached_filtered = load_cached_v6_dataset(DEFAULT_CACHE_DIR, use_quality_manifest=True)
    gym_raw = load_gym_raw_cache(DEFAULT_GYM_RAW_CACHE_DIR, DEFAULT_DB_PATH)

    completed_ok = False
    _set_windows_keep_awake(True)
    try:
        if args.phase in ("all", "cv"):
            sel_models = [m.strip() for m in args.models.split(",") if m.strip()]
            sel_cvs = [c.strip() for c in args.cv_modes.split(",") if c.strip()]
            sel_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
            for cv_mode in sel_cvs:
                for model_name in sel_models:
                    for sd in sel_seeds:
                        rid = f"cv_{cv_mode}__{model_name}__s{sd}"
                        save_pt = (
                            os.path.join(args.out_dir, "model_a_grouped_seed42.pt")
                            if (cv_mode == "source_grouped" and model_name == "tcn_bigru_attn" and sd == 42)
                            else None
                        )
                        run_single_experiment(
                            run_id=rid,
                            experiment_group="cv_comparison",
                            cv_mode=cv_mode,
                            model_name=model_name,
                            seed=sd,
                            cached_dataset=cached_filtered,
                            db_dataset=gym_raw,
                            group_map=group_map,
                            overlap_set=overlap_set,
                            runs_dir=runs_dir,
                            quality_filter=True,
                            yolo_fusion=True,
                            use_augmentation=True,
                            include_gym_train=True,
                            epochs_neural=args.epochs_neural,
                            save_pt_path=save_pt,
                            force=args.force,
                        )

        if args.phase in ("all", "ablation"):
            cached_unfiltered = load_cached_v6_dataset(DEFAULT_CACHE_DIR, use_quality_manifest=False)
            cached_mp = load_cached_v6_dataset(DEFAULT_MP_CACHE_DIR, use_quality_manifest=True) if os.path.isdir(DEFAULT_MP_CACHE_DIR) else []
            gym_mp = load_gym_raw_cache(DEFAULT_MP_GYM_DIR, DEFAULT_DB_PATH) if os.path.isdir(DEFAULT_MP_GYM_DIR) else []

            abl_configs = [
                ("abl_no_quality_filter", cached_unfiltered, gym_raw, False, True, True, True),
                ("abl_no_yolo_fusion", cached_mp, gym_mp, True, False, True, True),
                ("abl_no_augmentation", cached_filtered, gym_raw, True, True, False, True),
                ("abl_no_gym_train", cached_filtered, gym_raw, True, True, True, False),
            ]
            for abl_name, c_ds, g_ds, qf, yf, aug, gtr in abl_configs:
                if not c_ds:
                    print(f"[WARN] {abl_name} için veri bulunamadı, atlanıyor.", flush=True)
                    continue
                for sd in SEEDS_ABL:
                    rid = f"{abl_name}_s{sd}"
                    run_single_experiment(
                        run_id=rid,
                        experiment_group="ablation",
                        cv_mode="source_grouped",
                        model_name="tcn_bigru_attn",
                        seed=sd,
                        cached_dataset=c_ds,
                        db_dataset=g_ds,
                        group_map=group_map,
                        overlap_set=overlap_set,
                        runs_dir=runs_dir,
                        quality_filter=qf,
                        yolo_fusion=yf,
                        use_augmentation=aug,
                        include_gym_train=gtr,
                        epochs_neural=args.epochs_neural,
                        force=args.force,
                    )

        export_all_csvs(args.out_dir, runs_dir, cached_filtered, group_map, overlap_set)
        completed_ok = True
    finally:
        _set_windows_keep_awake(False)
        sys.stdout.flush()
        sys.stderr.flush()
        if completed_ok and os.name == "nt":
            os._exit(0)


if __name__ == "__main__":
    main()
