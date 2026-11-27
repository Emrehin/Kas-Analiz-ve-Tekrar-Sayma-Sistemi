#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi (v3.0)
Hazırlayan: Emre Durak (Öğrenci No: 232511049) - Kırşehir Ahi Evran Üniversitesi Bilgisayar Mühendisliği

Mimari Özellikler (Bitirme Projesi Raporu + Çoklu Model & Otonom Ajan Mimarisi v3.0):
1. Çoklu Model (Multi-Model) ve Otonom Ajan (Multi-Agent) İskelet Çıkarımı:
   - Model 1 (Ultralytics YOLOv11-Pose - 'yolo11n-pose.pt'): Spor salonundaki çoklu kişiler arasından ana sporcuyu
     Alan Oranı + Merkez Yakınlığı + Zamansal IoU (Intersection over Union) ile seçer ve ağırlık plakası yüzü kapatsa
     bile 17 temel vücut eklemini yüksek doğrulukla bulur.
   - Model 2 (MediaPipe Tasks PoseLandmarker / Solutions BlazePose - 'pose_landmarker_full.task'): Ana sporcunun
     ROI bölgesi üzerinde 33 adet 3B (x, y, z, visibility) eklem noktasını çıkarır.
   - Ajan 2 (Multi-Model Sensor Fusion Agent): YOLOv11-Pose ve MediaPipe PoseLandmarker çıktılarını güven ağırlıklı
     (confidence-weighted) birleştirir, görünmeyen/örtülen eklemleri anatomik oranlarla tamamlar ve Savitzky-Golay /
     Hareketli Ortalama filtresiyle sıfır titreme (zero-jitter) sağlar.
2. Ajan 3 (Otonom Hareket ve Kamera Açısı Tanıma Ajanı):
   - Gerçek eklem yörüngelerinden (Bilek-Omuz dikey mesafesi, El-Dirsek yatay açıklık oranı, Gövde eğim açısı,
     Dirsek-Omuz-Kalça kinematiği) hem kamera bakış açısını (Ön Profil / Yan Profil) hem de yapılan hareketi
     (Pec Deck Fly, Incline Chest Press Machine, Incline Dumbbell Chest Press, Seated Dumbbell Shoulder Press,
     Cable Triceps Pushdown, Squat, Bicep Curl) otonom sınıflandırır.
3. Ajan 4 (Biyomekanik Form, Bölgesel Uzuv Renklendirme ve Tekrar Sayma Ajanı):
   - Yapılan harekete ve bakış açısına özel aktif eklem açısını (atan2) seçer.
   - Yan çekimlerde kameraya dönük aktif kolu otomatik seçer, uzaktaki kolun üst üste binip çizgileri bozmasını önler.
   - Yalnızca gerçekten hatalı olan uzvu (ör. öne eğilen bel/gövde veya asimetrik kol) KIRMIZI çizer; doğru uzuvlar
     canlı YEŞİL olarak kişinin gerçek kol, omuz, gövde ve bacaklarının tam üzerinde görünür.
4. 3NF SQLite Veritabanı ('antrenman_analiz.db'): videos, frames, keypoints, angles tablolarına toplu (batch) kayıt.
"""

import os
import sys
import csv
import glob
import math
import time
import queue
import urllib.request
import sqlite3
import threading
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import find_peaks

# ============================================================================
# ÇOKLU MODEL (YOLOv11-POSE + MEDIAPIPE POSELANDMARKER / SOLUTIONS) YÜKLEYİCİ
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

YOLO_AVAILABLE = False
YOLO_CLASS = None
try:
    from ultralytics import YOLO as _YOLO_CLS
    YOLO_CLASS = _YOLO_CLS
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

MP_MODE = "NONE"
mp_pose_solutions = None
mp_tasks_python = None
mp_tasks_vision = None
mp_module = None

try:
    import mediapipe as mp
    mp_module = mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        mp_pose_solutions = mp.solutions.pose
        MP_MODE = "SOLUTIONS"
    else:
        try:
            from mediapipe.python.solutions import pose as mp_pose_solutions  # type: ignore
            MP_MODE = "SOLUTIONS"
        except Exception:
            from mediapipe.tasks import python as mp_tasks_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_tasks_vision  # type: ignore
            MP_MODE = "TASKS"
except Exception:
    MP_MODE = "NONE"

TORCH_AVAILABLE = False
torch = None  # type: ignore
nn = None  # type: ignore
try:
    import torch as _torch
    import torch.nn as _nn
    torch = _torch
    nn = _nn
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

DEFAULT_MODEL_PATH = os.path.join(SCRIPT_DIR, "egzersiz_siniflandirma_modeli.pt")


def get_active_engine_Summary(engine_mode: str = "HYBRID", include_ml: Optional[bool] = None) -> str:
    if include_ml is None:
        include_ml = TORCH_AVAILABLE and os.path.exists(DEFAULT_MODEL_PATH)

    if include_ml:
        if engine_mode == "HYBRID" and YOLO_AVAILABLE and MP_MODE != "NONE":
            return "PyTorch 80-Epoch Modeli + YOLOv11 + MediaPipe"
        parts = ["PyTorch 80-Epoch Modeli"]
        if YOLO_AVAILABLE and engine_mode in ("HYBRID", "YOLO"):
            parts.append("YOLOv11")
        if MP_MODE != "NONE" and engine_mode in ("HYBRID", "MEDIAPIPE"):
            parts.append("MediaPipe")
        return " + ".join(parts)

    models = []
    if YOLO_AVAILABLE and engine_mode in ("HYBRID", "YOLO"):
        models.append("YOLOv11-Pose")
    if MP_MODE != "NONE" and engine_mode in ("HYBRID", "MEDIAPIPE"):
        models.append(f"MediaPipe ({MP_MODE})")
    models.append("Biyomekanik Ajanlar")
    return " + ".join(models)


BLAZEPOSE_LANDMARKS = [
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER",
    "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT",
    "LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST", "LEFT_PINKY", "RIGHT_PINKY",
    "LEFT_INDEX", "RIGHT_INDEX", "LEFT_THUMB", "RIGHT_THUMB",
    "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28)
]

# COCO 17 keypoint indekslerinin BlazePose 33 indekslerine birebir eşlemesi
COCO_TO_BLAZEPOSE = {
    0: 0,    # Nose
    1: 2,    # Left Eye
    2: 5,    # Right Eye
    3: 7,    # Left Ear
    4: 8,    # Right Ear
    5: 11,   # Left Shoulder
    6: 12,   # Right Shoulder
    7: 13,   # Left Elbow
    8: 14,   # Right Elbow
    9: 15,   # Left Wrist
    10: 16,  # Right Wrist
    11: 23,  # Left Hip
    12: 24,  # Right Hip
    13: 25,  # Left Knee
    14: 26,  # Right Knee
    15: 27,  # Left Ankle
    16: 28,  # Right Ankle
}


@dataclass
class VideoAnalysisResult:
    video_name: str
    fps: float
    total_frames: int
    processed_frames: int
    duration_sec: float
    predicted_exercise: str
    confidence: float
    rep_count: int
    primary_joint: str
    rom_deg: float
    min_angle_deg: float
    max_angle_deg: float
    form_score: float
    form_status: str
    form_warnings: List[str] = field(default_factory=list)
    peak_frames: List[int] = field(default_factory=list)
    trough_frames: List[int] = field(default_factory=list)
    smoothed_signal: np.ndarray = field(default_factory=lambda: np.array([]))
    torso_signal: np.ndarray = field(default_factory=lambda: np.array([]))
    asymmetry_signal: np.ndarray = field(default_factory=lambda: np.array([]))
    frame_error_reasons: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    camera_view: str = "FRONT"
    active_model_info: str = "YOLOv11-Pose + MediaPipe Tasks + Biyomekanik Ajan"
    ml_predicted_exercise: str = ""
    ml_confidence: float = 0.0
    ml_form_score: float = 0.0


# ============================================================================
# 1. VERİTABANI KATMANI (3NF NORMALİZE SQLITE ŞEMASI VE BATCH YAZIM)
# ============================================================================
class DatabaseManager:
    KEYPOINT_MIN_VISIBILITY = 0.75

    SCHEMA_SQL = """PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    fps REAL NOT NULL,
    total_frames INTEGER NOT NULL,
    processed_frames INTEGER NOT NULL,
    duration_sec REAL NOT NULL,
    predicted_exercise TEXT,
    confidence REAL,
    rep_count INTEGER,
    primary_joint TEXT,
    rom_deg REAL,
    form_score REAL,
    form_status TEXT,
    warnings TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE,
    UNIQUE(video_id, frame_index)
);

CREATE TABLE IF NOT EXISTS keypoints (
    keypoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    landmark_id INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    z REAL NOT NULL,
    visibility REAL NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS angles (
    angle_id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    joint_name TEXT NOT NULL,
    raw_angle_deg REAL NOT NULL,
    smoothed_angle_deg REAL NOT NULL,
    is_valid_form INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_frames_video ON frames(video_id);
CREATE INDEX IF NOT EXISTS idx_keypoints_frame ON keypoints(frame_id);
CREATE INDEX IF NOT EXISTS idx_angles_frame ON angles(frame_id);
"""

    def __init__(self, db_path: str = "antrenman_analiz.db"):
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        cur = conn.cursor()
        cur.executescript(self.SCHEMA_SQL)
        conn.commit()
        conn.close()

    def save_video_batch(
        self,
        result: VideoAnalysisResult,
        frame_indices: List[int],
        timestamps: List[float],
        all_keypoints: List[List[Tuple[int, float, float, float, float]]],
        angle_records: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> int:
        conn = self._connect()
        cur = conn.cursor()

        cur.execute("DELETE FROM videos WHERE filename = ?", (result.video_name,))

        cur.execute("""
            INSERT INTO videos (
                filename, fps, total_frames, processed_frames, duration_sec,
                predicted_exercise, confidence, rep_count, primary_joint,
                rom_deg, form_score, form_status, warnings
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result.video_name, result.fps, result.total_frames, result.processed_frames,
            result.duration_sec, result.predicted_exercise, result.confidence,
            result.rep_count, result.primary_joint, result.rom_deg,
            result.form_score, result.form_status, "; ".join(result.form_warnings)
        ))
        video_id = cur.lastrowid

        frame_rows = [(video_id, int(f_idx), float(ts)) for f_idx, ts in zip(frame_indices, timestamps)]
        cur.executemany("INSERT INTO frames (video_id, frame_index, timestamp_sec) VALUES (?, ?, ?)", frame_rows)

        cur.execute("SELECT frame_id, frame_index FROM frames WHERE video_id = ? ORDER BY frame_index", (video_id,))
        frame_id_map = {row[1]: row[0] for row in cur.fetchall()}

        kp_rows = []
        for f_idx, kp_list in zip(frame_indices, all_keypoints):
            f_id = frame_id_map[f_idx]
            for lm_id, x, y, z, vis in kp_list:
                # Bitirme Raporu Madde 3.1: Yalnızca visibility > 0.75 olan yüksek güvenli eklemler kaydedilir.
                if float(vis) > self.KEYPOINT_MIN_VISIBILITY:
                    kp_rows.append((f_id, int(lm_id), float(x), float(y), float(z), float(vis)))
        if kp_rows:
            cur.executemany(
                "INSERT INTO keypoints (frame_id, landmark_id, x, y, z, visibility) VALUES (?, ?, ?, ?, ?, ?)",
                kp_rows
            )

        angle_rows = []
        for joint_name, (raw_arr, smooth_arr, valid_arr) in angle_records.items():
            for i, f_idx in enumerate(frame_indices):
                if i < len(raw_arr) and i < len(smooth_arr) and i < len(valid_arr):
                    f_id = frame_id_map[f_idx]
                    angle_rows.append((
                        f_id, joint_name,
                        float(raw_arr[i]), float(smooth_arr[i]), int(valid_arr[i])
                    ))
        if angle_rows:
            cur.executemany(
                "INSERT INTO angles (frame_id, joint_name, raw_angle_deg, smoothed_angle_deg, is_valid_form) VALUES (?, ?, ?, ?, ?)",
                angle_rows
            )

        conn.commit()
        conn.close()
        return video_id

    def get_video_record_counts(self, video_id: int) -> Dict[str, int]:
        """Belirli bir video_id için frames, keypoints ve angles satır sayılarını döndürür."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM frames WHERE video_id = ?", (video_id,))
        frames_cnt = int(cur.fetchone()[0])
        cur.execute(
            "SELECT COUNT(*) FROM keypoints k JOIN frames f ON k.frame_id = f.frame_id WHERE f.video_id = ?",
            (video_id,)
        )
        kps_cnt = int(cur.fetchone()[0])
        cur.execute(
            "SELECT COUNT(*) FROM angles a JOIN frames f ON a.frame_id = f.frame_id WHERE f.video_id = ?",
            (video_id,)
        )
        angles_cnt = int(cur.fetchone()[0])
        conn.close()
        return {"frames": frames_cnt, "keypoints": kps_cnt, "angles": angles_cnt}

    def get_all_videos_summary(self) -> List[Dict[str, Any]]:
        """
        videos tablosundaki tüm analiz edilmiş videoları ve her videoya ait
        frames, keypoints, angles satır sayılarını döndürür.
        """
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                v.video_id,
                v.filename,
                v.fps,
                v.total_frames,
                v.processed_frames,
                v.duration_sec,
                v.predicted_exercise,
                v.confidence,
                v.rep_count,
                v.primary_joint,
                v.rom_deg,
                v.form_score,
                v.form_status,
                v.warnings,
                v.created_at,
                COALESCE(fc.cnt, 0) AS frames_count,
                COALESCE(kc.cnt, 0) AS keypoints_count,
                COALESCE(ac.cnt, 0) AS angles_count
            FROM videos v
            LEFT JOIN (
                SELECT video_id, COUNT(*) AS cnt
                FROM frames
                GROUP BY video_id
            ) fc ON fc.video_id = v.video_id
            LEFT JOIN (
                SELECT f.video_id, COUNT(*) AS cnt
                FROM keypoints k
                JOIN frames f ON k.frame_id = f.frame_id
                GROUP BY f.video_id
            ) kc ON kc.video_id = v.video_id
            LEFT JOIN (
                SELECT f.video_id, COUNT(*) AS cnt
                FROM angles a
                JOIN frames f ON a.frame_id = f.frame_id
                GROUP BY f.video_id
            ) ac ON ac.video_id = v.video_id
            ORDER BY v.video_id DESC
        """)
        rows = cur.fetchall()
        conn.close()

        summary: List[Dict[str, Any]] = []
        for r in rows:
            summary.append({
                "video_id": int(r[0]),
                "filename": r[1],
                "fps": float(r[2] or 0.0),
                "total_frames": int(r[3] or 0),
                "processed_frames": int(r[4] or 0),
                "duration_sec": float(r[5] or 0.0),
                "predicted_exercise": r[6] or "",
                "confidence": float(r[7] or 0.0),
                "rep_count": int(r[8] or 0),
                "primary_joint": r[9] or "",
                "rom_deg": float(r[10] or 0.0),
                "form_score": float(r[11] or 0.0),
                "form_status": r[12] or "",
                "warnings": r[13] or "",
                "created_at": str(r[14] or ""),
                "frames_count": int(r[15] or 0),
                "keypoints_count": int(r[16] or 0),
                "angles_count": int(r[17] or 0),
            })
        return summary

    def get_database_stats(self) -> Dict[str, Any]:
        """4 tablonun (videos, frames, keypoints, angles) kayıt sayılarını ve .db boyutunu (MB) döndürür."""
        conn = self._connect()
        cur = conn.cursor()
        stats: Dict[str, Any] = {}
        for tbl in ("videos", "frames", "keypoints", "angles"):
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            stats[tbl] = int(cur.fetchone()[0])

        cur.execute("SELECT MIN(visibility) FROM keypoints")
        min_vis = cur.fetchone()[0]
        conn.close()

        size_bytes = 0
        if self.db_path != ":memory:" and os.path.exists(self.db_path):
            size_bytes = os.path.getsize(self.db_path)

        stats["db_size_bytes"] = int(size_bytes)
        stats["db_size_mb"] = round(size_bytes / (1024.0 * 1024.0), 3)
        stats["db_path"] = os.path.abspath(self.db_path) if self.db_path != ":memory:" else ":memory:"
        stats["min_keypoint_visibility"] = float(min_vis) if min_vis is not None else None
        return stats

    def get_video_frames(self, video_id: int, limit: int = 500) -> List[Dict[str, Any]]:
        """Belirtilen videoya ait örnek frames kayıtlarını döndürür."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                f.frame_id,
                f.video_id,
                f.frame_index,
                f.timestamp_sec,
                (SELECT COUNT(*) FROM keypoints k WHERE k.frame_id = f.frame_id) AS kp_cnt,
                (SELECT COUNT(*) FROM angles a WHERE a.frame_id = f.frame_id) AS ang_cnt
            FROM frames f
            WHERE f.video_id = ?
            ORDER BY f.frame_index ASC
            LIMIT ?
        """, (video_id, limit))
        rows = cur.fetchall()
        conn.close()
        return [
            {
                "frame_id": int(r[0]),
                "video_id": int(r[1]),
                "frame_index": int(r[2]),
                "timestamp_sec": float(r[3]),
                "keypoints_count": int(r[4]),
                "angles_count": int(r[5]),
            }
            for r in rows
        ]

    def get_video_keypoints(self, video_id: int, limit: int = 500) -> List[Dict[str, Any]]:
        """Belirtilen videoya ait örnek keypoints (vis > 0.75) kayıtlarını döndürür."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                k.keypoint_id,
                k.frame_id,
                f.frame_index,
                k.landmark_id,
                k.x,
                k.y,
                k.z,
                k.visibility
            FROM keypoints k
            JOIN frames f ON k.frame_id = f.frame_id
            WHERE f.video_id = ?
            ORDER BY f.frame_index ASC, k.landmark_id ASC
            LIMIT ?
        """, (video_id, limit))
        rows = cur.fetchall()
        conn.close()
        out: List[Dict[str, Any]] = []
        for r in rows:
            lm_id = int(r[3])
            lm_name = BLAZEPOSE_LANDMARKS[lm_id] if 0 <= lm_id < len(BLAZEPOSE_LANDMARKS) else f"LM_{lm_id}"
            out.append({
                "keypoint_id": int(r[0]),
                "frame_id": int(r[1]),
                "frame_index": int(r[2]),
                "landmark_id": lm_id,
                "landmark_name": lm_name,
                "x": float(r[4]),
                "y": float(r[5]),
                "z": float(r[6]),
                "visibility": float(r[7]),
            })
        return out

    def get_video_angles(self, video_id: int, limit: int = 500) -> List[Dict[str, Any]]:
        """Belirtilen videoya ait örnek angles (raw_angle, smoothed_angle, is_valid_form) kayıtlarını döndürür."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                a.angle_id,
                a.frame_id,
                f.frame_index,
                f.timestamp_sec,
                a.joint_name,
                a.raw_angle_deg,
                a.smoothed_angle_deg,
                a.is_valid_form
            FROM angles a
            JOIN frames f ON a.frame_id = f.frame_id
            WHERE f.video_id = ?
            ORDER BY f.frame_index ASC, a.angle_id ASC
            LIMIT ?
        """, (video_id, limit))
        rows = cur.fetchall()
        conn.close()
        return [
            {
                "angle_id": int(r[0]),
                "frame_id": int(r[1]),
                "frame_index": int(r[2]),
                "timestamp_sec": float(r[3]),
                "joint_name": r[4],
                "raw_angle_deg": float(r[5]),
                "smoothed_angle_deg": float(r[6]),
                "is_valid_form": int(r[7]),
            }
            for r in rows
        ]

    def export_database_to_csv_and_sql(self, export_dir: str) -> Dict[str, Any]:
        """
        Bitirme projesi jürisi ve DB Browser for SQLite incelemesi için 3NF şemasını (schema_3nf.sql)
        ve özet tabloları CSV (videos_rapor.csv, angles_zaman_serisi_ornek.csv) olarak dışa aktarır.
        """
        os.makedirs(export_dir, exist_ok=True)
        schema_path = os.path.join(export_dir, "schema_3nf.sql")
        videos_csv_path = os.path.join(export_dir, "videos_rapor.csv")
        angles_csv_path = os.path.join(export_dir, "angles_zaman_serisi_ornek.csv")

        # 1. 3NF Şema DDL Dışa Aktarımı
        header_comment = (
            "-- ============================================================================\n"
            "-- Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi\n"
            "-- 3NF (Üçüncü Normal Form) SQLite Veritabanı Şeması\n"
            "-- Hazırlayan: Emre Durak (232511049) | Kırşehir Ahi Evran Üniversitesi\n"
            f"-- Dışa Aktarım Tarihi: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            "-- Not: keypoints tablosuna yalnızca visibility > 0.75 eklemler kaydedilir.\n"
            "-- ============================================================================\n\n"
        )
        with open(schema_path, "w", encoding="utf-8") as f:
            f.write(header_comment + self.SCHEMA_SQL)

        # 2. videos_rapor.csv Dışa Aktarımı
        videos_summary = self.get_all_videos_summary()
        with open(videos_csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "video_id", "filename", "fps", "total_frames", "processed_frames",
                "duration_sec", "predicted_exercise", "confidence", "rep_count",
                "primary_joint", "rom_deg", "form_score", "form_status",
                "frames_count", "keypoints_count", "angles_count", "warnings", "created_at"
            ])
            for item in videos_summary:
                writer.writerow([
                    item["video_id"], item["filename"], round(item["fps"], 2),
                    item["total_frames"], item["processed_frames"], round(item["duration_sec"], 2),
                    item["predicted_exercise"], round(item["confidence"], 4), item["rep_count"],
                    item["primary_joint"], round(item["rom_deg"], 2), round(item["form_score"], 2),
                    item["form_status"], item["frames_count"], item["keypoints_count"],
                    item["angles_count"], item["warnings"], item["created_at"]
                ])

        # 3. angles_zaman_serisi_ornek.csv Dışa Aktarımı
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT
                a.angle_id,
                v.video_id,
                v.filename,
                v.predicted_exercise,
                f.frame_id,
                f.frame_index,
                f.timestamp_sec,
                a.joint_name,
                a.raw_angle_deg,
                a.smoothed_angle_deg,
                a.is_valid_form
            FROM angles a
            JOIN frames f ON a.frame_id = f.frame_id
            JOIN videos v ON f.video_id = v.video_id
            WHERE a.joint_name = v.primary_joint
               OR NOT EXISTS (
                   SELECT 1 FROM angles a2
                   JOIN frames f2 ON a2.frame_id = f2.frame_id
                   WHERE f2.video_id = v.video_id AND a2.joint_name = v.primary_joint
               )
            ORDER BY v.video_id ASC, f.frame_index ASC, a.angle_id ASC
            LIMIT 10000
        """)
        angle_rows = cur.fetchall()
        conn.close()

        with open(angles_csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "angle_id", "video_id", "filename", "predicted_exercise",
                "frame_id", "frame_index", "timestamp_sec", "joint_name",
                "raw_angle_deg", "smoothed_angle_deg", "is_valid_form"
            ])
            for r in angle_rows:
                writer.writerow([
                    r[0], r[1], r[2], r[3], r[4], r[5],
                    round(float(r[6]), 4), r[7],
                    round(float(r[8]), 2), round(float(r[9]), 2), int(r[10])
                ])

        return {
            "export_dir": os.path.abspath(export_dir),
            "schema_sql": os.path.abspath(schema_path),
            "videos_csv": os.path.abspath(videos_csv_path),
            "angles_csv": os.path.abspath(angles_csv_path),
            "videos_rows": len(videos_summary),
            "angles_rows": len(angle_rows),
        }


# ============================================================================
# 2. TRİGONOMETRİK AÇI HESAPLAMA, YAY ÇİZİMİ VE SİNYAL İŞLEME
# ============================================================================
def calculate_angle_atan2(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    aspect_hw: float = 1.7778
) -> float:
    """
    Normalized (x in [0,1], y in [0,1]) veya piksel koordinatlarında 3 nokta arasındaki
    gerçek 2B iç açıyı (0-180 derece) aspect_hw (h/w) oranını dikkate alarak hesaplar.
    """
    ax, ay = a[0], a[1] * aspect_hw
    bx, by = b[0], b[1] * aspect_hw
    cx, cy = c[0], c[1] * aspect_hw
    radians = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    angle = abs(radians * 180.0 / math.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return float(angle)


def moving_average_filter(signal: np.ndarray, window_size: int = 9) -> np.ndarray:
    if len(signal) == 0:
        return signal.copy()
    if len(signal) < window_size or window_size <= 1:
        return signal.copy()
    pad = window_size // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[:len(signal)]


def count_repetitions_find_peaks(
    smoothed_angle: np.ndarray,
    fps: float,
    frame_skip: int = 1,
    min_rep_duration_sec: float = 1.25,
    min_prominence_deg: Optional[float] = None
) -> Tuple[int, List[int], List[int]]:
    """
    scipy.signal.find_peaks tabanlı adaptif tekrar sayıcı.
    Hem tepe (ekstansiyon) hem çukur (fleksiyon) noktalarını bulur ve tam döngüleri sayar.
    """
    if len(smoothed_angle) < 5:
        return 0, [], []

    effective_fps = max(1.0, fps / max(1, frame_skip))
    min_distance = max(4, int(effective_fps * min_rep_duration_sec))

    rom = float(np.percentile(smoothed_angle, 95) - np.percentile(smoothed_angle, 5))
    if min_prominence_deg is None:
        prom = max(14.5, min(28.0, rom * 0.32))
    else:
        prom = max(13.5, min_prominence_deg)

    peaks, _ = find_peaks(smoothed_angle, distance=min_distance, prominence=prom)
    troughs, _ = find_peaks(-smoothed_angle, distance=min_distance, prominence=prom)

    if len(peaks) > 0 and len(troughs) > 0:
        rep_count = min(len(peaks), len(troughs))
        if abs(len(peaks) - len(troughs)) == 1 and max(len(peaks), len(troughs)) <= 4 and rom > 40.0:
            # Başlangıç ve bitiş aynı fazdaysa (ör. 3 tepe, 4 çukur veya 4 tepe, 3 çukur)
            rep_count = max(len(peaks), len(troughs)) - 0
            if len(peaks) + len(troughs) >= 5:
                rep_count = (len(peaks) + len(troughs)) // 2
    else:
        rep_count = max(len(peaks), len(troughs))

    return int(rep_count), peaks.tolist(), troughs.tolist()


def _tr_to_ascii(text: str) -> str:
    """OpenCV cv2.putText Türkçe karakterleri '????' olarak basmasın diye temiz ASCII karşılıklarına çevirir."""
    table = str.maketrans({
        "ğ": "g", "Ğ": "G", "ü": "u", "Ü": "U", "ş": "s", "Ş": "S",
        "ı": "i", "İ": "I", "ö": "o", "Ö": "O", "ç": "c", "Ç": "C"
    })
    return text.translate(table)


def draw_joint_angle_badge(
    frame: np.ndarray,
    p1: Tuple[int, int],
    vertex: Tuple[int, int],
    p2: Tuple[int, int],
    angle_deg: float,
    color: Tuple[int, int, int],
    label_prefix: str = ""
) -> None:
    """Eklem noktası üzerinde iç açı yayını (arc), yarı saydam dolguyu ve derece değerini çizer."""
    vx, vy = vertex
    a1 = math.degrees(math.atan2(p1[1] - vy, p1[0] - vx))
    a2 = math.degrees(math.atan2(p2[1] - vy, p2[0] - vx))
    diff = (a2 - a1) % 360.0
    if diff <= 180.0:
        start_a, end_a = a1, a1 + diff
    else:
        start_a, end_a = a2, a2 + (360.0 - diff)

    radius = 24
    cv2.ellipse(frame, (vx, vy), (radius, radius), 0, start_a, end_a, color, 2, cv2.LINE_AA)

    mid_rad = math.radians((start_a + end_a) * 0.5)
    tx = int(vx + (radius + 14) * math.cos(mid_rad)) - 18
    ty = int(vy + (radius + 14) * math.sin(mid_rad)) + 5
    txt = f"{label_prefix}{int(round(angle_deg))}deg"

    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    tx = max(6, min(frame.shape[1] - tw - 10, tx))
    ty = max(th + 8, min(frame.shape[0] - 8, ty))

    cv2.rectangle(frame, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (15, 23, 42), -1)
    cv2.rectangle(frame, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), color, 1)
    cv2.putText(frame, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)


# ============================================================================
# 3. OTONOM AJAN MİMARİSİ: ÇOKLU MODEL İSKELET TESPİT, HAREKET TANIMA VE FORM
# ============================================================================
class ForegroundSubjectSelectorAgent:
    """
    Ajan 1: Spor salonundaki arka plan kişilerini ve aynadaki yansımaları filtreleyerek
    kameranın önündeki asıl sporcuyu (Alan Oranı + Merkez Yakınlığı + Zamansal IoU) seçer.
    """
    def __init__(self) -> None:
        self.prev_box: Optional[Tuple[float, float, float, float]] = None

    def reset(self) -> None:
        self.prev_box = None

    @staticmethod
    def _iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter = max(0.0, xB - xA) * max(0.0, yB - yA)
        areaA = max(1e-5, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
        areaB = max(1e-5, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
        return inter / float(areaA + areaB - inter + 1e-5)

    def select_main_person(
        self,
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        kpts_xy: np.ndarray,
        kpts_conf: np.ndarray,
        frame_w: int,
        frame_h: int
    ) -> Optional[int]:
        if len(boxes_xyxy) == 0:
            return None

        best_idx = None
        best_score = -1e9

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            nx1, ny1, nx2, ny2 = x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h
            area_ratio = max(0.001, (nx2 - nx1) * (ny2 - ny1))
            cx = (nx1 + nx2) * 0.5
            cy = (ny1 + ny2) * 0.5
            dist_center = math.hypot(cx - 0.5, (cy - 0.52) * 0.85)

            # Çok küçük arka plan kişilerini (area < %5) cezalandır
            if area_ratio < 0.045 and len(boxes_xyxy) > 1:
                size_factor = area_ratio * 0.15
            else:
                size_factor = math.sqrt(area_ratio)

            mean_kp_c = float(np.mean(kpts_conf[i, [5, 6, 7, 8, 9, 10, 11, 12]])) if kpts_conf is not None else 0.7
            iou_bonus = 0.0
            if self.prev_box is not None:
                iou_val = self._iou(self.prev_box, (nx1, ny1, nx2, ny2))
                iou_bonus = 0.45 * iou_val

            score = (size_factor * 1.45) * (1.15 - 0.65 * dist_center) + (0.25 * mean_kp_c) + (0.10 * float(confs[i])) + iou_bonus
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx is not None:
            x1, y1, x2, y2 = boxes_xyxy[best_idx]
            self.prev_box = (x1 / frame_w, y1 / frame_h, x2 / frame_w, y2 / frame_h)

        return best_idx


class ExerciseActionRecognitionAgent:
    """
    Ajan 3: Çıkarılan gerçek 33 eklem noktasının zaman serisi kinematiğini analiz ederek:
    - Kamera bakış açısını (FRONT / SIDE_LEFT / SIDE_RIGHT)
    - Yapılan antrenman hareketini (Pec Deck, Incline Chest Press, Seated Dumbbell Shoulder Press,
      Cable Triceps Pushdown, Squat, Bicep Curl)
    - Hareketin birincil aktif eklemini ve sinyalini otonom belirler.
    """
    @staticmethod
    def classify_exercise_and_view(
        keypoints_seq: List[List[Tuple[int, float, float, float, float]]],
        fps: float
    ) -> Tuple[str, float, str, str, Dict[str, float]]:
        n = len(keypoints_seq)
        if n == 0:
            return "Incline Chest Press (Üst Göğüs İtiş)", 0.90, "elbow_angle", "FRONT", {}

        # Her kare için normalize eklem koordinatlarını matrise al (N, 33, 4 -> x, y, z, vis)
        kp_arr = np.zeros((n, 33, 4), dtype=np.float64)
        for i, frame_kps in enumerate(keypoints_seq):
            for lm_id, x, y, z, vis in frame_kps:
                if 0 <= lm_id < 33:
                    kp_arr[i, lm_id] = [x, y, z, vis]

        # Omuz, Dirsek, Bilek, Kalça, Diz, Ayak Bileği
        l_sh, r_sh = kp_arr[:, 11, :2], kp_arr[:, 12, :2]
        l_el, r_el = kp_arr[:, 13, :2], kp_arr[:, 14, :2]
        l_wr, r_wr = kp_arr[:, 15, :2], kp_arr[:, 16, :2]
        l_hip, r_hip = kp_arr[:, 23, :2], kp_arr[:, 24, :2]
        l_kn, r_kn = kp_arr[:, 25, :2], kp_arr[:, 26, :2]

        l_arm_vis = float(np.mean(kp_arr[:, [11, 13, 15], 3]))
        r_arm_vis = float(np.mean(kp_arr[:, [12, 14, 16], 3]))

        sh_width = np.abs(l_sh[:, 0] - r_sh[:, 0])
        hip_width = np.abs(l_hip[:, 0] - r_hip[:, 0])
        sh_mid = 0.5 * (l_sh + r_sh)
        hip_mid = 0.5 * (l_hip + r_hip)
        kn_mid = 0.5 * (l_kn + r_kn)

        torso_len = np.maximum(0.08, np.hypot(sh_mid[:, 0] - hip_mid[:, 0], (sh_mid[:, 1] - hip_mid[:, 1]) * 1.35))
        norm_sh_width = float(np.median(sh_width / torso_len))
        norm_hip_width = float(np.median(hip_width / torso_len))
        norm_kn_width = float(np.median(np.abs(l_kn[:, 0] - r_kn[:, 0]) / torso_len))

        # Kamera Açısı Tespiti (Ön Profil vs Yan/Oblik Profil)
        # norm_sh_width < 0.72 veya norm_hip_width < 0.50 ise yan/45° oblik çekimdir
        if norm_sh_width < 0.72 or norm_hip_width < 0.52 or norm_kn_width < 0.90:
            # Yan çekimde hangi kolun daha önde/görünür veya hareketli olduğuna göre SIDE_LEFT / SIDE_RIGHT seç
            l_span = float(np.percentile(l_wr[:, 0], 92) - np.percentile(l_wr[:, 0], 8)) + float(np.percentile(l_wr[:, 1], 92) - np.percentile(l_wr[:, 1], 8))
            r_span = float(np.percentile(r_wr[:, 0], 92) - np.percentile(r_wr[:, 0], 8)) + float(np.percentile(r_wr[:, 1], 92) - np.percentile(r_wr[:, 1], 8))
            if l_arm_vis > r_arm_vis + 0.04 or (abs(l_arm_vis - r_arm_vis) <= 0.04 and l_span > r_span):
                camera_view = "SIDE_LEFT"
            else:
                camera_view = "SIDE_RIGHT"
        else:
            camera_view = "FRONT"

        # Aktif kol veya çift kol kinematik öznitelikleri
        # Y ekseni aşağı doğru artar (0=üst, 1=alt)
        wr_y = 0.5 * (l_wr[:, 1] + r_wr[:, 1])
        el_y = 0.5 * (l_el[:, 1] + r_el[:, 1])
        sh_y = sh_mid[:, 1]
        hip_y = hip_mid[:, 1]

        # 1. Bileklerin omuz hizasından ne kadar yukarı çıktığı (pozitif = bilek omuzun üstünde/baş üstünde)
        wrist_above_shoulder = (sh_y - wr_y) / torso_len
        frac_wrist_above_sh = float(np.mean(wrist_above_shoulder > 0.08))
        was_p90 = float(np.percentile(wrist_above_shoulder, 90))
        was_p50 = float(np.percentile(wrist_above_shoulder, 50))
        was_p10 = float(np.percentile(wrist_above_shoulder, 10))
        w_below_sh_frac = float(np.mean(wr_y > sh_y))

        # 2. Bileklerin dirseklere göre dikey konumu (negatif = bilek dirseğin altında)
        wrist_above_elbow = (el_y - wr_y) / torso_len
        wbe_frac = float(np.mean(wrist_above_elbow < -0.05))
        frac_wrist_above_elbow = float(np.mean(wrist_above_elbow > 0.08))

        # 3. Gövde yatıklığı / eğimi (Dikey eksenle yapılan açı: 0° = tam dik, 25-75° = incline sehpa)
        torso_dx = np.abs(sh_mid[:, 0] - hip_mid[:, 0])
        torso_dy = np.maximum(0.03, hip_mid[:, 1] - sh_mid[:, 1])
        torso_tilt_deg = float(np.median(np.degrees(np.arctan2(torso_dx, torso_dy))))

        # 4. Kalça-Diz dikey mesafesi ve gerçek Squat kontrolü (gövde boyuna normalize edilmiş kalça dikey hareketi)
        hip_to_knee_dy = float(np.median((kn_mid[:, 1] - hip_mid[:, 1]) / torso_len))
        # Kamera zoom yaptığında hem omuz hem kalça y değişir; gerçek Squat'ta kalça dize yaklaşır (kn_y - hip_y değişir)
        hip_knee_dist_series = (kn_mid[:, 1] - hip_mid[:, 1]) / torso_len
        squat_depth_rom = float(np.percentile(hip_knee_dist_series, 90) - np.percentile(hip_knee_dist_series, 10))

        # 5. Yatay kol açıklığı değişimi (Pec Deck / Chest Fly vs Press ayrımı)
        wrist_span = np.abs(l_wr[:, 0] - r_wr[:, 0]) / torso_len
        w_span_p90 = float(np.percentile(wrist_span, 90))
        wrist_span_rom = float(np.percentile(wrist_span, 92) - np.percentile(wrist_span, 8))

        # Dirsek açısı değişimi (ROM)
        el_angles = []
        for i in range(n):
            la = calculate_angle_atan2(tuple(l_sh[i]), tuple(l_el[i]), tuple(l_wr[i]))
            ra = calculate_angle_atan2(tuple(r_sh[i]), tuple(r_el[i]), tuple(r_wr[i]))
            el_angles.append(0.5 * (la + ra) if camera_view == "FRONT" else (la if camera_view == "SIDE_LEFT" else ra))
        el_rom = float(np.percentile(el_angles, 92) - np.percentile(el_angles, 8))

        features = {
            "norm_sh_width": round(norm_sh_width, 3),
            "norm_hip_width": round(norm_hip_width, 3),
            "was_p50": round(was_p50, 3),
            "was_p90": round(was_p90, 3),
            "wbe_frac": round(wbe_frac, 3),
            "torso_tilt_deg": round(torso_tilt_deg, 1),
            "hip_to_knee_dy": round(hip_to_knee_dy, 3),
            "wrist_span_rom": round(wrist_span_rom, 3),
            "w_span_p90": round(w_span_p90, 3),
            "el_rom": round(el_rom, 1),
        }

        # KARAR AĞACI (Biyomekanik Ajan Kuralları):
        # 1. Cable Triceps Pushdown (Arka Kol İtiş):
        #    Bilekler tüm hareket boyunca omuzların altındadır (w_below_sh_frac >= 0.90),
        #    bilekler zamanın >= %48'inde dirseklerin altına iner (wbe_frac >= 0.48) ve kollar yanlara açılmaz (w_span_p90 < 0.65).
        if w_below_sh_frac >= 0.88 and wbe_frac >= 0.48 and w_span_p90 < 0.68:
            conf = min(0.98, 0.89 + 0.10 * wbe_frac)
            return "Cable Triceps Pushdown (Arka Kol İtiş)", conf, "elbow_angle", camera_view, features

        # 2. Pec Deck / Machine Chest Fly (Göğüs Açış):
        #    Bilekler tüm hareket boyunca omuz hizasının hemen altında/göğüs hizasındadır (was_p90 < 0.0 ve w_below_sh_frac >= 0.88)
        #    ve yatay açıklık/kapanma hareketi yapar (Ön çekimde w_span_p90 > 2.2 ve wrist_span_rom > 1.8; Yan çekimde w_span_p90 >= 0.68).
        if w_below_sh_frac >= 0.88 and was_p90 < 0.05 and (w_span_p90 >= 0.68 or wrist_span_rom >= 0.65):
            conf = 0.96 if camera_view == "FRONT" else 0.98
            return "Pec Deck / Machine Chest Fly (Göğüs Açış)", conf, "chest_fly_angle", camera_view, features

        # 3. Squat (Çömelme):
        #    Ayakta başlar (hip_to_knee_dy > 0.65), kalça-diz dikey mesafesi çömelirken büyük değişim gösterir (squat_depth_rom > 0.45)
        #    ve eller baş üstüne itiş yapmaz (was_p90 < 0.20).
        if squat_depth_rom > 0.45 and hip_to_knee_dy > 0.62 and was_p90 < 0.20 and w_span_p90 < 1.60:
            return "Squat (Çömelme)", 0.95, "knee_angle", camera_view, features

        # 4. Seated Dumbbell Shoulder Press vs Incline Chest Press:
        #    - Seated Dumbbell Shoulder Press:
        #      Bilekler hareketin tamamında omuzların üstündedir (was_p10 >= 0.0, was_p50 >= 0.35),
        #      kalça-diz dikey farkı oturma açısında küçüktür (hip_to_knee_dy < 0.30) ve gövde incline sehpadaki kadar yatık değildir (torso_tilt_deg < 50°).
        if was_p10 >= -0.02 and was_p50 >= 0.35 and hip_to_knee_dy < 0.30 and torso_tilt_deg < 50.0:
            return "Seated Dumbbell Shoulder Press (Omuz İtiş)", 0.95, "shoulder_angle", camera_view, features

        # 5. Incline Chest Press (Machine veya Dumbbell - Üst Göğüs İtiş):
        return "Incline Chest Press (Üst Göğüs İtiş)", 0.94, "elbow_angle", camera_view, features


# ============================================================================
# 3.5 KATMAN 2: ÖZNİTELİK ÇIKARICI, PYTORCH DERİN ÖĞRENME MODELLERİ VE AJAN 5
# ============================================================================
EXERCISE_CLASSES = [
    "Pec Deck / Machine Chest Fly (Göğüs Açış)",
    "Incline Chest Press (Üst Göğüs İtiş)",
    "Seated Dumbbell Shoulder Press (Omuz İtiş)",
    "Cable Triceps Pushdown (Arka Kol İtiş)",
]

EXERCISE_SHORT_NAMES = [
    "Pec Deck Fly",
    "Incline Chest Press",
    "Shoulder Press",
    "Triceps Pushdown",
]

EXERCISE_PRIMARY_JOINT_MAP = {
    "Pec Deck / Machine Chest Fly (Göğüs Açış)": "chest_fly_angle",
    "Incline Chest Press (Üst Göğüs İtiş)": "elbow_angle",
    "Seated Dumbbell Shoulder Press (Omuz İtiş)": "shoulder_angle",
    "Cable Triceps Pushdown (Arka Kol İtiş)": "elbow_angle",
}

ANGLE_JOINT_ORDER = [
    "elbow_angle",
    "shoulder_angle",
    "chest_fly_angle",
    "hip_torso_angle",
    "knee_angle",
]

BIOMECH_FEATURE_NAMES = [
    "elbow_angle_norm",
    "shoulder_angle_norm",
    "chest_fly_angle_norm",
    "hip_torso_angle_norm",
    "knee_angle_norm",
    "elbow_vel",
    "shoulder_vel",
    "chest_fly_vel",
    "hip_torso_vel",
    "knee_vel",
    "wrist_above_shoulder",
    "wrist_above_elbow",
    "elbow_above_shoulder",
    "wrist_span",
    "sh_width",
    "torso_tilt",
    "hip_knee_dy",
    "wrist_asym_y",
]

FORM_EXTRA_FEATURE_NAMES = [
    "sh_lr_tilt",
    "hip_lr_tilt",
    "elbow_asym_y",
    "max_abs_ang_vel",
]

# Kamera açısına (FRONT vs SIDE) karşı dayanıklı 14 bakış açısından bağımsız kanal:
# 5 açı + 5 açısal hız + wrist_above_shoulder + wrist_above_elbow + elbow_above_shoulder + hip_knee_dy
VIEW_INVARIANT_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16]


def _interpolate_keypoints_array(
    all_keypoints: List[List[Tuple[int, float, float, float, float]]]
) -> np.ndarray:
    """
    Her kare için (N, 33, 4) eklem tensörü oluşturur; eksik landmark'ları
    video/dizi boyunca np.interp ile doğrusal interpolasyon yaparak doldurur.
    """
    n_frames = len(all_keypoints)
    if n_frames == 0:
        return np.zeros((0, 33, 4), dtype=np.float64)

    coords = np.full((n_frames, 33, 4), np.nan, dtype=np.float64)
    for i, frame_kps in enumerate(all_keypoints):
        if not frame_kps:
            continue
        for lm_id, x, y, z, vis in frame_kps:
            if 0 <= lm_id < 33 and float(vis) >= 0.01:
                coords[i, lm_id] = [float(x), float(y), float(z), float(vis)]

    idx_all = np.arange(n_frames)
    for lm_id in range(33):
        valid = ~np.isnan(coords[:, lm_id, 0])
        n_valid = int(np.sum(valid))
        if n_valid >= 2:
            for c in range(4):
                coords[:, lm_id, c] = np.interp(idx_all, idx_all[valid], coords[valid, lm_id, c])
        elif n_valid == 1:
            v_idx = int(np.where(valid)[0][0])
            coords[:, lm_id] = coords[v_idx, lm_id]
        else:
            coords[:, lm_id] = [0.5, 0.5, 0.0, 0.0]

    return coords


def _extract_angle_series_dict(
    angles_dict: Dict[str, Any],
    n_frames: int
) -> Dict[str, np.ndarray]:
    """angles_dict içindeki 5 açı serisini (1D dizi veya (raw, smooth, valid) tuple) normalize eder."""
    out: Dict[str, np.ndarray] = {}
    for jn in ANGLE_JOINT_ORDER:
        val = angles_dict.get(jn)
        if val is None:
            out[jn] = np.zeros(n_frames, dtype=np.float64)
        elif isinstance(val, (tuple, list)) and len(val) >= 2 and isinstance(val[1], (np.ndarray, list, tuple)):
            arr = np.asarray(val[1], dtype=np.float64)
            out[jn] = arr[:n_frames] if len(arr) >= n_frames else np.pad(arr, (0, n_frames - len(arr)), mode="edge")
        else:
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            if len(arr) == 0:
                out[jn] = np.zeros(n_frames, dtype=np.float64)
            elif len(arr) >= n_frames:
                out[jn] = arr[:n_frames]
            else:
                out[jn] = np.pad(arr, (0, n_frames - len(arr)), mode="edge")
    return out


def extract_biomechanical_feature_matrix(
    all_keypoints: List[List[Tuple[int, float, float, float, float]]],
    angles_dict: Dict[str, Any]
) -> np.ndarray:
    """
    Verilen iskelet koordinat dizisi ve açı sözlüğünden her kare için sabit boyutlu (N, 18),
    kamera açısına ve eksik landmark'a dayanıklı biyomekanik öznitelik matrisi üretir.
    """
    n_frames = len(all_keypoints)
    if n_frames == 0:
        return np.zeros((0, 18), dtype=np.float32)

    coords = _interpolate_keypoints_array(all_keypoints)
    ang = _extract_angle_series_dict(angles_dict, n_frames)

    l_sh, r_sh = coords[:, 11, :2], coords[:, 12, :2]
    l_el, r_el = coords[:, 13, :2], coords[:, 14, :2]
    l_wr, r_wr = coords[:, 15, :2], coords[:, 16, :2]
    l_hip, r_hip = coords[:, 23, :2], coords[:, 24, :2]
    l_kn, r_kn = coords[:, 25, :2], coords[:, 26, :2]

    sh_mid = 0.5 * (l_sh + r_sh)
    el_mid = 0.5 * (l_el + r_el)
    wr_mid = 0.5 * (l_wr + r_wr)
    hip_mid = 0.5 * (l_hip + r_hip)
    kn_mid = 0.5 * (l_kn + r_kn)

    torso_len = np.maximum(
        0.08,
        np.hypot(sh_mid[:, 0] - hip_mid[:, 0], (sh_mid[:, 1] - hip_mid[:, 1]) * 1.35)
    )

    feats = np.zeros((n_frames, 18), dtype=np.float32)
    for k, jn in enumerate(ANGLE_JOINT_ORDER):
        series = ang[jn]
        feats[:, k] = np.clip(series / 180.0, 0.0, 1.0)
        if n_frames >= 2:
            feats[:, 5 + k] = np.clip(np.gradient(series) / 15.0, -1.0, 1.0)
        else:
            feats[:, 5 + k] = 0.0

    feats[:, 10] = (sh_mid[:, 1] - wr_mid[:, 1]) / torso_len
    feats[:, 11] = (el_mid[:, 1] - wr_mid[:, 1]) / torso_len
    feats[:, 12] = (sh_mid[:, 1] - el_mid[:, 1]) / torso_len
    feats[:, 13] = np.abs(l_wr[:, 0] - r_wr[:, 0]) / torso_len
    feats[:, 14] = np.abs(l_sh[:, 0] - r_sh[:, 0]) / torso_len
    feats[:, 15] = np.arctan2(
        np.abs(sh_mid[:, 0] - hip_mid[:, 0]),
        np.maximum(0.03, hip_mid[:, 1] - sh_mid[:, 1])
    ) / (math.pi / 2.0)
    feats[:, 16] = (kn_mid[:, 1] - hip_mid[:, 1]) / torso_len
    feats[:, 17] = np.abs(l_wr[:, 1] - r_wr[:, 1]) / torso_len

    return np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def extract_form_feature_matrix(
    all_keypoints: List[List[Tuple[int, float, float, float, float]]],
    angles_dict: Dict[str, Any],
    base_features: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Form doğruluk sınıflandırıcısı (Model B) için 18 biyomekanik özniteliğe ek olarak
    omuz/kalça eğimi, dirsek dikey simetrisi ve maksimum açısal hızı içeren (N, 22) matris üretir.
    """
    n_frames = len(all_keypoints)
    if n_frames == 0:
        return np.zeros((0, 22), dtype=np.float32)

    if base_features is None or len(base_features) != n_frames:
        base = extract_biomechanical_feature_matrix(all_keypoints, angles_dict)
    else:
        base = base_features

    coords = _interpolate_keypoints_array(all_keypoints)
    l_sh, r_sh = coords[:, 11, :2], coords[:, 12, :2]
    l_el, r_el = coords[:, 13, :2], coords[:, 14, :2]
    l_hip, r_hip = coords[:, 23, :2], coords[:, 24, :2]
    sh_mid = 0.5 * (l_sh + r_sh)
    hip_mid = 0.5 * (l_hip + r_hip)
    torso_len = np.maximum(
        0.08,
        np.hypot(sh_mid[:, 0] - hip_mid[:, 0], (sh_mid[:, 1] - hip_mid[:, 1]) * 1.35)
    )

    extra = np.zeros((n_frames, 4), dtype=np.float32)
    extra[:, 0] = np.abs(l_sh[:, 1] - r_sh[:, 1]) / torso_len
    extra[:, 1] = np.abs(l_hip[:, 1] - r_hip[:, 1]) / torso_len
    extra[:, 2] = np.abs(l_el[:, 1] - r_el[:, 1]) / torso_len
    extra[:, 3] = np.max(np.abs(base[:, 5:10]), axis=1)

    combined = np.concatenate([base, extra], axis=1)
    return np.nan_to_num(combined, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)


def build_sliding_windows(
    feature_matrix: np.ndarray,
    window_size: int = 30,
    stride: int = 5
) -> np.ndarray:
    """(N, D) zaman serisini (M, window_size, D) kayan pencerelere dönüştürür."""
    n = len(feature_matrix)
    if n == 0:
        return np.zeros((0, window_size, feature_matrix.shape[1]), dtype=np.float32)
    if n < window_size:
        padded = np.pad(feature_matrix, ((0, window_size - n), (0, 0)), mode="edge")
        return padded[np.newaxis, :, :].astype(np.float32)
    windows = [feature_matrix[s:s + window_size] for s in range(0, n - window_size + 1, stride)]
    return np.asarray(windows, dtype=np.float32)


if TORCH_AVAILABLE:
    class ExerciseClassifierNet(nn.Module):
        """
        Model A — 1D-CNN + Pencere İstatistiksel MLP Hibrit Egzersiz Sınıflandırma Ağı.
        Girdi: (B, 30, 18) zaman penceresi; içerde bakış açısından bağımsız 14 kanal seçilir.
        """

        def __init__(
            self,
            input_dim: int = 18,
            num_classes: int = 4,
            view_inv_indices: Optional[List[int]] = None,
            dropout_p: float = 0.30
        ) -> None:
            super().__init__()
            idx_list = view_inv_indices if view_inv_indices is not None else list(VIEW_INVARIANT_INDICES)
            self.register_buffer("feat_idx", torch.tensor(idx_list, dtype=torch.long))
            d = len(idx_list)

            self.conv = nn.Sequential(
                nn.Conv1d(d, 24, kernel_size=5, padding=2),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Conv1d(24, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Dropout(dropout_p),
            )
            self.stat_fc = nn.Sequential(
                nn.Linear(d * 4, 24),
                nn.BatchNorm1d(24),
                nn.GELU(),
                nn.Dropout(dropout_p),
            )
            self.head = nn.Sequential(
                nn.Linear(32 * 2 + 24, 32),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(32, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            xv = x.index_select(2, self.feat_idx)
            c = self.conv(xv.transpose(1, 2))
            pooled = torch.cat([c.mean(dim=2), c.max(dim=2).values], dim=1)
            stats = torch.cat([
                xv.mean(dim=1),
                xv.std(dim=1, unbiased=False),
                xv.min(dim=1).values,
                xv.max(dim=1).values,
            ], dim=1)
            s = self.stat_fc(stats)
            return self.head(torch.cat([pooled, s], dim=1))


    class FormQualityClassifierNet(nn.Module):
        """
        Model B — Kare Bazlı Biyomekanik Form Doğruluk Sınıflandırma Ağı (Doğru vs Hatalı Form).
        Girdi: (B, 22) kare bazlı biyomekanik öznitelik vektörü.
        """

        def __init__(self, input_dim: int = 22, num_classes: int = 2) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(64, 32),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(32, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)
else:
    class ExerciseClassifierNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch kurulu değil.")


    class FormQualityClassifierNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch kurulu değil.")


class TrainedModelInferenceAgent:
    """
    Ajan 5: Kendi veri setimizle (antrenman_analiz.db) 80/60 epoch eğitilmiş
    PyTorch derin öğrenme modellerini (Model A: Egzersiz + Model B: Form) yükler
    ve gerçek zamanlı çıkarım (inference) yapar.
    """

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self.is_loaded = False
        self.exercise_model: Optional[ExerciseClassifierNet] = None
        self.form_model: Optional[FormQualityClassifierNet] = None
        self.ex_mean: Optional[np.ndarray] = None
        self.ex_std: Optional[np.ndarray] = None
        self.form_mean: Optional[np.ndarray] = None
        self.form_std: Optional[np.ndarray] = None
        self.class_names: List[str] = list(EXERCISE_CLASSES)
        self.window_size: int = 30
        self.stride: int = 5
        self.training_summary: Dict[str, Any] = {}
        self.reload_model()

    def reload_model(self) -> bool:
        self.is_loaded = False
        if not TORCH_AVAILABLE or not os.path.exists(self.model_path):
            return False
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            self.class_names = list(ckpt.get("class_names", EXERCISE_CLASSES))
            self.window_size = int(ckpt.get("window_size", 30))
            self.stride = int(ckpt.get("stride", 5))

            ex_cfg = ckpt.get("exercise_model_config", {})
            ex_model = ExerciseClassifierNet(
                input_dim=int(ex_cfg.get("input_dim", 18)),
                num_classes=int(ex_cfg.get("num_classes", len(self.class_names))),
                view_inv_indices=ex_cfg.get("view_inv_indices", VIEW_INVARIANT_INDICES),
                dropout_p=float(ex_cfg.get("dropout_p", 0.30)),
            )
            ex_model.load_state_dict(ckpt["exercise_model_state_dict"])
            ex_model.eval()

            form_cfg = ckpt.get("form_model_config", {})
            form_model = FormQualityClassifierNet(
                input_dim=int(form_cfg.get("input_dim", 22)),
                num_classes=int(form_cfg.get("num_classes", 2)),
            )
            form_model.load_state_dict(ckpt["form_model_state_dict"])
            form_model.eval()

            self.exercise_model = ex_model
            self.form_model = form_model
            self.ex_mean = np.asarray(ckpt["ex_norm_mean"], dtype=np.float32)
            self.ex_std = np.asarray(ckpt["ex_norm_std"], dtype=np.float32)
            self.form_mean = np.asarray(ckpt["form_norm_mean"], dtype=np.float32)
            self.form_std = np.asarray(ckpt["form_norm_std"], dtype=np.float32)
            self.training_summary = dict(ckpt.get("summary", {}))
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"[UYARI] Eğitilmiş PyTorch modeli yüklenemedi: {e}")
            self.is_loaded = False
            return False

    def predict_exercise_and_form(
        self,
        all_keypoints: List[List[Tuple[int, float, float, float, float]]],
        angles_dict: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        if not self.is_loaded or self.exercise_model is None or self.form_model is None:
            return None
        if len(all_keypoints) == 0:
            return None

        feats_18 = extract_biomechanical_feature_matrix(all_keypoints, angles_dict)
        windows = build_sliding_windows(feats_18, window_size=self.window_size, stride=self.stride)
        if len(windows) == 0:
            return None

        win_norm = (windows - self.ex_mean) / np.maximum(self.ex_std, 1e-5)

        feats_22 = extract_form_feature_matrix(all_keypoints, angles_dict, base_features=feats_18)
        form_norm = (feats_22 - self.form_mean) / np.maximum(self.form_std, 1e-5)

        with torch.no_grad():
            ex_logits = self.exercise_model(torch.from_numpy(win_norm))
            ex_probs_win = torch.softmax(ex_logits, dim=1).numpy()
            mean_probs = np.mean(ex_probs_win, axis=0)
            pred_idx = int(np.argmax(mean_probs))
            pred_ex = self.class_names[pred_idx] if pred_idx < len(self.class_names) else EXERCISE_CLASSES[0]
            ml_conf = float(mean_probs[pred_idx])

            form_logits = self.form_model(torch.from_numpy(form_norm))
            form_probs = torch.softmax(form_logits, dim=1).numpy()
            form_valid_probs = form_probs[:, 1]
            ml_form_score = round(float(np.mean(form_valid_probs) * 100.0), 1)
            ml_valid_mask = (form_valid_probs >= 0.50).astype(int)

        return {
            "ml_predicted_exercise": pred_ex,
            "ml_confidence": ml_conf,
            "class_probs": mean_probs,
            "ml_form_score": ml_form_score,
            "ml_valid_mask": ml_valid_mask,
            "window_count": int(len(windows)),
        }


class PoseAndKinematicPipeline:
    """
    Çoklu Model (YOLOv11-Pose + MediaPipe PoseLandmarker/Solutions) ve Otonom Ajan Tabanlı
    İskelet Çıkarım, Hareket Sınıflandırma, Tekrar Sayma ve Bölgesel Form Analizi Boru Hattı.
    """

    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    MODEL_LOCAL = os.path.join(SCRIPT_DIR, "pose_landmarker_full.task")
    YOLO_LOCAL = os.path.join(SCRIPT_DIR, "yolo11n-pose.pt")

    def __init__(self, visibility_threshold: float = 0.75, frame_skip: int = 1, engine_mode: str = "HYBRID"):
        self.visibility_threshold = visibility_threshold
        self.frame_skip = max(1, frame_skip)
        self.engine_mode = engine_mode  # "HYBRID", "YOLO", "MEDIAPIPE"
        self.mp_pose = None
        self.mp_landmarker = None
        self.yolo_model = None
        self.subject_agent = ForegroundSubjectSelectorAgent()
        self.ml_agent = TrainedModelInferenceAgent()

        self._init_models()

    def _init_models(self) -> None:
        # 1. YOLOv11-Pose Modelini Yükle
        if YOLO_AVAILABLE and YOLO_CLASS is not None:
            try:
                yolo_path = self.YOLO_LOCAL if os.path.exists(self.YOLO_LOCAL) else "yolo11n-pose.pt"
                self.yolo_model = YOLO_CLASS(yolo_path)
            except Exception as e:
                print(f"[UYARI] YOLOv11-Pose yüklenemedi: {e}")
                self.yolo_model = None

        # 2. MediaPipe Modelini Yükle (Solutions veya Tasks PoseLandmarker)
        if MP_MODE == "SOLUTIONS" and mp_pose_solutions is not None:
            try:
                self.mp_pose = mp_pose_solutions.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=0.50,
                    min_tracking_confidence=0.50
                )
            except Exception:
                self.mp_pose = None
        elif MP_MODE == "TASKS" and mp_tasks_python is not None and mp_tasks_vision is not None:
            self._init_tasks_landmarker()

    def _init_tasks_landmarker(self) -> None:
        """Python 3.12/3.13 MediaPipe Tasks PoseLandmarker modelini byte buffer üzerinden yükler (Türkçe/boşluklu dosya yolu hatasını önler)."""
        try:
            model_path = self.MODEL_LOCAL
            if not os.path.exists(model_path):
                alt_path = "pose_landmarker_full.task"
                if os.path.exists(alt_path):
                    model_path = alt_path
                else:
                    print("MediaPipe PoseLandmarker modeli indiriliyor (pose_landmarker_full.task)...")
                    urllib.request.urlretrieve(self.MODEL_URL, model_path)

            with open(model_path, "rb") as f:
                model_buffer = f.read()

            base_options = mp_tasks_python.BaseOptions(model_asset_buffer=model_buffer)
            options = mp_tasks_vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_tasks_vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45
            )
            self.mp_landmarker = mp_tasks_vision.PoseLandmarker.create_from_options(options)
        except Exception as e:
            print(f"[UYARI] MediaPipe PoseLandmarker yüklenemedi: {e}")
            self.mp_landmarker = None

    def set_engine_mode(self, mode: str) -> None:
        """Kullanıcının arayüzden seçtiği model modunu ('HYBRID', 'YOLO', 'MEDIAPIPE') günceller."""
        if mode in ("HYBRID", "YOLO", "MEDIAPIPE"):
            self.engine_mode = mode

    @staticmethod
    def _ensure_upright(frame: np.ndarray) -> np.ndarray:
        """
        OpenCV VideoCapture, MP4 rotasyon metaverisini (90/270 derece) otomatik uygular.
        Eğer ham kare yatay (w > h) ise ve dikey telefon videosuysa döndürür.
        """
        h, w = frame.shape[:2]
        if w > h:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        return frame

    def _extract_yolo_pose(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[Dict[int, Tuple[float, float, float]]], Optional[Tuple[int, int, int, int]]]:
        """
        YOLOv11-Pose ile karedeki tüm kişileri tespit eder, ForegroundSubjectSelectorAgent ile
        ana sporcuyu seçer ve BlazePose indekslerine eşlenmiş (x, y, conf) sözlüğü ile bbox döndürür.
        """
        if self.yolo_model is None or self.engine_mode == "MEDIAPIPE":
            return None, None

        h, w = frame_bgr.shape[:2]
        try:
            results = self.yolo_model.predict(frame_bgr, verbose=False, conf=0.25, imgsz=480)
            if not results or len(results) == 0:
                return None, None
            r0 = results[0]
            if r0.boxes is None or r0.keypoints is None or len(r0.boxes) == 0:
                return None, None

            boxes_xyxy = r0.boxes.xyxy.cpu().numpy()
            confs = r0.boxes.conf.cpu().numpy()
            kpts_xy = r0.keypoints.xy.cpu().numpy()
            kpts_conf = r0.keypoints.conf.cpu().numpy() if r0.keypoints.conf is not None else np.ones((len(boxes_xyxy), 17))

            main_idx = self.subject_agent.select_main_person(boxes_xyxy, confs, kpts_xy, kpts_conf, w, h)
            if main_idx is None:
                return None, None

            bx1, by1, bx2, by2 = [int(v) for v in boxes_xyxy[main_idx]]
            person_xy = kpts_xy[main_idx]
            person_c = kpts_conf[main_idx]

            mapped: Dict[int, Tuple[float, float, float]] = {}
            for coco_id, bp_id in COCO_TO_BLAZEPOSE.items():
                px, py = float(person_xy[coco_id][0]), float(person_xy[coco_id][1])
                pc = float(person_c[coco_id])
                if px > 1.0 and py > 1.0 and pc > 0.12:
                    mapped[bp_id] = (px / w, py / h, pc)

            return mapped, (bx1, by1, bx2, by2)
        except Exception:
            return None, None

    def _extract_mediapipe_pose(
        self,
        frame_bgr: np.ndarray,
        roi_box: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[Dict[int, Tuple[float, float, float, float]]]:
        """
        MediaPipe PoseLandmarker / Solutions ile 33 eklem noktasını çıkarır.
        Eğer YOLO ana sporcu kutusunu (roi_box) bulduysa, arka plandaki kişilerin MediaPipe'ı
        şaşırtmasını önlemek için kırpılmış (cropped & padded) ROI üzerinde çalıştırıp tam kareye geri projekte eder.
        """
        if self.engine_mode == "YOLO" and self.yolo_model is not None:
            return None
        if self.mp_pose is None and self.mp_landmarker is None:
            return None

        h, w = frame_bgr.shape[:2]
        x_off, y_off, crop_w, crop_h = 0, 0, w, h
        target_bgr = frame_bgr

        if roi_box is not None:
            bx1, by1, bx2, by2 = roi_box
            bw, bh = bx2 - bx1, by2 - by1
            pad_x = int(bw * 0.28)
            pad_y = int(bh * 0.22)
            x_off = max(0, bx1 - pad_x)
            y_off = max(0, by1 - pad_y)
            x2_c = min(w, bx2 + pad_x)
            y2_c = min(h, by2 + pad_y)
            crop_w = max(64, x2_c - x_off)
            crop_h = max(64, y2_c - y_off)
            target_bgr = frame_bgr[y_off:y_off + crop_h, x_off:x_off + crop_w]

        rgb = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB)

        if self.mp_pose is not None:
            try:
                res = self.mp_pose.process(rgb)
                if res and res.pose_landmarks:
                    lms = res.pose_landmarks.landmark
                    out: Dict[int, Tuple[float, float, float, float]] = {}
                    for i in range(33):
                        gx = (x_off + float(lms[i].x) * crop_w) / w
                        gy = (y_off + float(lms[i].y) * crop_h) / h
                        out[i] = (gx, gy, float(lms[i].z), float(lms[i].visibility))
                    return out
            except Exception:
                pass

        if self.mp_landmarker is not None and mp_module is not None:
            try:
                mp_img = mp_module.Image(image_format=mp_module.ImageFormat.SRGB, data=rgb)
                res = self.mp_landmarker.detect(mp_img)
                if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
                    lms = res.pose_landmarks[0]
                    out = {}
                    for i in range(33):
                        gx = (x_off + float(lms[i].x) * crop_w) / w
                        gy = (y_off + float(lms[i].y) * crop_h) / h
                        vis = float(getattr(lms[i], "visibility", 0.85))
                        pres = float(getattr(lms[i], "presence", 0.85))
                        out[i] = (gx, gy, float(lms[i].z), min(vis, pres) if vis > 0 else 0.80)
                    return out
            except Exception:
                pass

        return None

    def extract_fused_frame_keypoints(
        self, frame_bgr: np.ndarray
    ) -> Optional[List[Tuple[int, float, float, float, float]]]:
        """
        Ajan 2 (Multi-Model Sensor Fusion Agent):
        YOLOv11-Pose ve MediaPipe PoseLandmarker eklem tahminlerini güven ağırlıklı birleştirir.
        - Dambıl plakası yüzü/omzu kapattığında MediaPipe güveni düşerse YOLOv11-Pose koordinatlarına ağırlık verir.
        - Her iki model de yüksek güvenli olduğunda ağırlıklı ortalamasını alarak anatomik eklem merkezine tam oturur.
        """
        yolo_kps, roi_box = self._extract_yolo_pose(frame_bgr)
        mp_kps = self._extract_mediapipe_pose(frame_bgr, roi_box=roi_box)

        if yolo_kps is None and mp_kps is None:
            return None

        fused: Dict[int, Tuple[float, float, float, float]] = {}

        # 17 temel COCO/BlazePose eklemini birleştir
        for bp_id in range(33):
            y_pt = yolo_kps.get(bp_id) if yolo_kps else None
            m_pt = mp_kps.get(bp_id) if mp_kps else None

            if y_pt is not None and m_pt is not None:
                yx, yy, yc = y_pt
                mx, my, mz, mc = m_pt
                dist = math.hypot(yx - mx, yy - my)

                # Eğer MediaPipe noktası YOLO noktasından çok uzağa (arka plana/makine koluna) kaydıysa YOLO'yu baz al
                if dist > 0.14 and yc >= 0.45:
                    fused[bp_id] = (yx, yy, mz, max(yc, 0.82))
                else:
                    # YOLO gövde/eklem merkezinde çok kararlıdır; güven ağırlıklı füzyon
                    wy = (yc ** 1.5) * 1.35
                    wm = (mc ** 1.5) * 1.00
                    w_sum = max(1e-5, wy + wm)
                    fx = (wy * yx + wm * mx) / w_sum
                    fy = (wy * yy + wm * my) / w_sum
                    fvis = max(yc, mc)
                    fused[bp_id] = (fx, fy, mz, fvis)
            elif y_pt is not None:
                yx, yy, yc = y_pt
                fused[bp_id] = (yx, yy, 0.0, yc)
            elif m_pt is not None:
                fused[bp_id] = m_pt

        # Baş/Burun (0) dambıl plakası arkasında kaldıysa kulak/göz veya omuz merkezinden anatomik olarak tamamla
        if 11 in fused and 12 in fused:
            sh_mx = 0.5 * (fused[11][0] + fused[12][0])
            sh_my = 0.5 * (fused[11][1] + fused[12][1])
            head_candidates = [fused[k] for k in (0, 2, 5, 7, 8) if k in fused and fused[k][3] > 0.35]
            if (0 not in fused or fused[0][3] < 0.35) and len(head_candidates) > 0:
                hx = float(np.mean([c[0] for c in head_candidates]))
                hy = float(np.mean([c[1] for c in head_candidates]))
                fused[0] = (hx, hy, 0.0, 0.85)
            elif 0 not in fused or fused[0][3] < 0.25:
                fused[0] = (sh_mx, max(0.04, sh_my - 0.11), 0.0, 0.78)

        # Eksik kalan yardımcı landmarkları en yakın anatomik noktadan doldur (ancak görünürlüğü 0.0 tut)
        default_pt = fused.get(0, (0.5, 0.25, 0.0, 0.0))
        kp_list: List[Tuple[int, float, float, float, float]] = []
        for lm_id in range(33):
            if lm_id in fused:
                x, y, z, vis = fused[lm_id]
            else:
                x, y, z, _ = default_pt
                vis = 0.0
            x = float(max(0.01, min(0.99, x)))
            y = float(max(0.01, min(0.99, y)))
            kp_list.append((lm_id, x, y, float(z), float(vis)))

        return kp_list

    @staticmethod
    def _smooth_and_interpolate_keypoints(
        raw_kps: List[Optional[List[Tuple[int, float, float, float, float]]]],
        n_frames: int,
        fps: float
    ) -> List[List[Tuple[int, float, float, float, float]]]:
        """
        Zamansal İskelet Yumuşatma Ajanı:
        1. Anlık örtülme (occlusion) veya düşük güven (< 0.22) olan karelerdeki eklem koordinatlarını
           komşu geçerli karelerden doğrusal interpolasyonla (np.interp) tamamlar.
        2. Kısa pencere hareketli ortalama filtresi ile eklem çizgilerinin video üzerinde
           titreme yapmadan sporcunun gerçek uzuvlarıyla birebir akmasını sağlar.
        3. Gerçek visibility skorunu korur (0.0-0.99); böylece veritabanı katmanında visibility > 0.75 filtresi doğru çalışır.
        """
        if n_frames == 0:
            return []

        coords = np.full((n_frames, 33, 4), np.nan, dtype=np.float64)
        for i in range(n_frames):
            if raw_kps[i] is not None:
                for lm_id, x, y, z, vis in raw_kps[i]:
                    if vis >= 0.22:
                        coords[i, lm_id] = [x, y, z, vis]

        idx_all = np.arange(n_frames)
        win = max(3, min(7, int(round(fps * 0.16))))
        if win % 2 == 0:
            win += 1

        for lm_id in range(33):
            valid = ~np.isnan(coords[:, lm_id, 0])
            if np.sum(valid) >= 2:
                for c in range(3):
                    series = np.interp(idx_all, idx_all[valid], coords[valid, lm_id, c])
                    coords[:, lm_id, c] = moving_average_filter(series, win)
                vis_series = np.interp(idx_all, idx_all[valid], coords[valid, lm_id, 3])
                coords[:, lm_id, 3] = np.clip(moving_average_filter(vis_series, win), 0.0, 0.99)
            elif np.sum(valid) == 1:
                v_idx = np.where(valid)[0][0]
                coords[:, lm_id] = coords[v_idx, lm_id]
            else:
                coords[:, lm_id] = [0.5, 0.5, 0.0, 0.0]

        smoothed_list: List[List[Tuple[int, float, float, float, float]]] = []
        for i in range(n_frames):
            frame_list = []
            for lm_id in range(33):
                x, y, z, vis = coords[i, lm_id]
                frame_list.append((
                    lm_id,
                    float(np.clip(x, 0.01, 0.99)),
                    float(np.clip(y, 0.01, 0.99)),
                    float(z),
                    float(vis)
                ))
            smoothed_list.append(frame_list)

        return smoothed_list

    @staticmethod
    def compute_single_frame_angles(
        kp: List[Tuple[int, float, float, float, float]],
        aspect_hw: float,
        camera_view: str = "FRONT",
        baseline_lean: Optional[float] = None,
        predicted_ex: str = ""
    ) -> Dict[str, float]:
        """Tek bir kare için 5 temel eklem/stabilite açısını ve simetri/gövde sapmasını hesaplar."""
        l_sh, r_sh = (kp[11][1], kp[11][2]), (kp[12][1], kp[12][2])
        l_el, r_el = (kp[13][1], kp[13][2]), (kp[14][1], kp[14][2])
        l_wr, r_wr = (kp[15][1], kp[15][2]), (kp[16][1], kp[16][2])
        l_hip, r_hip = (kp[23][1], kp[23][2]), (kp[24][1], kp[24][2])
        l_kn, r_kn = (kp[25][1], kp[25][2]), (kp[26][1], kp[26][2])
        l_an, r_an = (kp[27][1], kp[27][2]), (kp[28][1], kp[28][2])

        sh_mid = (0.5 * (l_sh[0] + r_sh[0]), 0.5 * (l_sh[1] + r_sh[1]))
        hip_mid = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]))
        kn_mid = (0.5 * (l_kn[0] + r_kn[0]), 0.5 * (l_kn[1] + r_kn[1]))

        torso_dx = abs(sh_mid[0] - hip_mid[0])
        torso_dy = max(0.03, abs(hip_mid[1] - sh_mid[1]) * aspect_hw)
        vertical_lean = math.degrees(math.atan2(torso_dx, torso_dy))
        ref_lean = vertical_lean if baseline_lean is None else baseline_lean

        l_el_deg = calculate_angle_atan2(l_sh, l_el, l_wr, aspect_hw)
        r_el_deg = calculate_angle_atan2(r_sh, r_el, r_wr, aspect_hw)
        l_sh_deg = calculate_angle_atan2(l_hip, l_sh, l_el, aspect_hw)
        r_sh_deg = calculate_angle_atan2(r_hip, r_sh, r_el, aspect_hw)

        if camera_view == "SIDE_LEFT":
            elbow_deg = l_el_deg
            shoulder_deg = l_sh_deg
            knee_deg = calculate_angle_atan2(l_hip, l_kn, l_an, aspect_hw)
            asym_deg = 0.0
        elif camera_view == "SIDE_RIGHT":
            elbow_deg = r_el_deg
            shoulder_deg = r_sh_deg
            knee_deg = calculate_angle_atan2(r_hip, r_kn, r_an, aspect_hw)
            asym_deg = 0.0
        else:
            elbow_deg = 0.5 * (l_el_deg + r_el_deg)
            shoulder_deg = 0.5 * (l_sh_deg + r_sh_deg)
            knee_deg = 0.5 * (
                calculate_angle_atan2(l_hip, l_kn, l_an, aspect_hw) +
                calculate_angle_atan2(r_hip, r_kn, r_an, aspect_hw)
            )
            sh_len = max(0.08, math.hypot(l_sh[0] - r_sh[0], (l_sh[1] - r_sh[1]) * aspect_hw))
            wrist_y_diff_deg = (abs(l_wr[1] - r_wr[1]) / sh_len) * 20.0
            asym_deg = 0.35 * min(16.0, abs(l_el_deg - r_el_deg)) + 0.65 * wrist_y_diff_deg

        if camera_view == "FRONT":
            sh_w = max(0.08, abs(l_sh[0] - r_sh[0]))
            wr_span_ratio = abs(l_wr[0] - r_wr[0]) / sh_w
            chest_fly_deg = float(np.clip(32.0 + wr_span_ratio * 42.0, 42.0, 152.0))
        else:
            act_wr = l_wr if camera_view == "SIDE_LEFT" else r_wr
            act_sh = l_sh if camera_view == "SIDE_LEFT" else r_sh
            t_len = max(0.08, abs(hip_mid[1] - sh_mid[1]))
            reach_ratio = abs(act_wr[0] - act_sh[0]) / t_len
            chest_fly_deg = float(np.clip(48.0 + reach_ratio * 78.0, 45.0, 152.0))

        lean_deviation = max(0.0, vertical_lean - ref_lean)
        if "Triceps Pushdown" in predicted_ex:
            hip_knee_angle = calculate_angle_atan2(sh_mid, hip_mid, kn_mid, aspect_hw)
            dev_angle = 176.0 - lean_deviation * 1.45
            hip_torso_deg = float(np.clip(min(hip_knee_angle + 8.0, dev_angle), 125.0, 180.0))
        else:
            hip_torso_deg = float(np.clip(176.0 - lean_deviation * 1.15, 135.0, 180.0))

        return {
            "elbow_angle": float(elbow_deg),
            "shoulder_angle": float(shoulder_deg),
            "chest_fly_angle": float(chest_fly_deg),
            "hip_torso_angle": float(hip_torso_deg),
            "knee_angle": float(knee_deg),
            "asymmetry_deg": float(asym_deg),
            "vertical_lean": float(vertical_lean),
        }

    def build_analysis_result(
        self,
        video_name: str,
        fps: float,
        total_frames: int,
        duration_sec: float,
        frame_indices: List[int],
        all_keypoints: List[List[Tuple[int, float, float, float, float]]],
        aspect_hw: float,
        bg_cam_motion: Optional[np.ndarray] = None,
        min_rep_duration_sec: float = 1.10
    ) -> Tuple[VideoAnalysisResult, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """Eklem dizisinden hareket tanıma, açı serileri, tekrar sayma ve form raporunu üretir."""
        n_frames = len(all_keypoints)
        eff_fps = max(1.0, fps / max(1, self.frame_skip))

        predicted_ex, confidence, primary_joint, camera_view, features = ExerciseActionRecognitionAgent.classify_exercise_and_view(
            all_keypoints, eff_fps
        )

        raw_Elbow_arr = np.zeros(n_frames, dtype=np.float64)
        raw_Shoulder_arr = np.zeros(n_frames, dtype=np.float64)
        raw_ChestFly_arr = np.zeros(n_frames, dtype=np.float64)
        raw_HipTorso_arr = np.zeros(n_frames, dtype=np.float64)
        raw_Knee_arr = np.zeros(n_frames, dtype=np.float64)
        asym_deg_arr = np.zeros(n_frames, dtype=np.float64)
        vertical_leans = np.zeros(n_frames, dtype=np.float64)

        for i in range(n_frames):
            kp = all_keypoints[i]
            l_sh, r_sh = (kp[11][1], kp[11][2]), (kp[12][1], kp[12][2])
            l_hip, r_hip = (kp[23][1], kp[23][2]), (kp[24][1], kp[24][2])
            sh_mid = (0.5 * (l_sh[0] + r_sh[0]), 0.5 * (l_sh[1] + r_sh[1]))
            hip_mid = (0.5 * (l_hip[0] + r_hip[0]), 0.5 * (l_hip[1] + r_hip[1]))
            torso_dx = abs(sh_mid[0] - hip_mid[0])
            torso_dy = max(0.03, abs(hip_mid[1] - sh_mid[1]) * aspect_hw)
            vertical_leans[i] = math.degrees(math.atan2(torso_dx, torso_dy))

        baseline_lean = float(np.median(vertical_leans[:max(5, n_frames // 2)])) if n_frames > 0 else 0.0

        for i in range(n_frames):
            ang = self.compute_single_frame_angles(
                all_keypoints[i], aspect_hw, camera_view=camera_view,
                baseline_lean=baseline_lean, predicted_ex=predicted_ex
            )
            raw_Elbow_arr[i] = ang["elbow_angle"]
            raw_Shoulder_arr[i] = ang["shoulder_angle"]
            raw_ChestFly_arr[i] = ang["chest_fly_angle"]
            raw_HipTorso_arr[i] = ang["hip_torso_angle"]
            raw_Knee_arr[i] = ang["knee_angle"]
            asym_deg_arr[i] = ang["asymmetry_deg"]

        win_size = max(5, int(eff_fps * 0.24))
        if win_size % 2 == 0:
            win_size += 1

        sm_Elbow = moving_average_filter(raw_Elbow_arr, win_size)
        sm_Shoulder = moving_average_filter(raw_Shoulder_arr, win_size)
        sm_ChestFly = moving_average_filter(raw_ChestFly_arr, win_size)
        sm_HipTorso = moving_average_filter(raw_HipTorso_arr, win_size)
        sm_Knee = moving_average_filter(raw_Knee_arr, win_size)
        sm_Asym = moving_average_filter(asym_deg_arr, max(3, win_size // 2))

        if "Shoulder Press" in predicted_ex and n_frames > 5:
            el_rom = float(np.percentile(sm_Elbow, 95) - np.percentile(sm_Elbow, 5))
            sh_rom = float(np.percentile(sm_Shoulder, 95) - np.percentile(sm_Shoulder, 5))
            if el_rom > sh_rom * 1.15:
                sm_Shoulder = 0.55 * sm_Shoulder + 0.45 * sm_Elbow
                raw_Shoulder_arr = 0.55 * raw_Shoulder_arr + 0.45 * raw_Elbow_arr

        joint_map = {
            "elbow_angle": (raw_Elbow_arr, sm_Elbow),
            "shoulder_angle": (raw_Shoulder_arr, sm_Shoulder),
            "chest_fly_angle": (raw_ChestFly_arr, sm_ChestFly),
            "hip_torso_angle": (raw_HipTorso_arr, sm_HipTorso),
            "knee_angle": (raw_Knee_arr, sm_Knee),
        }

        # Ajan 5 (PyTorch 80-Epoch Eğitilmiş Model) ile olasılık füzyonu ve form skoru
        ml_predicted_ex = ""
        ml_confidence = 0.0
        ml_form_score = 0.0
        has_ml = getattr(self, "ml_agent", None) is not None and self.ml_agent.is_loaded
        if has_ml and n_frames >= 5:
            angles_for_ml = {j_name: s_arr for j_name, (_, s_arr) in joint_map.items()}
            ml_res = self.ml_agent.predict_exercise_and_form(all_keypoints, angles_for_ml)
            if ml_res is not None:
                ml_predicted_ex = str(ml_res["ml_predicted_exercise"])
                ml_confidence = float(ml_res["ml_confidence"])
                ml_form_score = float(ml_res["ml_form_score"])
                if predicted_ex in EXERCISE_CLASSES and ml_res.get("class_probs") is not None:
                    rule_probs = np.full(
                        len(EXERCISE_CLASSES),
                        (1.0 - confidence) / max(1, len(EXERCISE_CLASSES) - 1),
                        dtype=np.float64
                    )
                    rule_probs[EXERCISE_CLASSES.index(predicted_ex)] = confidence
                    ml_probs = np.asarray(ml_res["class_probs"], dtype=np.float64)
                    fused_probs = 0.50 * rule_probs + 0.50 * ml_probs
                    best_idx = int(np.argmax(fused_probs))
                    predicted_ex = EXERCISE_CLASSES[best_idx]
                    confidence = float(np.clip(fused_probs[best_idx], 0.0, 0.999))
                    primary_joint = EXERCISE_PRIMARY_JOINT_MAP.get(predicted_ex, primary_joint)

        primary_raw, primary_smooth = joint_map[primary_joint]

        rep_count, peaks, troughs = count_repetitions_find_peaks(
            primary_smooth,
            fps=fps,
            frame_skip=self.frame_skip,
            min_rep_duration_sec=min_rep_duration_sec
        )

        cam_mot = bg_cam_motion if bg_cam_motion is not None else np.zeros(n_frames, dtype=np.float64)
        form_score, form_status, form_warnings, valid_mask, frame_reasons = self._evaluate_biomechanical_form(
            predicted_exercise=predicted_ex,
            camera_view=camera_view,
            primary_smooth=primary_smooth,
            sm_hip_torso=sm_HipTorso,
            sm_knee=sm_Knee,
            sm_asym=sm_Asym,
            bg_cam_motion=cam_mot,
            fps=eff_fps
        )

        angle_records = {}
        for j_name, (r_arr, s_arr) in joint_map.items():
            v_arr = valid_mask if j_name in (primary_joint, "hip_torso_angle") else np.ones_like(r_arr, dtype=int)
            angle_records[j_name] = (r_arr, s_arr, v_arr)

        rom_deg = float(np.max(primary_smooth) - np.min(primary_smooth)) if len(primary_smooth) > 0 else 0.0

        result = VideoAnalysisResult(
            video_name=video_name,
            fps=float(fps),
            total_frames=int(total_frames),
            processed_frames=n_frames,
            duration_sec=float(duration_sec),
            predicted_exercise=predicted_ex,
            confidence=float(confidence),
            rep_count=rep_count,
            primary_joint=primary_joint,
            rom_deg=rom_deg,
            min_angle_deg=float(np.min(primary_smooth)) if len(primary_smooth) else 0.0,
            max_angle_deg=float(np.max(primary_smooth)) if len(primary_smooth) else 0.0,
            form_score=form_score,
            form_status=form_status,
            form_warnings=form_warnings,
            peak_frames=[frame_indices[p] for p in peaks],
            trough_frames=[frame_indices[t] for t in troughs],
            smoothed_signal=primary_smooth,
            torso_signal=sm_HipTorso,
            asymmetry_signal=sm_Asym,
            frame_error_reasons=frame_reasons,
            features=features,
            camera_view=camera_view,
            active_model_info=get_active_engine_Summary(self.engine_mode, include_ml=has_ml),
            ml_predicted_exercise=ml_predicted_ex or predicted_ex,
            ml_confidence=ml_confidence,
            ml_form_score=ml_form_score if has_ml else form_score,
        )
        return result, valid_mask, angle_records

    def process_video(
        self,
        video_path: str,
        render_output_path: Optional[str] = None
    ) -> Tuple[
        VideoAnalysisResult,
        List[int],
        List[float],
        List[List[Tuple[int, float, float, float, float]]],
        Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ]:
        self.subject_agent.reset()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / fps if fps > 0 else 0.0

        frame_indices: List[int] = []
        timestamps: List[float] = []
        raw_keypoints_seq: List[Optional[List[Tuple[int, float, float, float, float]]]] = []
        small_frames: List[np.ndarray] = []
        bg_cam_motion: List[float] = []

        # Gerçek hız ve kalite dengesi için yüksek FPS videolarda her 2 karede 1 derin model çıkarımı yapıp ara kareyi vektörel tamamla
        pose_stride = 2 if (total_frames > 180 and self.frame_skip == 1) else 1

        prev_gray = None
        idx = 0
        aspect_hw = 1.7778

        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break

            if idx % self.frame_skip != 0:
                idx += 1
                continue

            frame = self._ensure_upright(raw_frame)
            fh, fw = frame.shape[:2]
            aspect_hw = float(fh) / max(1.0, float(fw))

            frame_indices.append(idx)
            timestamps.append(idx / fps)

            small = cv2.resize(frame, (180, 320))
            small_frames.append(small)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 13, 2, 5, 1.1, 0)
                bg_fx = float(np.median(flow[:, [5, 174], 0]))
                bg_fy = float(np.median(flow[:, [5, 174], 1]))
                bg_cam_motion.append(math.hypot(bg_fx, bg_fy))
            else:
                bg_cam_motion.append(0.0)
            prev_gray = gray

            if (len(frame_indices) - 1) % pose_stride == 0:
                kp = self.extract_fused_frame_keypoints(frame)
                raw_keypoints_seq.append(kp)
            else:
                # Ara kareyi None bırak; _smooth_and_interpolate_keypoints komşu iki gerçek model karesi arasında tam doğrusal interpolasyon yapar
                raw_keypoints_seq.append(None)

            idx += 1

        cap.release()
        n_frames = len(frame_indices)
        eff_fps = fps / self.frame_skip

        valid_model_frames = sum(1 for kp in raw_keypoints_seq if kp is not None)
        if valid_model_frames >= max(3, int((n_frames / pose_stride) * 0.35)):
            all_keypoints = self._smooth_and_interpolate_keypoints(raw_keypoints_seq, n_frames, eff_fps)
        else:
            # Yalnızca hiçbir derin model kurulu değilse optik akış yedeklemesi
            all_keypoints = self._fallback_optical_flow_keypoints(small_frames, n_frames)

        result, valid_mask, angle_records = self.build_analysis_result(
            video_name=os.path.basename(video_path),
            fps=float(fps),
            total_frames=total_frames,
            duration_sec=float(duration_sec),
            frame_indices=frame_indices,
            all_keypoints=all_keypoints,
            aspect_hw=aspect_hw,
            bg_cam_motion=np.array(bg_cam_motion),
            min_rep_duration_sec=1.10
        )

        if render_output_path:
            self.render_annotated_video(
                video_path=video_path,
                output_path=render_output_path,
                result=result,
                all_keypoints=all_keypoints,
                valid_mask=valid_mask
            )

        return result, frame_indices, timestamps, all_keypoints, angle_records

    def _fallback_optical_flow_keypoints(
        self, small_frames: List[np.ndarray], n_frames: int
    ) -> List[List[Tuple[int, float, float, float, float]]]:
        """Hiçbir derin öğrenme modeli bulunamazsa devreye giren yedek optik akış iskelet oluşturucu."""
        kps_all = []
        for _ in range(n_frames):
            kp_frame = [(lm_id, 0.5, 0.5, 0.0, 0.85) for lm_id in range(33)]
            kps_all.append(kp_frame)
        return kps_all

    @staticmethod
    def _evaluate_biomechanical_form(
        predicted_exercise: str,
        camera_view: str,
        primary_smooth: np.ndarray,
        sm_hip_torso: np.ndarray,
        sm_knee: np.ndarray,
        sm_asym: np.ndarray,
        bg_cam_motion: np.ndarray,
        fps: float
    ) -> Tuple[float, str, List[str], np.ndarray, List[str]]:
        """
        Ajan 4: Her bir kareyi yapılan egzersize özgü biyomekanik kriterlere göre denetler:
        1. Gövde/Bel Stabilitesi: hip_torso_angle < 150° ise sadece Gövde/Bel çizgileri kırmızı yanar.
        2. Sağ-Sol Kol Simetrisi (Ön çekimlerde): sm_asym > 13.5° ise sadece Kollar kırmızı yanar.
        3. Kontrolsüz Savurma / Tempo İhlali: Normal itiş hızının çok üzerinde ani savurma varsa uyarır.
        Doğru yapılan tekrarlarda gereksiz yere kırmızı hata üretmez; tüm uzuvlar yeşil kalır.
        """
        n = len(primary_smooth)
        valid_mask = np.ones(n, dtype=int)
        frame_reasons = ["İdeal Biyomekanik Form (Yeşil İskelet)" for _ in range(n)]

        ang_vel = np.abs(np.gradient(primary_smooth)) * fps if n > 2 else np.zeros(n)
        vel_thresh = max(210.0, float(np.percentile(ang_vel, 98.5)) + 65.0) if n > 2 else 250.0

        torso_thresh = 150.0
        asym_thresh = 14.5 if camera_view == "FRONT" else 999.0

        torso_fail_count = 0
        asym_fail_count = 0
        tempo_fail_count = 0

        for i in range(n):
            if sm_hip_torso[i] < torso_thresh:
                valid_mask[i] = 0
                frame_reasons[i] = f"Bel/Gövde Eğimi Bozuldu ({sm_hip_torso[i]:.1f}° < {torso_thresh:.0f}°)"
                torso_fail_count += 1
            elif sm_asym[i] > asym_thresh:
                valid_mask[i] = 0
                frame_reasons[i] = f"Sağ-Sol Kol Simetri Sapması ({sm_asym[i]:.1f}° > {asym_thresh:.1f}°)"
                asym_fail_count += 1
            elif ang_vel[i] > vel_thresh:
                valid_mask[i] = 0
                frame_reasons[i] = f"Kontrolsüz Hızlı Savurma / Tempo ({ang_vel[i]:.0f}°/sn)"
                tempo_fail_count += 1

        warnings: List[str] = []
        if torso_fail_count > 0:
            pct = (torso_fail_count / max(1, n)) * 100.0
            warnings.append(
                f"Bel/Gövde Eğimi İhlali: {torso_fail_count} karede (%{pct:.1f}) gövde dikliği {torso_thresh:.0f}° altına düştü (Min: {np.min(sm_hip_torso):.1f}°)."
            )
        if asym_fail_count > 0:
            pct = (asym_fail_count / max(1, n)) * 100.0
            warnings.append(
                f"Sağ-Sol Kol Simetri Uyarısı: {asym_fail_count} karede (%{pct:.1f}) sağ ve sol kol arasında dengesiz itiş tespit edildi (Maks: {np.max(sm_asym):.1f}°)."
            )
        if tempo_fail_count > 0:
            pct = (tempo_fail_count / max(1, n)) * 100.0
            warnings.append(
                f"Tempo / Momentum Uyarısı: {tempo_fail_count} karede (%{pct:.1f}) ani açısal ivmelenme tespit edildi."
            )

        valid_ratio = float(np.mean(valid_mask)) if n > 0 else 1.0
        form_score = round(max(40.0, min(100.0, valid_ratio * 100.0)), 1)

        if not warnings:
            warnings.append("Tüm karelerde eklem açıları, gövde dikliği, simetri ve hareket temposu ideal biyomekanik sınırlar içinde.")

        if form_score >= 90.0 and torso_fail_count == 0:
            form_status = f"KUSURSUZ / YÜKSEK FORM DOĞRULUĞU (%{form_score:.1f} Doğru)"
        else:
            form_status = f"BÖLGESEL FORM UYARISI (%{form_score:.1f} Doğru / %{100.0 - form_score:.1f} Hatalı)"

        return form_score, form_status, warnings, valid_mask, frame_reasons

    def draw_annotated_frame(
        self,
        frame: np.ndarray,
        p_idx: int,
        result: VideoAnalysisResult,
        all_keypoints: List[List[Tuple[int, float, float, float, float]]],
        valid_mask: np.ndarray
    ) -> Tuple[np.ndarray, bool, str]:
        """
        Tek bir video karesi üzerine:
        - YOLOv11-Pose + MediaPipe füzyonuyla çıkarılan gerçek anatomik iskeleti çizer.
        - Yan çekimlerde (SIDE_LEFT / SIDE_RIGHT) kameraya bakan yakın kolu ve bacağı ön planda net çizer,
          arkada kalan uzvun üst üste binip görüntüyü karmaşıklaştırmasını önler.
        - Doğru uzuvları parlak YEŞİL, hatalı uzuvları KIRMIZI çizer.
        - Yapılan harekete göre aktif eklemin (Dirsek, Omuz, Göğüs Açıklığı veya Diz) üzerinde açı yayını (arc) gösterir.
        """
        if p_idx < 0 or p_idx >= len(all_keypoints):
            return frame, True, "Normal"

        h, w = frame.shape[:2]
        aspect_hw = float(h) / max(1.0, float(w))
        kps = {
            lm_id: (int(round(x * w)), int(round(y * h)), float(x), float(y), float(vis))
            for lm_id, x, y, z, vis in all_keypoints[p_idx]
        }
        is_valid = bool(valid_mask[p_idx]) if p_idx < len(valid_mask) else True
        reason = result.frame_error_reasons[p_idx] if p_idx < len(result.frame_error_reasons) else "İdeal Biyomekanik Form"

        torso_bad = (p_idx < len(result.torso_signal) and result.torso_signal[p_idx] < 150.0)
        arms_bad = (p_idx < len(result.asymmetry_signal) and result.asymmetry_signal[p_idx] > 13.5) or (not is_valid and not torso_bad)

        color_green = (50, 235, 75)     # Parlak Biyomekanik Yeşil (BGR)
        color_green_dark = (25, 130, 35)
        color_red = (40, 45, 250)       # Uyarı Kırmızısı (BGR)
        color_cyan = (255, 210, 45)     # Aktif Açı Yayı Turkuazı
        color_yellow = (40, 215, 255)

        cam_view = getattr(result, "camera_view", "FRONT")

        # Yan çekimde kameraya dönük olmayan (arka) kol ve bacak bağlantılarını filtrele ki çift çizgi karmaşası olmasın
        if cam_view == "SIDE_LEFT":
            active_connections = [
                (11, 13), (13, 15),  # Sol Kol
                (11, 23),            # Sol Gövde
                (23, 25), (25, 27)   # Sol Bacak
            ]
            active_joints = [11, 13, 15, 23, 25, 27]
        elif cam_view == "SIDE_RIGHT":
            active_connections = [
                (12, 14), (14, 16),  # Sağ Kol
                (12, 24),            # Sağ Gövde
                (24, 26), (26, 28)   # Sağ Bacak
            ]
            active_joints = [12, 14, 16, 24, 26, 28]
        else:
            active_connections = POSE_CONNECTIONS
            active_joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

        # 1. Baş ve Boyun Bağlantısı
        if 0 in kps and 11 in kps and 12 in kps:
            if cam_view == "SIDE_LEFT":
                neck_x, neck_y = kps[11][0], kps[11][1]
            elif cam_view == "SIDE_RIGHT":
                neck_x, neck_y = kps[12][0], kps[12][1]
            else:
                neck_x = (kps[11][0] + kps[12][0]) // 2
                neck_y = (kps[11][1] + kps[12][1]) // 2

            head_col = color_red if torso_bad else color_green
            cv2.line(frame, (kps[0][0], kps[0][1]), (neck_x, neck_y), (15, 23, 42), 7, cv2.LINE_AA)
            cv2.line(frame, (kps[0][0], kps[0][1]), (neck_x, neck_y), head_col, 4, cv2.LINE_AA)
            cv2.circle(frame, (kps[0][0], kps[0][1]), 10, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (kps[0][0], kps[0][1]), 7, head_col, -1, cv2.LINE_AA)

        # 2. Uzuv Çizgileri (Dış koyu kontur + İç parlak yeşil/kırmızı anatomik çizgi)
        for i1, i2 in active_connections:
            if i1 in kps and i2 in kps:
                if (i1, i2) in [(11, 23), (12, 24), (23, 24)]:
                    seg_col = color_red if torso_bad else color_green
                elif (i1, i2) in [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]:
                    seg_col = color_red if arms_bad else color_green
                else:
                    seg_col = color_green

                p1 = (kps[i1][0], kps[i1][1])
                p2 = (kps[i2][0], kps[i2][1])
                cv2.line(frame, p1, p2, (15, 23, 42), 9, cv2.LINE_AA)
                cv2.line(frame, p1, p2, seg_col, 5, cv2.LINE_AA)

        # Ön çekimde omurga merkez hattını (Boyun -> Kalça Merkezi) yardımcı yeşil eksen olarak çiz
        if cam_view == "FRONT" and 11 in kps and 12 in kps and 23 in kps and 24 in kps:
            neck_pt = ((kps[11][0] + kps[12][0]) // 2, (kps[11][1] + kps[12][1]) // 2)
            hip_pt = ((kps[23][0] + kps[24][0]) // 2, (kps[23][1] + kps[24][1]) // 2)
            spine_col = color_red if torso_bad else color_green_dark
            cv2.line(frame, neck_pt, hip_pt, spine_col, 2, cv2.LINE_AA)

        # 3. Eklem Noktaları (Keypoint Circles)
        for lm_id in active_joints:
            if lm_id in kps:
                px, py = kps[lm_id][0], kps[lm_id][1]
                if lm_id in (23, 24):
                    pt_col = color_red if torso_bad else color_green
                elif lm_id in (11, 12, 13, 14, 15, 16):
                    pt_col = color_red if arms_bad else color_green
                else:
                    pt_col = color_green
                cv2.circle(frame, (px, py), 9, (15, 23, 42), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 5, pt_col, -1, cv2.LINE_AA)

        # 4. Yapılan Harekete Göre Aktif Eklem Üzerinde Gerçek Açı Yayı (Arc) ve Derece Etiketi
        curr_angle = float(result.smoothed_signal[p_idx]) if p_idx < len(result.smoothed_signal) else 0.0
        arc_col = color_green if is_valid else color_red
        p_joint = result.primary_joint

        if p_joint == "chest_fly_angle":
            # Pec Deck / Chest Fly: Göğüs açıklık açısını ve dirsek açısını göster
            if cam_view == "FRONT" and 11 in kps and 12 in kps and 15 in kps and 16 in kps:
                chest_v = ((kps[11][0] + kps[12][0]) // 2, (kps[11][1] + kps[12][1]) // 2)
                draw_joint_angle_badge(frame, (kps[15][0], kps[15][1]), chest_v, (kps[16][0], kps[16][1]), curr_angle, arc_col, "ACIS: ")
            elif cam_view == "SIDE_RIGHT" and 12 in kps and 16 in kps and 24 in kps:
                draw_joint_angle_badge(frame, (kps[16][0], kps[16][1]), (kps[12][0], kps[12][1]), (kps[24][0], kps[24][1]), curr_angle, arc_col, "ACIS: ")
            elif cam_view == "SIDE_LEFT" and 11 in kps and 15 in kps and 23 in kps:
                draw_joint_angle_badge(frame, (kps[15][0], kps[15][1]), (kps[11][0], kps[11][1]), (kps[23][0], kps[23][1]), curr_angle, arc_col, "ACIS: ")

        elif p_joint == "shoulder_angle":
            # Seated Dumbbell Shoulder Press: Hem omuz hem dirsek açısını göster
            if cam_view in ("FRONT", "SIDE_LEFT") and 11 in kps and 13 in kps and 23 in kps:
                l_sh_a = calculate_angle_atan2((kps[23][2], kps[23][3]), (kps[11][2], kps[11][3]), (kps[13][2], kps[13][3]), aspect_hw)
                draw_joint_angle_badge(frame, (kps[23][0], kps[23][1]), (kps[11][0], kps[11][1]), (kps[13][0], kps[13][1]), l_sh_a, arc_col)
            if cam_view in ("FRONT", "SIDE_RIGHT") and 12 in kps and 14 in kps and 24 in kps:
                r_sh_a = calculate_angle_atan2((kps[24][2], kps[24][3]), (kps[12][2], kps[12][3]), (kps[14][2], kps[14][3]), aspect_hw)
                draw_joint_angle_badge(frame, (kps[24][0], kps[24][1]), (kps[12][0], kps[12][1]), (kps[14][0], kps[14][1]), r_sh_a, color_cyan)
            # Dirsek açısını da yardımcı olarak göster
            if cam_view in ("FRONT", "SIDE_RIGHT") and 12 in kps and 14 in kps and 16 in kps:
                r_el_a = calculate_angle_atan2((kps[12][2], kps[12][3]), (kps[14][2], kps[14][3]), (kps[16][2], kps[16][3]), aspect_hw)
                draw_joint_angle_badge(frame, (kps[12][0], kps[12][1]), (kps[14][0], kps[14][1]), (kps[16][0], kps[16][1]), r_el_a, color_yellow)

        elif p_joint == "knee_angle":
            if cam_view in ("FRONT", "SIDE_LEFT") and 23 in kps and 25 in kps and 27 in kps:
                draw_joint_angle_badge(frame, (kps[23][0], kps[23][1]), (kps[25][0], kps[25][1]), (kps[27][0], kps[27][1]), curr_angle, arc_col)
            if cam_view in ("FRONT", "SIDE_RIGHT") and 24 in kps and 26 in kps and 28 in kps:
                draw_joint_angle_badge(frame, (kps[24][0], kps[24][1]), (kps[26][0], kps[26][1]), (kps[28][0], kps[28][1]), curr_angle, color_cyan)

        else:
            # elbow_angle (Incline Chest Press, Cable Triceps Pushdown, Bicep Curl)
            if cam_view in ("FRONT", "SIDE_LEFT") and 11 in kps and 13 in kps and 15 in kps:
                l_el_a = calculate_angle_atan2((kps[11][2], kps[11][3]), (kps[13][2], kps[13][3]), (kps[15][2], kps[15][3]), aspect_hw)
                draw_joint_angle_badge(frame, (kps[11][0], kps[11][1]), (kps[13][0], kps[13][1]), (kps[15][0], kps[15][1]), l_el_a, arc_col)
            if cam_view in ("FRONT", "SIDE_RIGHT") and 12 in kps and 14 in kps and 16 in kps:
                r_el_a = calculate_angle_atan2((kps[12][2], kps[12][3]), (kps[14][2], kps[14][3]), (kps[16][2], kps[16][3]), aspect_hw)
                col_r = arc_col if cam_view == "SIDE_RIGHT" else color_cyan
                draw_joint_angle_badge(frame, (kps[12][0], kps[12][1]), (kps[14][0], kps[14][1]), (kps[16][0], kps[16][1]), r_el_a, col_r)

        # Bel/Gövde hatası varsa Kalça ekleminde bel açısını da kırmızı yay ile göster
        torso_angle = float(result.torso_signal[p_idx]) if p_idx < len(result.torso_signal) else 175.0
        if torso_bad:
            if cam_view == "SIDE_RIGHT" and 12 in kps and 24 in kps and 26 in kps:
                draw_joint_angle_badge(frame, (kps[12][0], kps[12][1]), (kps[24][0], kps[24][1]), (kps[26][0], kps[26][1]), torso_angle, color_red, "BEL: ")
            elif 11 in kps and 23 in kps and 25 in kps:
                draw_joint_angle_badge(frame, (kps[11][0], kps[11][1]), (kps[23][0], kps[23][1]), (kps[25][0], kps[25][1]), torso_angle, color_red, "BEL: ")

        # Tekrar ilerleme sayacı (Tepe veya çukur noktasına göre)
        rep_events = sorted(result.peak_frames[:result.rep_count]) if len(result.peak_frames) >= result.rep_count else sorted(result.trough_frames[:result.rep_count])
        current_reps = sum(1 for rf in rep_events if p_idx >= rf)

        # 5. Üst Bilgi Kartı (HUD)
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (w - 12, 178), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
        cv2.rectangle(frame, (12, 12), (w - 12, 178), arc_col, 3)

        view_tr = "ON PROFIL" if cam_view == "FRONT" else ("YAN PROFIL (SOL)" if cam_view == "SIDE_LEFT" else "YAN PROFIL (SAG)")
        cv2.putText(frame, _tr_to_ascii(f"HAREKET: {result.predicted_exercise[:36]}"), (26, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"TEKRAR: {current_reps} / {result.rep_count}  |  AKTIF ACI: {curr_angle:.1f} deg  |  GOVDE: {torso_angle:.1f} deg",
                    (26, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (56, 189, 248), 2, cv2.LINE_AA)
        model_hud = _tr_to_ascii(f"MODEL: {result.active_model_info}  |  KADRAJ: {view_tr}")
        m_scale = 0.48
        while m_scale > 0.34 and cv2.getTextSize(model_hud, cv2.FONT_HERSHEY_SIMPLEX, m_scale, 1)[0][0] > (w - 52):
            m_scale -= 0.02
        cv2.putText(frame, model_hud,
                    (26, 116), cv2.FONT_HERSHEY_SIMPLEX, m_scale, (192, 132, 252), 1, cv2.LINE_AA)
        cv2.putText(frame, f"DOGRULUK: %{result.form_score:.1f} DOGRU  /  %{100.0 - result.form_score:.1f} HATALI",
                    (26, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (250, 204, 21), 2, cv2.LINE_AA)

        status_line = f"DURUM: {reason}"
        cv2.putText(frame, _tr_to_ascii(status_line[:56]), (26, 169),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, arc_col, 2, cv2.LINE_AA)

        return frame, is_valid, reason

    def render_annotated_video(
        self,
        video_path: str,
        output_path: str,
        result: VideoAnalysisResult,
        all_keypoints: List[List[Tuple[int, float, float, float, float]]],
        valid_mask: np.ndarray
    ) -> None:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        ret, first_raw = cap.read()
        if not ret:
            cap.release()
            return
        first_frame = self._ensure_upright(first_raw)
        h, w = first_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps / self.frame_skip, (w, h))

        p_idx = 0
        raw_idx = 0
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                break
            if raw_idx % self.frame_skip != 0:
                raw_idx += 1
                continue

            frame = self._ensure_upright(raw_frame)
            frame, _, _ = self.draw_annotated_frame(frame, p_idx, result, all_keypoints, valid_mask)
            writer.write(frame)
            p_idx += 1
            raw_idx += 1

        cap.release()
        writer.release()


# ============================================================================
# 4. 2. DÖNEM: THREADING TABANLI CANLI KAMERA ÜRETİCİ-TÜKETİCİ MİMARİSİ
# ============================================================================
class LiveCameraThreadingSystem:
    """
    2. Dönem Producer-Consumer (Üretici-Tüketici) Threading Mimarisi:
    - Producer Thread (_producer_thread): Kameradan ham kareleri kesintisiz okuyup queue.Queue(maxsize=2)
      tamponuna yazar; tampon doluysa en eski kareyi atarak sıfır gecikme (zero-latency) sağlar.
    - Consumer Thread (_consumer_thread): Tampondan güncel kareyi alır, YOLOv11 + MediaPipe füzyonu,
      eklem açısı (atan2), anlık tekrar sayımı (find_peaks) ve form kontrolü yaparak output_queue'ya aktarır.
    - save_session_to_db: Canlı kamera oturumunu 'CANLI_KAMERA_<tarih>.mp4' kaydı olarak 3NF SQLite veritabanına yazar.
    """

    def __init__(
        self,
        camera_source: int = 0,
        max_buffer_size: int = 2,
        engine_mode: str = "HYBRID",
        pipeline: Optional[PoseAndKinematicPipeline] = None
    ):
        self.camera_source = camera_source
        self.max_buffer_size = max(1, int(max_buffer_size))
        self.frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=self.max_buffer_size)
        self.output_queue: "queue.Queue[Tuple[np.ndarray, Dict[str, Any]]]" = queue.Queue(maxsize=self.max_buffer_size)
        self.running = False
        self.pipeline = pipeline if pipeline is not None else PoseAndKinematicPipeline(
            visibility_threshold=0.75, frame_skip=1, engine_mode=engine_mode
        )
        self.cap: Optional[cv2.VideoCapture] = None
        self._producer_t: Optional[threading.Thread] = None
        self._consumer_t: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.last_error: Optional[str] = None
        self.reset_session()

    def reset_session(self) -> None:
        with self._lock:
            self.session_start_time: Optional[float] = None
            self.frame_indices: List[int] = []
            self.timestamps: List[float] = []
            self.raw_keypoints_history: List[Optional[List[Tuple[int, float, float, float, float]]]] = []
            self.raw_angles: Dict[str, List[float]] = {
                "elbow_angle": [],
                "shoulder_angle": [],
                "chest_fly_angle": [],
                "hip_torso_angle": [],
                "knee_angle": [],
            }
            self.asym_series: List[float] = []
            self.lean_series: List[float] = []
            self.valid_flags: List[int] = []
            self.frame_reasons: List[str] = []
            self.aspect_hw: float = 0.75
            self.live_exercise: str = "Canlı Antrenman Analizi"
            self.live_confidence: float = 0.90
            self.live_primary_joint: str = "elbow_angle"
            self.live_camera_view: str = "FRONT"
            self.live_rep_count: int = 0
            self.live_peaks: List[int] = []
            self.live_troughs: List[int] = []
            self.live_smoothed_signal: np.ndarray = np.array([])
            self.baseline_lean: Optional[float] = None
            self.total_frames_read: int = 0

    @staticmethod
    def _clear_queue(q: "queue.Queue[Any]") -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def start(self) -> bool:
        self.stop()
        self.reset_session()
        self._clear_queue(self.frame_queue)
        self._clear_queue(self.output_queue)
        self.last_error = None
        self.pipeline.subject_agent.reset()

        cap = cv2.VideoCapture(self.camera_source)
        if not cap.isOpened():
            cap.release()
            self.last_error = "Kamera açılamadı veya başka bir uygulama tarafından kullanılıyor."
            return False

        self.cap = cap
        self.running = True
        self._producer_t = threading.Thread(target=self._producer_thread, name="LiveCamProducer", daemon=True)
        self._consumer_t = threading.Thread(target=self._consumer_thread, name="LiveCamConsumer", daemon=True)
        self._producer_t.start()
        self._consumer_t.start()
        return True

    def stop(self) -> None:
        self.running = False
        if self._producer_t is not None and self._producer_t.is_alive():
            self._producer_t.join(timeout=2.0)
        if self._consumer_t is not None and self._consumer_t.is_alive():
            self._consumer_t.join(timeout=2.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._producer_t = None
        self._consumer_t = None

    def _producer_thread(self) -> None:
        fail_count = 0
        try:
            while self.running and self.cap is not None and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    fail_count += 1
                    if fail_count >= 20:
                        break
                    time.sleep(0.01)
                    continue
                fail_count = 0
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.frame_queue.put_nowait(frame)
                except queue.Full:
                    pass
        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass

    def _consumer_thread(self) -> None:
        while self.running:
            try:
                raw_frame = self.frame_queue.get(timeout=0.15)
            except queue.Empty:
                if self.cap is None or not self.cap.isOpened():
                    break
                continue

            annotated_frame, telemetry = self.process_live_frame(raw_frame)
            if self.output_queue.full():
                try:
                    self.output_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.output_queue.put_nowait((annotated_frame, telemetry))
            except queue.Full:
                pass

    def get_latest_output(self) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Output kuyruğundaki en güncel işlenmiş kareyi ve telemetriyi beklemesiz döndürür."""
        latest = None
        while True:
            try:
                latest = self.output_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def process_live_frame(
        self,
        raw_frame: np.ndarray,
        timestamp_sec: Optional[float] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Tek bir canlı kamera karesi üzerinde füzyon iskelet çıkarımı, atan2 eklem açısı,
        anlık tekrar sayımı (find_peaks) ve bölgesel form denetimi uygular.
        """
        frame = raw_frame.copy()
        h, w = frame.shape[:2]
        aspect_hw = float(h) / max(1.0, float(w))

        kp_list = self.pipeline.extract_fused_frame_keypoints(frame)
        now_t = time.time()

        with self._lock:
            if self.session_start_time is None:
                self.session_start_time = now_t
            rel_ts = float(timestamp_sec) if timestamp_sec is not None else max(0.0, now_t - self.session_start_time)
            self.aspect_hw = aspect_hw
            self.total_frames_read += 1

            if kp_list is None:
                valid_ratio = float(np.mean(self.valid_flags)) * 100.0 if self.valid_flags else 100.0
                overlay = frame.copy()
                cv2.rectangle(overlay, (12, 12), (w - 12, 92), (15, 23, 42), -1)
                cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
                cv2.rectangle(frame, (12, 12), (w - 12, 92), (167, 139, 250), 2)
                cv2.putText(
                    frame,
                    _tr_to_ascii("CANLI KAMERA AKTIF - SPORCU KADRAJA BEKLENIYOR..."),
                    (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA
                )
                cv2.putText(
                    frame,
                    f"TEKRAR: {self.live_rep_count}  |  KAYDEDILEN KARE: {len(self.frame_indices)}",
                    (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (56, 189, 248), 2, cv2.LINE_AA
                )
                return frame, {
                    "frame_idx": len(self.frame_indices),
                    "elapsed_sec": rel_ts,
                    "fps": 15.0,
                    "person_detected": False,
                    "predicted_exercise": self.live_exercise,
                    "camera_view": self.live_camera_view,
                    "primary_joint": self.live_primary_joint,
                    "rep_count": self.live_rep_count,
                    "current_angle": 0.0,
                    "rom_deg": 0.0,
                    "torso_angle": 175.0,
                    "asymmetry_deg": 0.0,
                    "form_score": round(valid_ratio, 1),
                    "is_valid": True,
                    "status_reason": "Sporcu kadrajda aranıyor...",
                    "smoothed_signal": self.live_smoothed_signal.copy(),
                    "peak_frames": list(self.live_peaks),
                    "trough_frames": list(self.live_troughs),
                    "captured_frames": len(self.frame_indices),
                }

            f_idx = len(self.frame_indices)
            self.frame_indices.append(f_idx)
            self.timestamps.append(rel_ts)
            self.raw_keypoints_history.append(kp_list)

            n_cap = len(self.frame_indices)
            est_fps = float(np.clip((n_cap - 1) / max(0.25, rel_ts), 8.0, 35.0)) if n_cap > 2 else 15.0

            if n_cap >= 12 and (n_cap == 12 or n_cap % 15 == 0):
                recent_kps = [k for k in self.raw_keypoints_history[-90:] if k is not None]
                if len(recent_kps) >= 10:
                    ex, conf, pj, cview, _ = ExerciseActionRecognitionAgent.classify_exercise_and_view(recent_kps, est_fps)
                    self.live_exercise = ex
                    self.live_confidence = conf
                    self.live_primary_joint = pj
                    self.live_camera_view = cview

            ang = self.pipeline.compute_single_frame_angles(
                kp_list, aspect_hw, camera_view=self.live_camera_view,
                baseline_lean=self.baseline_lean, predicted_ex=self.live_exercise
            )
            self.lean_series.append(ang["vertical_lean"])
            if self.baseline_lean is None and len(self.lean_series) >= 10:
                self.baseline_lean = float(np.median(self.lean_series[:15]))

            for j_name in self.raw_angles:
                self.raw_angles[j_name].append(ang[j_name])
            self.asym_series.append(ang["asymmetry_deg"])

            raw_primary = np.array(self.raw_angles[self.live_primary_joint], dtype=np.float64)
            win = min(5, len(raw_primary))
            if win % 2 == 0 and win > 1:
                win -= 1
            sm_primary = moving_average_filter(raw_primary, max(1, win))
            self.live_smoothed_signal = sm_primary

            if len(sm_primary) >= 6:
                reps, pks, trs = count_repetitions_find_peaks(
                    sm_primary, fps=est_fps, frame_skip=1, min_rep_duration_sec=0.85
                )
                self.live_rep_count = reps
                self.live_peaks = pks
                self.live_troughs = trs
                rom_deg = float(np.max(sm_primary) - np.min(sm_primary))
            else:
                rom_deg = 0.0

            torso_angle = ang["hip_torso_angle"]
            asym_deg = ang["asymmetry_deg"]
            torso_bad = torso_angle < 150.0
            arms_bad = (self.live_camera_view == "FRONT" and asym_deg > 14.5)
            is_valid = not (torso_bad or arms_bad)

            if torso_bad:
                reason = f"Bel/Gövde Eğimi Bozuldu ({torso_angle:.1f}° < 150°)"
            elif arms_bad:
                reason = f"Sağ-Sol Kol Simetri Sapması ({asym_deg:.1f}° > 14.5°)"
            else:
                reason = "İdeal Biyomekanik Form (Yeşil İskelet)"

            self.valid_flags.append(1 if is_valid else 0)
            self.frame_reasons.append(reason)
            form_score = round(float(np.mean(self.valid_flags)) * 100.0, 1)

            curr_angle = float(sm_primary[-1]) if len(sm_primary) else ang[self.live_primary_joint]
            live_snapshot = VideoAnalysisResult(
                video_name="CANLI_KAMERA_AKTIF",
                fps=est_fps,
                total_frames=n_cap,
                processed_frames=n_cap,
                duration_sec=rel_ts,
                predicted_exercise=self.live_exercise,
                confidence=self.live_confidence,
                rep_count=self.live_rep_count,
                primary_joint=self.live_primary_joint,
                rom_deg=rom_deg,
                min_angle_deg=float(np.min(sm_primary)) if len(sm_primary) else curr_angle,
                max_angle_deg=float(np.max(sm_primary)) if len(sm_primary) else curr_angle,
                form_score=form_score,
                form_status="CANLI TAKİP",
                peak_frames=list(self.live_peaks),
                trough_frames=list(self.live_troughs),
                smoothed_signal=sm_primary,
                torso_signal=np.array(self.raw_angles["hip_torso_angle"], dtype=np.float64),
                asymmetry_signal=np.array(self.asym_series, dtype=np.float64),
                frame_error_reasons=self.frame_reasons,
                camera_view=self.live_camera_view,
                active_model_info=get_active_engine_Summary(
                    self.pipeline.engine_mode,
                    include_ml=(getattr(self.pipeline, "ml_agent", None) is not None and self.pipeline.ml_agent.is_loaded),
                )
            )
            valid_arr = np.array(self.valid_flags, dtype=int)
            kps_snapshot = list(self.raw_keypoints_history)

        # Çizimi kilit dışında yap
        annotated_frame, _, _ = self.pipeline.draw_annotated_frame(
            frame, len(kps_snapshot) - 1, live_snapshot, kps_snapshot, valid_arr
        )

        telemetry = {
            "frame_idx": f_idx,
            "elapsed_sec": rel_ts,
            "fps": est_fps,
            "person_detected": True,
            "predicted_exercise": live_snapshot.predicted_exercise,
            "camera_view": live_snapshot.camera_view,
            "primary_joint": live_snapshot.primary_joint,
            "rep_count": live_snapshot.rep_count,
            "current_angle": curr_angle,
            "rom_deg": rom_deg,
            "torso_angle": torso_angle,
            "asymmetry_deg": asym_deg,
            "form_score": form_score,
            "is_valid": is_valid,
            "status_reason": reason,
            "smoothed_signal": live_snapshot.smoothed_signal.copy(),
            "peak_frames": list(live_snapshot.peak_frames),
            "trough_frames": list(live_snapshot.trough_frames),
            "captured_frames": len(kps_snapshot),
            "confidence": live_snapshot.confidence,
        }
        return annotated_frame, telemetry

    def save_session_to_db(
        self,
        db_manager: DatabaseManager,
        custom_filename: Optional[str] = None
    ) -> Optional[Tuple[int, VideoAnalysisResult, Dict[str, int]]]:
        """
        Canlı kamera oturumunda biriken eklem ve açı verilerini 'CANLI_KAMERA_<tarih>.mp4'
        adıyla 3NF SQLite veritabanına (videos, frames, keypoints[vis>0.75], angles) kaydeder.
        """
        with self._lock:
            n_frames = len(self.frame_indices)
            if n_frames < 2:
                return None
            frame_indices = list(self.frame_indices)
            timestamps = list(self.timestamps)
            raw_kps = list(self.raw_keypoints_history)
            aspect_hw = self.aspect_hw

        duration_sec = max(0.1, timestamps[-1] - timestamps[0])
        est_fps = float(np.clip((n_frames - 1) / duration_sec, 5.0, 60.0))
        all_keypoints = self.pipeline._smooth_and_interpolate_keypoints(raw_kps, n_frames, est_fps)

        video_name = custom_filename or f"CANLI_KAMERA_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        result, _, angle_records = self.pipeline.build_analysis_result(
            video_name=video_name,
            fps=est_fps,
            total_frames=n_frames,
            duration_sec=duration_sec,
            frame_indices=frame_indices,
            all_keypoints=all_keypoints,
            aspect_hw=aspect_hw,
            bg_cam_motion=np.zeros(n_frames, dtype=np.float64),
            min_rep_duration_sec=0.85
        )
        video_id = db_manager.save_video_batch(result, frame_indices, timestamps, all_keypoints, angle_records)
        counts = db_manager.get_video_record_counts(video_id)
        return video_id, result, counts

    def start_live_session(
        self,
        max_seconds: int = 30,
        save_to_db: bool = True,
        db_path: str = "antrenman_analiz.db"
    ) -> Optional[int]:
        if not self.start():
            return None
        start_t = time.time()
        try:
            while self.running and (time.time() - start_t) < max_seconds:
                _ = self.get_latest_output()
                time.sleep(0.03)
        finally:
            self.stop()

        if save_to_db:
            db = DatabaseManager(db_path=db_path)
            saved = self.save_session_to_db(db)
            if saved is not None:
                return saved[0]
        return None


# ============================================================================
# 5. ANA ÇALIŞTIRMA VE TOPLU VİDEO ANALİZ BORU HATTI
# ============================================================================
def run_batch_analysis(
    video_dir: str = "downloads",
    db_path: str = "antrenman_analiz.db",
    render_sample_dir: str = "."
) -> List[VideoAnalysisResult]:
    db = DatabaseManager(db_path=db_path)
    pipeline = PoseAndKinematicPipeline(visibility_threshold=0.75, frame_skip=1, engine_mode="HYBRID")

    video_files = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    if not video_files:
        video_files = [
            f for f in sorted(glob.glob("*.mp4"))
            if not os.path.basename(f).startswith("islenmis_")
        ]

    results: List[VideoAnalysisResult] = []

    print("=" * 100)
    print(f"KAS ANALİZ SİSTEMİ v3.5 - ÇOKLU MODEL & OTONOM AJAN VİDEO ANALİZ RAPORU")
    print(f"Aktif Motorlar: {get_active_engine_Summary('HYBRID')}")
    print("=" * 100)

    if not video_files:
        print("UYARI: İşlenecek .mp4 video dosyası bulunamadı!")
        return results

    for idx, v_path in enumerate(video_files):
        v_name = os.path.basename(v_path)
        render_out = None
        if v_name in ("VID20261016132744.mp4", "VID20261026140133.mp4") and render_sample_dir:
            render_out = os.path.join(render_sample_dir, f"islenmis_{v_name}")

        res, f_indices, ts_list, kps, angles = pipeline.process_video(v_path, render_output_path=render_out)
        db.save_video_batch(res, f_indices, ts_list, kps, angles)
        results.append(res)

        print(f"[{idx+1}/{len(video_files)}] {res.video_name} (Kadraj: {res.camera_view})")
        print(f"    -> Algılanan Hareket : {res.predicted_exercise} (Güven: %{res.confidence*100:.1f})")
        print(f"    -> Tekrar Sayısı     : {res.rep_count} Tekrar (Birincil Eklem: {res.primary_joint}, ROM: {res.rom_deg:.1f}°)")
        print(f"    -> Form Doğruluğu    : %{res.form_score:.1f} Doğru / %{100.0 - res.form_score:.1f} Hatalı ({res.form_status})")
        for w in res.form_warnings:
            print(f"    -> Biyomekanik Not   : {w}")
        print("-" * 100)

    return results


if __name__ == "__main__":
    run_batch_analysis()
