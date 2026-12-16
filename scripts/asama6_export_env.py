#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 6 (Madde 3): Aktif çalışma ortamındaki Python, CUDA, cuDNN, PyTorch,
MediaPipe, Ultralytics ve sabitlenmiş tüm paket sürümlerini CSV olarak dışa aktarır.
Çıktı: experiments/asama6/environment_versions.csv
"""

import argparse
import csv
import os
import platform
import sys

import cv2
import joblib
import lightgbm
import matplotlib
import mediapipe
import numpy
import PIL
import scipy
import sklearn
import torch
import torchvision
import ultralytics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export_environment_csv(out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-Only"
    rows = [
        ("os", platform.platform(), "İşletim sistemi"),
        ("python", sys.version.split()[0], "Python yorumlayıcı sürümü"),
        ("cuda_runtime", str(torch.version.cuda or "none"), "PyTorch CUDA derleme sürümü"),
        ("cudnn", str(torch.backends.cudnn.version() or "none"), "cuDNN sürümü"),
        ("gpu_device", gpu_name, "Kullanılan GPU aygıtı"),
        ("torch", torch.__version__, "Derin öğrenme çatısı"),
        ("torchvision", torchvision.__version__, "Görüntü yardımcı paketi"),
        ("ultralytics", ultralytics.__version__, "YOLOv11-Pose Katman 1 motoru"),
        ("mediapipe", mediapipe.__version__, "BlazePose PoseLandmarker Katman 1 motoru"),
        ("opencv-python", cv2.__version__, "Video I/O, DCT ve çizim"),
        ("numpy", numpy.__version__, "Sayısal dizi ve lineer cebir"),
        ("scipy", scipy.__version__, "Sinyal işleme (find_peaks)"),
        ("scikit-learn", sklearn.__version__, "StratifiedGroupKFold & RandomForest"),
        ("lightgbm", lightgbm.__version__, "LightGBM baseline"),
        ("matplotlib", matplotlib.__version__, "600 DPI PNG + PDF grafik üretimi"),
        ("pillow", PIL.__version__, "Görsel doğrulama ve ICO/PNG işleme"),
        ("joblib", joblib.__version__, "Paralel yardımcı araçlar"),
    ]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["component", "version", "notes"])
        w.writerows(rows)
    print(f"[OK] Ortam surum tablosu yazildi -> {out_csv} ({len(rows)} satir)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama 6 ortam sürümleri CSV üreticisi")
    parser.add_argument(
        "--out-csv",
        default=os.path.join(REPO_ROOT, "experiments", "asama6", "environment_versions.csv"),
    )
    args = parser.parse_args()
    export_environment_csv(args.out_csv)


if __name__ == "__main__":
    main()
