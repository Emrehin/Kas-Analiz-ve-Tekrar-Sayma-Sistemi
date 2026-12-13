#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 1 (Madde 5): 24 salon videosu için teknik meta veri tablosunu üretir
ve manuel etiketleme (katılımcı kodu, elle belirlenen egzersiz/kadraj, yük, bilerek hata)
sütunlarını kullanıcı doldurması için şablon olarak ekler.
Çıktı: experiments/asama1/gym_videos_meta.csv
"""

import argparse
import csv
import os
import sqlite3
import sys

import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_gym_meta(db_path: str, downloads_dir: str, out_csv: str) -> None:
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Veritabanı bulunamadı: {db_path}")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT video_id, filename, fps, total_frames, duration_sec "
        "FROM videos ORDER BY video_id ASC"
    )
    rows = cur.fetchall()
    conn.close()

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = [
        "video_id",
        "dosya_adi",
        "katilimci_kodu",
        "genislik_px",
        "yukseklik_px",
        "cozunurluk",
        "en_boy_orani_h_w",
        "dikey_yatay",
        "fps",
        "kare_sayisi",
        "sure_sn",
        "elle_belirlenen_egzersiz",
        "elle_belirlenen_kadraj",
        "kullanilan_yuk",
        "bilerek_hatali_mi",
    ]

    out_rows = []
    for vid_id, filename, db_fps, db_frames, db_dur in rows:
        video_path = os.path.join(downloads_dir, filename)
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video dosyası bulunamadı: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Video açılamadı: {video_path}")
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or db_fps or 30.0)
        cap_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or db_frames or 0))
        cap.release()

        aspect_hw = round(height / width, 4) if width > 0 else 0.0
        orientation = "dikey" if height > width else "yatay"
        dur_sec = round(cap_frames / cap_fps, 2) if cap_fps > 0 else round(float(db_dur or 0.0), 2)

        out_rows.append(
            {
                "video_id": int(vid_id),
                "dosya_adi": filename,
                "katilimci_kodu": "",
                "genislik_px": width,
                "yukseklik_px": height,
                "cozunurluk": f"{width}x{height}",
                "en_boy_orani_h_w": aspect_hw,
                "dikey_yatay": orientation,
                "fps": round(cap_fps, 2),
                "kare_sayisi": cap_frames,
                "sure_sn": dur_sec,
                "elle_belirlenen_egzersiz": "",
                "elle_belirlenen_kadraj": "",
                "kullanilan_yuk": "",
                "bilerek_hatali_mi": "",
            }
        )

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[OK] {len(out_rows)} salon videosu meta verisi yazildi -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="24 salon videosu meta veri tablosu üretici")
    parser.add_argument("--db-path", default=os.path.join(REPO_ROOT, "antrenman_analiz.db"))
    parser.add_argument("--downloads-dir", default=os.path.join(REPO_ROOT, "downloads"))
    parser.add_argument(
        "--out-csv",
        default=os.path.join(REPO_ROOT, "experiments", "asama1", "gym_videos_meta.csv"),
    )
    args = parser.parse_args()
    build_gym_meta(args.db_path, args.downloads_dir, args.out_csv)


if __name__ == "__main__":
    main()
