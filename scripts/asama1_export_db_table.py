#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 1 (Madde 4): Depodaki 24 videoluk antrenman_analiz.db veritabanından
Bölüm 4 hacim istatistiklerini ve Bölüm 5 deneysel sonuç tablosunu deterministik
olarak yeniden üretir.
Çıktılar:
  - experiments/asama1/bolum5_db_tablo.csv
  - experiments/asama1/bolum5_db_tablo.md
  - experiments/asama1/db_stats_summary.csv
"""

import argparse
import csv
import os
import sqlite3
import sys

import cv2

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kas_analiz_sistemi import ExerciseActionRecognitionAgent


def export_db_table(db_path: str, downloads_dir: str, out_dir: str) -> None:
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Veritabanı bulunamadı: {db_path}")

    os.makedirs(out_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        SELECT v.video_id, v.filename, v.fps, v.total_frames, v.processed_frames,
               v.duration_sec, v.predicted_exercise, v.confidence, v.rep_count,
               v.primary_joint, v.rom_deg, v.form_score, v.form_status, v.warnings
        FROM videos v
        ORDER BY v.filename ASC
        """
    )
    video_rows = cur.fetchall()

    table_rows = []
    for idx, row in enumerate(video_rows, start=1):
        (
            vid_id,
            filename,
            fps,
            total_frames,
            processed_frames,
            duration_sec,
            pred_ex,
            confidence,
            rep_count,
            primary_joint,
            rom_deg,
            form_score,
            form_status,
            warnings,
        ) = row

        n_frames = cur.execute(
            "SELECT COUNT(*) FROM frames WHERE video_id = ?", (vid_id,)
        ).fetchone()[0]
        n_kps = cur.execute(
            "SELECT COUNT(*) FROM keypoints k JOIN frames f ON k.frame_id = f.frame_id WHERE f.video_id = ?",
            (vid_id,),
        ).fetchone()[0]
        n_angles = cur.execute(
            "SELECT COUNT(*) FROM angles a JOIN frames f ON a.frame_id = f.frame_id WHERE f.video_id = ?",
            (vid_id,),
        ).fetchone()[0]
        bad_frames = cur.execute(
            "SELECT COUNT(DISTINCT a.frame_id) FROM angles a JOIN frames f ON a.frame_id = f.frame_id "
            "WHERE f.video_id = ? AND a.is_valid_form = 0",
            (vid_id,),
        ).fetchone()[0]

        # Keypoint dizisinden kamera açısını (kadraj) deterministik olarak hesapla
        cur.execute(
            "SELECT frame_id, frame_index FROM frames WHERE video_id = ? ORDER BY frame_index ASC",
            (vid_id,),
        )
        f_rows = cur.fetchall()
        fid_to_pos = {int(fid): pos for pos, (fid, _) in enumerate(f_rows)}
        kp_seq = [[] for _ in range(len(f_rows))]
        cur.execute(
            "SELECT k.frame_id, k.landmark_id, k.x, k.y, k.z, k.visibility "
            "FROM keypoints k JOIN frames f ON k.frame_id = f.frame_id WHERE f.video_id = ?",
            (vid_id,),
        )
        for fid, lm_id, x, y, z, vis in cur.fetchall():
            pos = fid_to_pos.get(int(fid))
            if pos is not None:
                kp_seq[pos].append((int(lm_id), float(x), float(y), float(z), float(vis)))

        aspect_hw = 1.7778
        v_path = os.path.join(downloads_dir, filename)
        if os.path.isfile(v_path):
            cap = cv2.VideoCapture(v_path)
            if cap.isOpened():
                w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                if w > 0 and h > 0:
                    aspect_hw = float(h / w)
                cap.release()

        _, _, _, view_label, _ = ExerciseActionRecognitionAgent.classify_exercise_and_view(
            kp_seq, float(fps or 30.0), aspect_hw=aspect_hw
        )

        # DB'deki form_score her zaman frames/bad_frames ile tutarlı olsun
        valid_frames = max(0, int(n_frames) - int(bad_frames))
        bad_pct = round(100.0 * bad_frames / max(1, n_frames), 1)
        good_pct = round(float(form_score), 1)

        table_rows.append(
            {
                "sira": idx,
                "video_id": int(vid_id),
                "filename": filename,
                "kadraj": view_label,
                "algilanan_egzersiz_modul3": pred_ex,
                "primary_joint": primary_joint,
                "rep_count": int(rep_count),
                "rom_deg": round(float(rom_deg), 1),
                "frames_count": int(n_frames),
                "valid_frames": int(valid_frames),
                "bad_frames": int(bad_frames),
                "form_score_pct": good_pct,
                "bad_pct": bad_pct,
                "keypoints_count": int(n_kps),
                "angles_count": int(n_angles),
                "warnings": warnings or "",
            }
        )

    # DB genel özet istatistikleri
    tot_videos = cur.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    tot_frames = cur.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    tot_kps = cur.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0]
    tot_angles = cur.execute("SELECT COUNT(*) FROM angles").fetchone()[0]
    tot_bad_frames = sum(r["bad_frames"] for r in table_rows)
    db_size_mb = round(os.path.getsize(db_path) / (1024.0 * 1024.0), 2)
    conn.close()

    out_csv = os.path.join(out_dir, "bolum5_db_tablo.csv")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    summary_csv = os.path.join(out_dir, "db_stats_summary.csv")
    with open(summary_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "db_size_mb",
                "videos_count",
                "frames_count",
                "keypoints_count",
                "angles_count",
                "total_bad_form_frames",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "db_size_mb": db_size_mb,
                "videos_count": tot_videos,
                "frames_count": tot_frames,
                "keypoints_count": tot_kps,
                "angles_count": tot_angles,
                "total_bad_form_frames": tot_bad_frames,
            }
        )

    out_md = os.path.join(out_dir, "bolum5_db_tablo.md")
    lines = [
        "| # | Video Dosyası | Kadraj | Algılanan Egzersiz (Kural Tabanlı Modül 3 Çıktısı) | Eklem | Tekrar | ROM | Toplam Kare | Hatalı Kare | Doğruluk (%) ve Biyomekanik Durum |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in table_rows:
        if r["bad_frames"] == 0:
            status_txt = f"**%{r['form_score_pct']:.1f} Doğru** — İdeal Biyomekanik Form"
        else:
            warn_short = (r["warnings"] or "").split(":")[0].strip() or "Bölgesel Form Sapması"
            status_txt = (
                f"**%{r['form_score_pct']:.1f} Doğru / %{r['bad_pct']:.1f} Hatalı** — "
                f"{r['bad_frames']} kare ({warn_short})"
            )
        lines.append(
            f"| {r['sira']} | `{r['filename']}` | `{r['kadraj']}` | {r['algilanan_egzersiz_modul3']} | "
            f"`{r['primary_joint']}` | {r['rep_count']} | {r['rom_deg']:.1f}° | "
            f"{r['frames_count']} | {r['bad_frames']} | {status_txt} |"
        )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"[OK] DB ozet: videos={tot_videos}, frames={tot_frames}, keypoints={tot_kps}, "
        f"angles={tot_angles}, bad_frames={tot_bad_frames}, size={db_size_mb} MB"
    )
    print(f"[OK] Tablo yazildi -> {out_csv}, {out_md}, {summary_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bölüm 5 DB tablosu dışa aktarıcı")
    parser.add_argument("--db-path", default=os.path.join(REPO_ROOT, "antrenman_analiz.db"))
    parser.add_argument("--downloads-dir", default=os.path.join(REPO_ROOT, "downloads"))
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama1"))
    args = parser.parse_args()
    export_db_table(args.db_path, args.downloads_dir, args.out_dir)


if __name__ == "__main__":
    main()
