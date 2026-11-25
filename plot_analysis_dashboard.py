import os
import sqlite3
import math
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.signal import find_peaks


def generate_analysis_dashboard(
    db_path: str = "antrenman_analiz.db",
    output_path: str = "spor_algilama_zaman_serisi_analizi.png"
) -> str:
    """
    3NF SQLite veritabanındaki tüm videoların zaman serisi açı grafikleri, tepe/çukur
    noktaları (find_peaks) ve veritabanı özet kartını yüksek çözünürlüklü PNG dashboard
    olarak üretir. Tkinter arayüzü içerisinden de güvenle çağrılabilir.
    """
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    counts = {}
    for tbl in ["videos", "frames", "keypoints", "angles"]:
        cur.execute(f"SELECT COUNT(*) FROM {tbl}")
        counts[tbl] = int(cur.fetchone()[0])

    cur.execute("""
        SELECT video_id, filename, fps, predicted_exercise, confidence, rep_count, primary_joint, rom_deg, form_score, form_status
        FROM videos ORDER BY filename
    """)
    videos = cur.fetchall()
    n_vids = len(videos)

    db_size_mb = (os.path.getsize(db_path) / (1024.0 * 1024.0)) if os.path.exists(db_path) else 0.0

    if n_vids == 0:
        fig = Figure(figsize=(8, 4), dpi=150)
        fig.patch.set_facecolor("#F8FAFC")
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            "Veritabanında henüz analiz edilmiş video kaydı bulunmamaktadır.",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#334155"
        )
        FigureCanvasAgg(fig)
        fig.savefig(output_path, dpi=150)
        conn.close()
        return os.path.abspath(output_path)

    cols = 3 if n_vids > 8 else 2
    rows_grid = max(4, math.ceil((n_vids + 1) / cols))

    fig = Figure(figsize=(6.2 * cols, 3.6 * rows_grid), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")
    FigureCanvasAgg(fig)

    axes = []
    for i in range(rows_grid * cols):
        axes.append(fig.add_subplot(rows_grid, cols, i + 1))

    palette = {
        "chest_fly_angle": "#2563EB",
        "elbow_angle": "#059669",
        "shoulder_angle": "#7C3AED",
        "knee_angle": "#D97706",
    }

    for idx, v in enumerate(videos):
        vid_id, fname, fps, ex_name, conf, reps, p_joint, rom, f_score, f_status = v
        ax = axes[idx]
        ax.set_facecolor("#FFFFFF")
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")
            spine.set_linewidth(0.8)

        cur.execute("""
            SELECT f.timestamp_sec, a.raw_angle_deg, a.smoothed_angle_deg, a.is_valid_form
            FROM angles a
            JOIN frames f ON a.frame_id = f.frame_id
            WHERE f.video_id = ? AND a.joint_name = ?
            ORDER BY f.frame_index
        """, (vid_id, p_joint))
        rows = cur.fetchall()

        if rows:
            ts = np.array([r[0] for r in rows], dtype=np.float64)
            raw_a = np.array([r[1] for r in rows], dtype=np.float64)
            sm_a = np.array([r[2] for r in rows], dtype=np.float64)
            valid_a = np.array([r[3] for r in rows], dtype=int)

            min_dist = max(4, int(max(1.0, fps) * 1.10))
            prom = max(14.5, min(28.0, float(np.percentile(sm_a, 95) - np.percentile(sm_a, 5)) * 0.32)) if len(sm_a) > 5 else 15.0
            peaks, _ = find_peaks(sm_a, distance=min_dist, prominence=prom)
            troughs, _ = find_peaks(-sm_a, distance=min_dist, prominence=prom)

            color = palette.get(p_joint, "#1E40AF")
            ax.plot(ts, raw_a, color=color, alpha=0.25, linewidth=1.1, label="Ham Aci (atan2)")
            ax.plot(ts, sm_a, color=color, linewidth=2.2, label=f"Moving Avg ({p_joint})")

            if len(peaks) > 0:
                ax.scatter(ts[peaks], sm_a[peaks], color="#DC2626", s=45, zorder=5, label=f"Tepe ({len(peaks)})")
            if len(troughs) > 0:
                ax.scatter(ts[troughs], sm_a[troughs], color="#D97706", marker="^", s=45, zorder=5, label=f"Cukur ({len(troughs)})")

            if np.any(valid_a == 0):
                bad_ts = ts[valid_a == 0]
                ax.axvspan(bad_ts[0], bad_ts[-1], color="#FEE2E2", alpha=0.75, label="Form Bozulmasi (Kirmizi)")

            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

        ax.set_title(
            f"{fname} | {(ex_name or '')[:34]}\nTekrar: {reps} Rep | ROM: {rom:.1f}° | Form: %{f_score:.1f}",
            fontsize=9.5, fontweight="bold", color="#0F172A", pad=6
        )
        ax.set_xlabel("Zaman (sn)", fontsize=8.5, color="#334155")
        ax.set_ylabel("Aci (Derece °)", fontsize=8.5, color="#334155")
        ax.grid(True, linestyle="--", alpha=0.4)

    for extra_idx in range(n_vids, len(axes)):
        axes[extra_idx].axis("off")

    ax_sum = axes[n_vids]
    tot_frames_db = counts["frames"]
    tot_kps_db = counts["keypoints"]
    tot_angles_db = counts["angles"]

    summary_text = (
        "3NF SQLITE VERİTABANI VE ÇOKLU MODEL ÖZETİ (v3.5)\n"
        "────────────────────────────────────────────────────\n"
        "• Modeller: YOLOv11-Pose + MediaPipe PoseLandmarker\n"
        "• Ajanlar : Ana Sporcu Seçici + Sensör Füzyon + Hareket Tanıma\n"
        f"• İşlenen Video Sayısı: {n_vids} Antrenman Videosu ({tot_frames_db:,} Kare)\n"
        f"• Veritabanı Boyutu   : {db_size_mb:.2f} MB\n"
        "• 3NF Tablo Kayıtları:\n"
        f"   - videos    : {n_vids} video özeti ve hareket sınıflandırma\n"
        f"   - frames    : {tot_frames_db:,} zaman damgalı video karesi\n"
        f"   - keypoints : {tot_kps_db:,} adet 3B eklem (vis > 0.75)\n"
        f"   - angles    : {tot_angles_db:,} adet trigonometrik (atan2) açı\n"
        "• Bölgesel Form Analizi:\n"
        "   - Doğru uzuvlar: Parlak Yeşil İskelet + Açı Yayı (Arc)\n"
        "   - Hatalı uzuvlar: Bölgesel Kırmızı Uyarı (Bel < 150°)"
    )
    ax_sum.text(
        0.02, 0.96, summary_text,
        transform=ax_sum.transAxes,
        fontsize=8.6,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.5),
        family="DejaVu Sans Mono",
        color="#1E293B"
    )

    fig.suptitle(
        "Bilgisayarlı Görü ve Zaman Serisi Analizi ile Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi (v3.5)\n"
        "(YOLOv11-Pose + MediaPipe PoseLandmarker Çoklu Model Füzyonu ve scipy.signal.find_peaks Çıktıları)",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    conn.close()
    return os.path.abspath(output_path)


if __name__ == "__main__":
    out_file = generate_analysis_dashboard()
    print(f"Saved dashboard to {out_file}")
