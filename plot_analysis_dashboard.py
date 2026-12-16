import argparse
import os
import sqlite3
import math
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.signal import find_peaks

try:
    from kas_analiz_sistemi import count_repetitions_find_peaks
except Exception:
    count_repetitions_find_peaks = None


def _short_exercise_title(ex_name: str) -> str:
    """Alt grafik başlıklarında kelime kesilmesini önleyen okunaklı egzersiz etiketi döndürür."""
    low = (ex_name or "").lower()
    if "pec deck" in low or "chest fly" in low:
        return "Pec Deck / Chest Fly (Göğüs Açış)"
    if "flat" in low or "düz sehpa" in low:
        return "Flat Bench Press (Düz Sehpa)"
    if "incline" in low or "chest press" in low:
        return "Incline Chest Press (Üst Göğüs)"
    if "shoulder press" in low:
        return "Seated Shoulder Press (Omuz İtiş)"
    if "pulldown" in low or "sırt çekiş" in low:
        return "Lat Pulldown (Sırt Çekiş)"
    if "row" in low or "kürek" in low:
        return "Seated / T-Bar Row (Sırt Kürek)"
    if "bicep" in low or "curl" in low:
        return "Bicep / Hammer Curl (Ön Kol)"
    if "triceps" in low or "pushdown" in low or "dip" in low:
        return "Triceps Pushdown & Dip (Arka Kol)"
    return (ex_name or "").strip()


def _draw_bad_intervals(ax, ts: np.ndarray, valid_a: np.ndarray) -> None:
    """Bitişik hatalı form bloklarını (valid_a == 0) ayrı ayrı kırmızı bant olarak çizer."""
    bad = (valid_a == 0)
    if not np.any(bad):
        return
    n = len(bad)
    labeled = False
    i = 0
    while i < n:
        if bad[i]:
            j = i
            while j + 1 < n and bad[j + 1]:
                j += 1
            t0 = float(ts[i])
            t1 = float(ts[j]) if j > i else float(ts[i]) + (0.04 if len(ts) < 2 else float(np.median(np.diff(ts))))
            ax.axvspan(
                t0, t1, color="#FEE2E2", alpha=0.80,
                label="Form Bozulmasi (Kirmizi)" if not labeled else None
            )
            labeled = True
            i = j + 1
        else:
            i += 1


def generate_analysis_dashboard(
    db_path: str = "antrenman_analiz.db",
    output_path: str = "spor_algilama_zaman_serisi_analizi.png",
    dpi: int = 600,
    save_pdf: bool = True,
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
        fig = Figure(figsize=(8, 4), dpi=dpi)
        fig.patch.set_facecolor("#F8FAFC")
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5, 0.5,
            "Veritabanında henüz analiz edilmiş video kaydı bulunmamaktadır.",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#334155"
        )
        FigureCanvasAgg(fig)
        fig.savefig(output_path, dpi=dpi)
        if save_pdf:
            fig.savefig(os.path.splitext(output_path)[0] + ".pdf")
        conn.close()
        return os.path.abspath(output_path)

    cols = 3 if n_vids > 8 else 2
    rows_grid = max(4, math.ceil((n_vids + 1) / cols))

    fig = Figure(figsize=(6.2 * cols, 3.6 * rows_grid), dpi=dpi)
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

            if count_repetitions_find_peaks is not None:
                _, peaks, troughs = count_repetitions_find_peaks(
                    sm_a, fps=fps, frame_skip=1, min_rep_duration_sec=1.10
                )
            else:
                min_dist = max(4, int(max(1.0, fps) * 1.10))
                prom = max(11.5, min(28.0, float(np.percentile(sm_a, 95) - np.percentile(sm_a, 5)) * 0.28)) if len(sm_a) > 5 else 15.0
                peaks, _ = find_peaks(sm_a, distance=min_dist, prominence=prom)
                troughs, _ = find_peaks(-sm_a, distance=min_dist, prominence=prom)

            color = palette.get(p_joint, "#1E40AF")
            ax.plot(ts, raw_a, color=color, alpha=0.25, linewidth=1.1, label="Ham Aci (atan2)")
            ax.plot(ts, sm_a, color=color, linewidth=2.2, label=f"Moving Avg ({p_joint})")

            if len(peaks) > 0:
                ax.scatter(ts[peaks], sm_a[peaks], color="#DC2626", s=45, zorder=5, label=f"Tepe ({len(peaks)})")
            if len(troughs) > 0:
                ax.scatter(ts[troughs], sm_a[troughs], color="#D97706", marker="^", s=45, zorder=5, label=f"Cukur ({len(troughs)})")

            _draw_bad_intervals(ax, ts, valid_a)

            y_min = float(min(np.min(raw_a), np.min(sm_a)))
            y_max = float(max(np.max(raw_a), np.max(sm_a)))
            y_rng = max(10.0, y_max - y_min)
            ax.set_ylim(y_min - 0.06 * y_rng, y_max + 0.28 * y_rng)
            ax.legend(
                loc="upper right", ncol=2, fontsize=6.7,
                framealpha=0.92, columnspacing=0.8, handletextpad=0.4
            )

        ax.set_title(
            f"{fname} | {_short_exercise_title(ex_name or '')}\nTekrar: {reps} Rep | ROM: {rom:.1f}° | Form: %{f_score:.1f}",
            fontsize=8.6, fontweight="bold", color="#0F172A", pad=6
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
        "3NF SQLITE VERİTABANI VE ÇOKLU MODEL ÖZETİ (v6.3)\n"
        "────────────────────────────────────────────────────\n"
        "• Katman 1 : YOLOv11s-Pose + MediaPipe PoseLandmarker\n"
        "• Katman 2 : PyTorch (22 Sınıf Egzersiz + Form MLP)\n"
        "• Modüller : Sporcu Seçici + Füzyon + Tanıma + Form\n"
        f"• İşlenen Video Sayısı: {n_vids} Video ({tot_frames_db:,} Kare)\n"
        f"• Veritabanı Boyutu   : {db_size_mb:.2f} MB\n"
        "• 3NF Tablo Kayıtları:\n"
        f"   - videos    : {n_vids} video özeti (Kural Tabanlı Modül 3)\n"
        f"   - frames    : {tot_frames_db:,} zaman damgalı video karesi\n"
        f"   - keypoints : {tot_kps_db:,} adet 3B eklem (vis > 0.75)\n"
        f"   - angles    : {tot_angles_db:,} adet trigonometrik açı\n"
        "• Bölgesel Form Analizi (FRONT / REAR / SIDE):\n"
        "   - Doğru uzuvlar: Parlak Yeşil İskelet + Açı Yayı\n"
        "   - Hatalı uzuvlar: Bölgesel Kırmızı (Bel/T-Press/\n"
        "     Köprüleme/Yarım Tekrar/Gövde Salınımı)"
    )
    ax_sum.text(
        0.02, 0.96, summary_text,
        transform=ax_sum.transAxes,
        fontsize=8.3,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=1.5),
        family="DejaVu Sans Mono",
        color="#1E293B"
    )

    fig.suptitle(
        "Bilgisayarlı Görü ve Zaman Serisi Analizi ile Antrenman Form Analizi ve Tekrar Sayma Sistemi (v6.3)\n"
        "(YOLOv11s-Pose + MediaPipe PoseLandmarker + Katman 2 PyTorch Füzyonu ve scipy.signal.find_peaks Çıktıları)",
        fontsize=12.8, fontweight="bold", color="#0F172A", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    if save_pdf:
        fig.savefig(os.path.splitext(output_path)[0] + ".pdf")
    conn.close()
    return os.path.abspath(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="24 videoluk zaman serisi dashboard üreticisi")
    parser.add_argument("--db-path", default="antrenman_analiz.db")
    parser.add_argument("--output-path", default="spor_algilama_zaman_serisi_analizi.png")
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    out_file = generate_analysis_dashboard(
        db_path=args.db_path,
        output_path=args.output_path,
        dpi=args.dpi,
        save_pdf=not args.no_pdf,
    )
    print(f"Saved dashboard to {out_file}")
