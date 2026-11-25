#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kas Analiz ve Tekrar Sayma Sistemi - Masaüstü Görsel Analiz Programı (GUI v3.5 - Profesyonel Bitirme Projesi Sürümü)
Hazırlayan: Emre Durak (Öğrenci No: 232511049)
Bölüm: Bilgisayar Mühendisliği, Kırşehir Ahi Evran Üniversitesi

Özellikler (v3.5):
- Çift Derin Öğrenme Modeli Füzyonu: YOLOv11-Pose (yolo11n-pose.pt) + MediaPipe PoseLandmarker (pose_landmarker_full.task)
- Arayüz üzerinden Model / Ajan Seçimi: Hibrit Füzyon (YOLOv11 + MediaPipe), Sadece YOLOv11-Pose veya Sadece MediaPipe
- 2. Dönem Threading Producer-Consumer Canlı Kamera Mimarisi (LiveCameraThreadingSystem):
  queue.Queue(maxsize=2) + threading.Thread ile sıfır gecikmeli kare akışı, anlık tekrar sayımı, açı ve
  canlı oturumu 'CANLI_KAMERA_<tarih>.mp4' kaydı olarak 3NF SQLite veritabanına kaydetme.
- 3NF SQLite Veritabanı Yönetim ve Denetim Penceresi (DB Browser):
  4 istatistik kartı, video kayıt tablosu, seçili videoya ait frames / keypoints (vis > 0.75) / angles (atan2)
  canlı tablo inceleme sekmeleri, CSV / schema_3nf.sql dışa aktarım ve Zaman Serisi Dashboard PNG üretimi.
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from kas_analiz_sistemi import (
    DatabaseManager,
    LiveCameraThreadingSystem,
    PoseAndKinematicPipeline,
    VideoAnalysisResult,
    get_active_engine_Summary,
)
from plot_analysis_dashboard import generate_analysis_dashboard

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


class DatabaseBrowserWindow(tk.Toplevel):
    """3NF SQLite Veritabanı Yönetim ve Denetim Penceresi (DB Browser)."""

    def __init__(self, parent_app: "KasAnalizMasaustuProgrami", db: DatabaseManager):
        super().__init__(parent_app.root)
        self.parent_app = parent_app
        self.db = db
        self.videos_cache: List[Dict[str, Any]] = []

        self.title("🗄️ 3NF SQLite Veritabanı Yönetim ve Denetim Penceresi (DB Browser) — antrenman_analiz.db")
        self.geometry("1280x820")
        self.minsize(1060, 700)
        self.configure(bg="#0F172A")

        self._configure_styles()
        self._build_ui()
        self.refresh_data()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "Dark.Treeview",
            background="#0B1120",
            foreground="#E2E8F0",
            fieldbackground="#0B1120",
            bordercolor="#334155",
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background="#1E293B",
            foreground="#38BDF8",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", "#0D9488")],
            foreground=[("selected", "#FFFFFF")],
        )
        style.map("Dark.Treeview.Heading", background=[("active", "#334155")])

        style.configure("Dark.TNotebook", background="#0F172A", borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background="#1E293B",
            foreground="#CBD5E1",
            padding=(14, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", "#0D9488")],
            foreground=[("selected", "#FFFFFF")],
        )

    def _build_ui(self) -> None:
        # Üst Başlık
        header = tk.Frame(self, bg="#1E293B", height=58)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="🗄️ 3NF SQLite Veritabanı Yönetim ve Denetim Merkezi (DB Browser)",
            font=("Segoe UI", 12, "bold"),
            fg="#F8FAFC",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=16)

        self.lbl_db_meta = tk.Label(
            header,
            text="Veritabanı yükleniyor...",
            font=("Segoe UI", 9, "bold"),
            fg="#2DD4BF",
            bg="#1E293B",
        )
        self.lbl_db_meta.pack(side=tk.RIGHT, padx=16)

        # 4 İstatistik Kartı
        cards_frame = tk.Frame(self, bg="#0F172A")
        cards_frame.pack(fill=tk.X, padx=16, pady=(12, 8))
        for col_i in range(4):
            cards_frame.columnconfigure(col_i, weight=1, uniform="stat_cards")

        card_specs = [
            ("videos", "🎬 videos Tablosu", "Analiz Edilmiş Video", "#38BDF8"),
            ("frames", "🎞️ frames Tablosu", "Zaman Damgalı Video Karesi", "#34D399"),
            ("keypoints", "🦴 keypoints (vis > 0.75)", "Yüksek Güvenli 3B Eklem", "#A78BFA"),
            ("angles", "📐 angles (atan2)", "Trigonometrik Açı + Boyut", "#FBBF24"),
        ]
        self.stat_value_labels: Dict[str, tk.Label] = {}
        self.stat_sub_labels: Dict[str, tk.Label] = {}

        for idx, (key, title_txt, sub_txt, accent) in enumerate(card_specs):
            card = tk.Frame(cards_frame, bg="#1E293B", highlightbackground=accent, highlightthickness=1, padx=12, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6))

            tk.Label(card, text=title_txt, font=("Segoe UI", 9, "bold"), fg=accent, bg="#1E293B").pack(anchor="w")
            val_lbl = tk.Label(card, text="0", font=("Segoe UI", 18, "bold"), fg="#F8FAFC", bg="#1E293B")
            val_lbl.pack(anchor="w", pady=(2, 1))
            sub_lbl = tk.Label(card, text=sub_txt, font=("Segoe UI", 8), fg="#94A3B8", bg="#1E293B")
            sub_lbl.pack(anchor="w")

            self.stat_value_labels[key] = val_lbl
            self.stat_sub_labels[key] = sub_lbl

        # Orta Bölüm: Ana Video Tablosu (ttk.Treeview)
        videos_box = tk.Frame(self, bg="#1E293B", bd=1, relief=tk.SOLID, padx=10, pady=8)
        videos_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 8))

        tk.Label(
            videos_box,
            text="📋 Kayıtlı Antrenman Videoları (3NF 'videos' Ana Tablosu — Alt tabloları canlı incelemek için bir satıra tıklayın):",
            font=("Segoe UI", 9, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
        ).pack(anchor="w", pady=(0, 6))

        tv_wrap = tk.Frame(videos_box, bg="#0B1120")
        tv_wrap.pack(fill=tk.BOTH, expand=True)

        vid_cols = (
            "ID", "Dosya Adı", "Algılanan Hareket", "Tekrar",
            "Birincil Eklem", "ROM (°)", "Form Puanı (%)", "Durum", "Tarih"
        )
        self.tree_videos = ttk.Treeview(
            tv_wrap, columns=vid_cols, show="headings", style="Dark.Treeview", height=7, selectmode="browse"
        )

        col_cfg = [
            ("ID", 46, "center"),
            ("Dosya Adı", 195, "w"),
            ("Algılanan Hareket", 250, "w"),
            ("Tekrar", 62, "center"),
            ("Birincil Eklem", 115, "center"),
            ("ROM (°)", 75, "center"),
            ("Form Puanı (%)", 100, "center"),
            ("Durum", 240, "w"),
            ("Tarih", 140, "center"),
        ]
        for col_name, col_w, col_anchor in col_cfg:
            self.tree_videos.heading(col_name, text=col_name)
            self.tree_videos.column(col_name, width=col_w, anchor=col_anchor, minwidth=45)

        self.tree_videos.tag_configure("odd", background="#0B1120")
        self.tree_videos.tag_configure("even", background="#111C33")

        vsb_vid = ttk.Scrollbar(tv_wrap, orient=tk.VERTICAL, command=self.tree_videos.yview)
        hsb_vid = ttk.Scrollbar(tv_wrap, orient=tk.HORIZONTAL, command=self.tree_videos.xview)
        self.tree_videos.configure(yscrollcommand=vsb_vid.set, xscrollcommand=hsb_vid.set)

        self.tree_videos.grid(row=0, column=0, sticky="nsew")
        vsb_vid.grid(row=0, column=1, sticky="ns")
        hsb_vid.grid(row=1, column=0, sticky="ew")
        tv_wrap.rowconfigure(0, weight=1)
        tv_wrap.columnconfigure(0, weight=1)

        self.tree_videos.bind("<<TreeviewSelect>>", self._on_video_row_selected)

        # Alt Bölüm: Seçili Videoya Ait 3NF Alt Tablolar (frames, keypoints, angles)
        detail_box = tk.Frame(self, bg="#1E293B", bd=1, relief=tk.SOLID, padx=10, pady=8)
        detail_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))

        self.lbl_selected_detail = tk.Label(
            detail_box,
            text="Seçili Video: Henüz seçim yapılmadı (Yukarıdaki tablodan bir video satırı seçin).",
            font=("Segoe UI", 9, "bold"),
            fg="#38BDF8",
            bg="#1E293B",
        )
        self.lbl_selected_detail.pack(anchor="w", pady=(0, 6))

        self.notebook = ttk.Notebook(detail_box, style="Dark.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tree_frames = self._create_tab_treeview(
            "🎞️ frames (Kareler)",
            [
                ("frame_id", 85, "center"),
                ("video_id", 75, "center"),
                ("frame_index", 100, "center"),
                ("timestamp_sec", 125, "center"),
                ("keypoints_sayisi", 145, "center"),
                ("angles_sayisi", 130, "center"),
            ],
        )
        self.tree_keypoints = self._create_tab_treeview(
            "🦴 keypoints (x, y, z, visibility > 0.75)",
            [
                ("keypoint_id", 90, "center"),
                ("frame_id", 80, "center"),
                ("frame_index", 90, "center"),
                ("landmark_id", 95, "center"),
                ("eklem_adi", 170, "w"),
                ("x", 95, "center"),
                ("y", 95, "center"),
                ("z", 95, "center"),
                ("visibility", 95, "center"),
            ],
        )
        self.tree_angles = self._create_tab_treeview(
            "📐 angles (raw_angle, smoothed_angle, is_valid_form)",
            [
                ("angle_id", 85, "center"),
                ("frame_id", 80, "center"),
                ("frame_index", 95, "center"),
                ("timestamp_sec", 115, "center"),
                ("joint_name", 160, "w"),
                ("raw_angle", 120, "center"),
                ("smoothed_angle", 135, "center"),
                ("is_valid_form", 120, "center"),
            ],
        )

        # Alt Buton Çubuğu
        footer = tk.Frame(self, bg="#0F172A", pady=8)
        footer.pack(fill=tk.X, padx=16, pady=(0, 10))

        btn_cfg = {"font": ("Segoe UI", 10, "bold"), "bd": 0, "padx": 16, "pady": 9, "cursor": "hand2"}

        tk.Button(
            footer,
            text="📥 CSV / SQL Şeması Olarak Dışa Aktar",
            bg="#0D9488",
            fg="white",
            activebackground="#0F766E",
            activeforeground="white",
            command=self._export_csv_and_sql,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Button(
            footer,
            text="🔄 Veritabanını Yenile",
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            activeforeground="white",
            command=self.refresh_data,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            footer,
            text="📊 Zaman Serisi Dashboard Grafiği Üret",
            bg="#7C3AED",
            fg="white",
            activebackground="#6D28D9",
            activeforeground="white",
            command=self._generate_dashboard_plot,
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            footer,
            text="✖ Kapat",
            bg="#334155",
            fg="white",
            activebackground="#475569",
            activeforeground="white",
            command=self.destroy,
            **btn_cfg,
        ).pack(side=tk.RIGHT)

    def _create_tab_treeview(self, tab_title: str, cols_spec: List[Tuple[str, int, str]]) -> ttk.Treeview:
        tab_frame = tk.Frame(self.notebook, bg="#0B1120")
        self.notebook.add(tab_frame, text=tab_title)

        col_names = [c[0] for c in cols_spec]
        tv = ttk.Treeview(tab_frame, columns=col_names, show="headings", style="Dark.Treeview", height=7)
        for name, width, anchor in cols_spec:
            tv.heading(name, text=name)
            tv.column(name, width=width, anchor=anchor, minwidth=55)

        tv.tag_configure("odd", background="#0B1120")
        tv.tag_configure("even", background="#111C33")
        tv.tag_configure("bad", background="#3F151D", foreground="#FECACA")

        vsb = ttk.Scrollbar(tab_frame, orient=tk.VERTICAL, command=tv.yview)
        tv.configure(yscrollcommand=vsb.set)
        tv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        return tv

    def refresh_data(self) -> None:
        stats = self.db.get_database_stats()
        self.videos_cache = self.db.get_all_videos_summary()

        size_str = f"{stats['db_size_mb']:.2f} MB" if stats["db_size_mb"] >= 0.05 else f"{stats['db_size_mb']:.3f} MB"
        min_vis = stats.get("min_keypoint_visibility")
        vis_badge = f"Min Visibility: {min_vis:.2f} (> 0.75)" if min_vis is not None else "Filtre: visibility > 0.75"

        self.lbl_db_meta.configure(
            text=f"💾 {os.path.basename(stats['db_path'])}  |  Boyut: {size_str}  |  {vis_badge}"
        )

        self.stat_value_labels["videos"].configure(text=f"{stats['videos']:,}")
        self.stat_value_labels["frames"].configure(text=f"{stats['frames']:,}")
        self.stat_value_labels["keypoints"].configure(text=f"{stats['keypoints']:,}")
        self.stat_value_labels["angles"].configure(text=f"{stats['angles']:,}")
        self.stat_sub_labels["angles"].configure(text=f"Trigonometrik Açı | DB Boyutu: {size_str}")

        for row_id in self.tree_videos.get_children():
            self.tree_videos.delete(row_id)

        first_iid = None
        for idx, v in enumerate(self.videos_cache):
            tag = "even" if idx % 2 == 0 else "odd"
            iid = str(v["video_id"])
            self.tree_videos.insert(
                "",
                tk.END,
                iid=iid,
                tags=(tag,),
                values=(
                    v["video_id"],
                    v["filename"],
                    v["predicted_exercise"],
                    v["rep_count"],
                    v["primary_joint"],
                    f"{v['rom_deg']:.1f}",
                    f"%{v['form_score']:.1f}",
                    v["form_status"],
                    v["created_at"],
                ),
            )
            if first_iid is None:
                first_iid = iid

        if first_iid is not None:
            self.tree_videos.selection_set(first_iid)
            self.tree_videos.focus(first_iid)
            self._load_video_details(int(first_iid))
        else:
            self._clear_detail_trees()
            self.lbl_selected_detail.configure(text="Veritabanında henüz video kaydı bulunmamaktadır.")

        self.parent_app._refresh_db_pill()

    def _clear_detail_trees(self) -> None:
        for tv in (self.tree_frames, self.tree_keypoints, self.tree_angles):
            for item in tv.get_children():
                tv.delete(item)

    def _on_video_row_selected(self, _event: tk.Event) -> None:
        sel = self.tree_videos.selection()
        if not sel:
            return
        try:
            video_id = int(sel[0])
        except ValueError:
            return
        self._load_video_details(video_id)

    def _load_video_details(self, video_id: int) -> None:
        self._clear_detail_trees()
        summary = next((v for v in self.videos_cache if v["video_id"] == video_id), None)
        if summary is not None:
            self.lbl_selected_detail.configure(
                text=(
                    f"Seçili Video [ID={video_id}]: {summary['filename']}  |  "
                    f"frames: {summary['frames_count']:,}  |  "
                    f"keypoints (vis > 0.75): {summary['keypoints_count']:,}  |  "
                    f"angles: {summary['angles_count']:,}  (Örnek ilk 500 satır gösteriliyor)"
                )
            )

        frames_rows = self.db.get_video_frames(video_id, limit=500)
        for idx, r in enumerate(frames_rows):
            tag = "even" if idx % 2 == 0 else "odd"
            self.tree_frames.insert(
                "",
                tk.END,
                tags=(tag,),
                values=(
                    r["frame_id"],
                    r["video_id"],
                    r["frame_index"],
                    f"{r['timestamp_sec']:.3f}",
                    r["keypoints_count"],
                    r["angles_count"],
                ),
            )

        kp_rows = self.db.get_video_keypoints(video_id, limit=500)
        for idx, r in enumerate(kp_rows):
            tag = "even" if idx % 2 == 0 else "odd"
            self.tree_keypoints.insert(
                "",
                tk.END,
                tags=(tag,),
                values=(
                    r["keypoint_id"],
                    r["frame_id"],
                    r["frame_index"],
                    r["landmark_id"],
                    r["landmark_name"],
                    f"{r['x']:.4f}",
                    f"{r['y']:.4f}",
                    f"{r['z']:.4f}",
                    f"{r['visibility']:.3f}",
                ),
            )

        ang_rows = self.db.get_video_angles(video_id, limit=500)
        for idx, r in enumerate(ang_rows):
            if r["is_valid_form"] == 0:
                tag = "bad"
                valid_txt = "0 (Hatalı)"
            else:
                tag = "even" if idx % 2 == 0 else "odd"
                valid_txt = "1 (Doğru)"
            self.tree_angles.insert(
                "",
                tk.END,
                tags=(tag,),
                values=(
                    r["angle_id"],
                    r["frame_id"],
                    r["frame_index"],
                    f"{r['timestamp_sec']:.3f}",
                    r["joint_name"],
                    f"{r['raw_angle_deg']:.2f}°",
                    f"{r['smoothed_angle_deg']:.2f}°",
                    valid_txt,
                ),
            )

    def _export_csv_and_sql(self) -> None:
        default_dir = os.path.join(SCRIPT_DIR, "db_export")
        target_dir = filedialog.askdirectory(
            parent=self,
            title="3NF SQL Şeması ve CSV Raporları İçin Hedef Klasörü Seçin",
            initialdir=SCRIPT_DIR,
        )
        if not target_dir:
            return
        if not target_dir.strip():
            target_dir = default_dir

        try:
            info = self.db.export_database_to_csv_and_sql(target_dir)
        except Exception as e:
            messagebox.showerror("Dışa Aktarım Hatası", f"Veritabanı dışa aktarılırken hata oluştu:\n{e}", parent=self)
            return

        messagebox.showinfo(
            "Dışa Aktarım Başarılı",
            "3NF SQLite veritabanı çıktıları başarıyla oluşturuldu:\n\n"
            f"• SQL Şeması: {info['schema_sql']}\n"
            f"• Video Özeti CSV ({info['videos_rows']} satır): {info['videos_csv']}\n"
            f"• Zaman Serisi Açı CSV ({info['angles_rows']} satır): {info['angles_csv']}",
            parent=self,
        )

    def _generate_dashboard_plot(self) -> None:
        out_img = os.path.join(SCRIPT_DIR, "spor_algilama_zaman_serisi_analizi.png")
        try:
            saved_path = generate_analysis_dashboard(db_path=self.db.db_path, output_path=out_img)
        except Exception as e:
            messagebox.showerror("Grafik Hatası", f"Dashboard grafiği üretilirken hata oluştu:\n{e}", parent=self)
            return

        open_now = messagebox.askyesno(
            "Dashboard Grafiği Üretildi",
            f"Zaman serisi analiz grafiği başarıyla oluşturuldu:\n{saved_path}\n\n"
            "Grafiği şimdi görüntülemek ister misiniz?",
            parent=self,
        )
        if open_now:
            try:
                if sys.platform.startswith("win"):
                    os.startfile(saved_path)  # type: ignore[attr-defined]
            except Exception as e:
                messagebox.showwarning("Açma Uyarısı", f"Görsel otomatik açılamadı:\n{saved_path}\n({e})", parent=self)


class KasAnalizMasaustuProgrami:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(
            "Kas Analiz ve Tekrar Sayma Sistemi v3.5 (Profesyonel Bitirme Projesi Sürümü) — Emre Durak (232511049)"
        )
        self.root.geometry("1360x860")
        self.root.minsize(1160, 750)
        self.root.configure(bg="#0F172A")

        self.db = DatabaseManager(os.path.join(SCRIPT_DIR, "antrenman_analiz.db"))
        self.engine_mode_var = tk.StringVar(value="HYBRID")
        self.pipeline = PoseAndKinematicPipeline(visibility_threshold=0.75, frame_skip=1, engine_mode="HYBRID")
        self.live_system: Optional[LiveCameraThreadingSystem] = None
        self.db_browser_window: Optional[DatabaseBrowserWindow] = None

        self.cap: Optional[cv2.VideoCapture] = None
        self.current_video_path: Optional[str] = None
        self.analysis_result: Optional[VideoAnalysisResult] = None
        self.all_keypoints: List[List[Tuple[int, float, float, float, float]]] = []
        self.valid_mask: np.ndarray = np.array([])
        self.frame_indices: List[int] = []
        self.is_playing: bool = False
        self.is_live_camera: bool = False
        self.current_frame_idx: int = 0
        self.total_frames: int = 0
        self.fps: float = 30.0
        self.after_id: Optional[str] = None

        self._build_ui()
        self._refresh_db_pill()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#1E293B", height=60)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="🏋️‍♂️ Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi (v3.5 - Profesyonel Bitirme Projesi Sürümü)",
            font=("Segoe UI", 12, "bold"),
            fg="#F8FAFC",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=18)

        self.lbl_engine_badge = tk.Label(
            header,
            text=f"Emre Durak (232511049) | Aktif Motor: {get_active_engine_Summary('HYBRID')}",
            font=("Segoe UI", 9, "bold"),
            fg="#38BDF8",
            bg="#1E293B",
        )
        self.lbl_engine_badge.pack(side=tk.RIGHT, padx=18)

        # Üst Araç Çubuğu (Satır 1: Ana İşlem & 3NF Veritabanı & Canlı Kamera Butonları)
        toolbar_top = tk.Frame(self.root, bg="#0F172A", pady=8)
        toolbar_top.pack(fill=tk.X, padx=20)

        btn_style = {"font": ("Segoe UI", 9, "bold"), "bd": 0, "padx": 12, "pady": 8, "cursor": "hand2"}

        self.btn_load = tk.Button(
            toolbar_top,
            text="📂 Video Yükle ve Analiz Et",
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            activeforeground="white",
            command=self.select_and_analyze_video,
            **btn_style,
        )
        self.btn_load.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_play_pause = tk.Button(
            toolbar_top,
            text="⏸ Duraklat / ▶ Oynat",
            bg="#334155",
            fg="white",
            activebackground="#475569",
            activeforeground="white",
            state=tk.DISABLED,
            command=self.toggle_play_pause,
            **btn_style,
        )
        self.btn_play_pause.pack(side=tk.LEFT, padx=4)

        self.btn_restart = tk.Button(
            toolbar_top,
            text="🔄 Baştan Oynat",
            bg="#334155",
            fg="white",
            activebackground="#475569",
            activeforeground="white",
            state=tk.DISABLED,
            command=self.restart_video,
            **btn_style,
        )
        self.btn_restart.pack(side=tk.LEFT, padx=4)

        self.btn_save = tk.Button(
            toolbar_top,
            text="💾 İşlenmiş Videoyu Kaydet",
            bg="#059669",
            fg="white",
            activebackground="#047857",
            activeforeground="white",
            state=tk.DISABLED,
            command=self.export_annotated_video,
            **btn_style,
        )
        self.btn_save.pack(side=tk.LEFT, padx=4)

        self.btn_db_browser = tk.Button(
            toolbar_top,
            text="🗄️ 3NF Veritabanı Kayıtları & Dışa Aktar",
            bg="#0D9488",
            fg="white",
            activebackground="#0F766E",
            activeforeground="white",
            command=self.open_database_browser,
            **btn_style,
        )
        self.btn_db_browser.pack(side=tk.LEFT, padx=6)

        self.btn_live = tk.Button(
            toolbar_top,
            text="🎥 Canlı Kamera (WebCam)",
            bg="#7C3AED",
            fg="white",
            activebackground="#6D28D9",
            activeforeground="white",
            command=self.toggle_live_camera,
            **btn_style,
        )
        self.btn_live.pack(side=tk.RIGHT, padx=0)

        # Üst Araç Çubuğu (Satır 2: Model Seçici + Canlı 3NF DB Özet Rozeti)
        toolbar_sub = tk.Frame(self.root, bg="#1E293B", padx=12, pady=5)
        toolbar_sub.pack(fill=tk.X, padx=20, pady=(0, 8))

        tk.Label(
            toolbar_sub,
            text="🤖 Algılama Modeli:",
            font=("Segoe UI", 9, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=(0, 8))

        for mode_val, mode_txt in [
            ("HYBRID", "Hibrit (YOLOv11 + MediaPipe)"),
            ("YOLO", "YOLOv11-Pose"),
            ("MEDIAPIPE", "MediaPipe Tasks"),
        ]:
            rb = tk.Radiobutton(
                toolbar_sub,
                text=mode_txt,
                variable=self.engine_mode_var,
                value=mode_val,
                command=self._on_engine_mode_change,
                font=("Segoe UI", 9, "bold"),
                fg="#F8FAFC",
                bg="#1E293B",
                selectcolor="#0F172A",
                activebackground="#1E293B",
                activeforeground="#38BDF8",
                cursor="hand2",
            )
            rb.pack(side=tk.LEFT, padx=6)

        self.lbl_db_pill = tk.Label(
            toolbar_sub,
            text="🗄️ 3NF DB Yükleniyor...",
            font=("Segoe UI", 9, "bold"),
            fg="#5EEAD4",
            bg="#1E293B",
        )
        self.lbl_db_pill.pack(side=tk.RIGHT, padx=4)

        main_frame = tk.Frame(self.root, bg="#0F172A")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 14))

        # SOL PANEL: Video ve Zaman Şeridi
        left_panel = tk.Frame(main_frame, bg="#1E293B", bd=1, relief=tk.SOLID)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.video_label = tk.Label(
            left_panel,
            text="Analiz etmek için yukarıdan '📂 Video Yükle ve Analiz Et' butonuna tıklayın.\n\n"
            "🚀 v3.5 Profesyonel Bitirme Projesi Güncellemesi:\n"
            "• Ajan 1 (Ana Sporcu Seçici - YOLOv11-Pose): Salondaki diğer kişileri filtreler, ağırlık plakası yüzü kapatsa bile sporcuyu kaçırmaz.\n"
            "• Ajan 2 (Sensör Füzyon & Yumuşatma): YOLOv11-Pose (17 eklem) ve MediaPipe PoseLandmarker (33 eklem) modellerini birleştirir.\n"
            "• Ajan 3 & 4 (Hareket, Form & Tekrar): Ön/Yan kadrajı otonom tanır, hatalı uzvu KIRMIZI çizer, doğru uzuvları YEŞİL tutar.\n"
            "• 3NF SQLite + Producer-Consumer WebCam: Tüm analizler (visibility > 0.75) ve canlı kamera oturumları 3NF DB'ye kaydedilir.",
            font=("Segoe UI", 10),
            fg="#94A3B8",
            bg="#0B1120",
            justify=tk.CENTER,
        )
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        timeline_container = tk.Frame(left_panel, bg="#1E293B", padx=12, pady=8)
        timeline_container.pack(fill=tk.X, side=tk.BOTTOM)

        tl_top = tk.Frame(timeline_container, bg="#1E293B")
        tl_top.pack(fill=tk.X)
        tk.Label(
            tl_top,
            text="Zaman Çizelgesi Form Haritası (Tıklayarak İstediğiniz Saniyeye Atlayın — Yeşil: Doğru Form | Kırmızı: Hatalı Form):",
            font=("Segoe UI", 9, "bold"),
            fg="#CBD5E1",
            bg="#1E293B",
        ).pack(side=tk.LEFT)
        self.time_lbl = tk.Label(
            tl_top, text="0.0 sn / 0.0 sn (Kare: 0/0)", font=("Segoe UI", 9), fg="#94A3B8", bg="#1E293B"
        )
        self.time_lbl.pack(side=tk.RIGHT)

        self.timeline_canvas = tk.Canvas(
            timeline_container, height=26, bg="#0F172A", highlightthickness=1, highlightbackground="#334155", cursor="hand2"
        )
        self.timeline_canvas.pack(fill=tk.X, pady=(4, 2))
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_click)

        # SAĞ PANEL: Metrikler, Bölgesel Doğruluk Barları, Açı Grafiği ve 3NF DB Kayıt Onayı
        right_panel = tk.Frame(main_frame, bg="#1E293B", width=500)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        # Kart 1: Hareket ve Tekrar
        card1 = tk.Frame(right_panel, bg="#0F172A", padx=14, pady=9)
        card1.pack(fill=tk.X, padx=14, pady=(10, 5))

        tk.Label(
            card1, text="ALGILANAN HAREKET, KADRAJ VE TEKRAR SAYISI", font=("Segoe UI", 9, "bold"), fg="#60A5FA", bg="#0F172A"
        ).pack(anchor="w")
        self.lbl_exercise = tk.Label(
            card1, text="Henüz Video Seçilmedi", font=("Segoe UI", 12, "bold"), fg="#F8FAFC", bg="#0F172A", wraplength=450, justify="left"
        )
        self.lbl_exercise.pack(anchor="w", pady=(3, 5))

        metrics_row = tk.Frame(card1, bg="#0F172A")
        metrics_row.pack(fill=tk.X)
        self.lbl_reps = tk.Label(metrics_row, text="Tekrar: -", font=("Segoe UI", 11, "bold"), fg="#34D399", bg="#0F172A")
        self.lbl_reps.pack(side=tk.LEFT, padx=(0, 14))
        self.lbl_rom = tk.Label(metrics_row, text="ROM: -", font=("Segoe UI", 10), fg="#E2E8F0", bg="#0F172A")
        self.lbl_rom.pack(side=tk.LEFT, padx=(0, 14))
        self.lbl_conf = tk.Label(metrics_row, text="Güven: -", font=("Segoe UI", 10), fg="#94A3B8", bg="#0F172A")
        self.lbl_conf.pack(side=tk.LEFT)

        # Kart 2: Genel ve Bölgesel Doğruluk / Yanlışlık Barları
        card2 = tk.Frame(right_panel, bg="#0F172A", padx=14, pady=9)
        card2.pack(fill=tk.X, padx=14, pady=5)

        tk.Label(
            card2, text="GENEL VE BÖLGESEL FORM DOĞRULUK ORANLARI", font=("Segoe UI", 9, "bold"), fg="#FBBF24", bg="#0F172A"
        ).pack(anchor="w")

        r_corr = tk.Frame(card2, bg="#0F172A")
        r_corr.pack(fill=tk.X, pady=(5, 1))
        tk.Label(r_corr, text="✅ Genel Doğru Form Oranı:", font=("Segoe UI", 9, "bold"), fg="#4ADE80", bg="#0F172A").pack(side=tk.LEFT)
        self.lbl_correct_pct = tk.Label(r_corr, text="%0.0 (0 Kare)", font=("Segoe UI", 9, "bold"), fg="#4ADE80", bg="#0F172A")
        self.lbl_correct_pct.pack(side=tk.RIGHT)
        self.canvas_correct_bar = tk.Canvas(card2, height=13, bg="#1E293B", highlightthickness=0)
        self.canvas_correct_bar.pack(fill=tk.X, pady=(0, 4))

        r_wrong = tk.Frame(card2, bg="#0F172A")
        r_wrong.pack(fill=tk.X, pady=(2, 1))
        tk.Label(r_wrong, text="❌ Genel Hatalı Form Oranı:", font=("Segoe UI", 9, "bold"), fg="#F87171", bg="#0F172A").pack(side=tk.LEFT)
        self.lbl_wrong_pct = tk.Label(r_wrong, text="%0.0 (0 Kare)", font=("Segoe UI", 9, "bold"), fg="#F87171", bg="#0F172A")
        self.lbl_wrong_pct.pack(side=tk.RIGHT)
        self.canvas_wrong_bar = tk.Canvas(card2, height=13, bg="#1E293B", highlightthickness=0)
        self.canvas_wrong_bar.pack(fill=tk.X, pady=(0, 5))

        sub_row = tk.Frame(card2, bg="#0F172A")
        sub_row.pack(fill=tk.X, pady=(2, 4))
        self.lbl_torso_acc = tk.Label(sub_row, text="• Bel/Gövde Stabilitesi: -", font=("Segoe UI", 9), fg="#CBD5E1", bg="#0F172A")
        self.lbl_torso_acc.pack(side=tk.LEFT)
        self.lbl_sym_acc = tk.Label(sub_row, text="• Kol/Dirsek Simetrisi: -", font=("Segoe UI", 9), fg="#CBD5E1", bg="#0F172A")
        self.lbl_sym_acc.pack(side=tk.RIGHT)

        self.lbl_instant_status = tk.Label(
            card2,
            text="Anlık Kare Durumu: Video Bekleniyor",
            font=("Segoe UI", 9, "bold"),
            fg="#E2E8F0",
            bg="#1E293B",
            pady=5,
        )
        self.lbl_instant_status.pack(fill=tk.X, pady=(2, 0))

        # Kart 3: Zaman Serisi Açı Grafiği
        card3 = tk.Frame(right_panel, bg="#0F172A", padx=14, pady=8)
        card3.pack(fill=tk.X, padx=14, pady=5)

        tk.Label(
            card3, text="ZAMAN SERİSİ EKLEM AÇISI VE TEPE NOKTALARI (find_peaks)", font=("Segoe UI", 9, "bold"), fg="#A78BFA", bg="#0F172A"
        ).pack(anchor="w")
        self.signal_canvas = tk.Canvas(card3, height=145, bg="#0B1120", highlightthickness=1, highlightbackground="#334155")
        self.signal_canvas.pack(fill=tk.X, pady=(5, 2))

        # Kart 4: Biyomekanik Rapor ve 3NF Veritabanı Kayıt Onayı
        card4 = tk.Frame(right_panel, bg="#0F172A", padx=14, pady=8)
        card4.pack(fill=tk.BOTH, expand=True, padx=14, pady=(5, 10))

        tk.Label(
            card4, text="OTONOM AJAN VE BİYOMEKANİK FORM RAPORU", font=("Segoe UI", 9, "bold"), fg="#38BDF8", bg="#0F172A"
        ).pack(anchor="w")
        self.txt_warnings = tk.Text(
            card4, height=5, bg="#0B1120", fg="#E2E8F0", font=("Segoe UI", 9), bd=0, wrap=tk.WORD, padx=8, pady=6
        )
        self.txt_warnings.pack(fill=tk.BOTH, expand=True, pady=(5, 6))
        self.txt_warnings.insert(
            tk.END,
            "• Aktif Ajanlar: YOLOv11-Pose Ana Sporcu Seçici + MediaPipe 33-Eklem Füzyon Ajanı + Kinematik Hareket Sınıflandırıcı.\n"
            "• Yeşil çizgiler sporcunun gerçek eklemlerine dinamik kilitlenir; yalnızca hata yapılan uzuv kırmızıya döner.",
        )
        self.txt_warnings.configure(state=tk.DISABLED)

        self.lbl_db_status = tk.Label(
            card4,
            text="🗄️ 3NF SQLite Veritabanı Hazır (Yeni analiz veya canlı oturum bekleniyor)",
            font=("Segoe UI", 8, "bold"),
            fg="#94A3B8",
            bg="#1E293B",
            anchor="w",
            padx=8,
            pady=6,
            wraplength=455,
            justify="left",
        )
        self.lbl_db_status.pack(fill=tk.X, side=tk.BOTTOM)

    def _refresh_db_pill(self) -> None:
        try:
            stats = self.db.get_database_stats()
            size_str = f"{stats['db_size_mb']:.2f} MB" if stats["db_size_mb"] >= 0.05 else f"{stats['db_size_mb']:.3f} MB"
            self.lbl_db_pill.configure(
                text=(
                    f"🗄️ 3NF DB: {stats['videos']} Video | {stats['frames']:,} Kare | "
                    f"{stats['keypoints']:,} Eklem (vis>0.75) | {size_str}"
                )
            )
        except Exception:
            pass

    def _set_db_saved_confirmation(self, video_id: int, counts: Dict[str, int]) -> None:
        msg = (
            f"✅ 3NF SQLite Veritabanına Kaydedildi "
            f"(video_id={video_id}, frames={counts['frames']}, keypoints={counts['keypoints']}, angles={counts['angles']})"
        )
        self.lbl_db_status.configure(text=msg, bg="#064E3B", fg="#6EE7B7")
        self._refresh_db_pill()
        if self.db_browser_window is not None and self.db_browser_window.winfo_exists():
            self.db_browser_window.refresh_data()

    def open_database_browser(self) -> None:
        if self.db_browser_window is not None and self.db_browser_window.winfo_exists():
            self.db_browser_window.lift()
            self.db_browser_window.focus_force()
            self.db_browser_window.refresh_data()
            return
        self.db_browser_window = DatabaseBrowserWindow(self, self.db)

    def _on_engine_mode_change(self) -> None:
        mode = self.engine_mode_var.get()
        self.pipeline.set_engine_mode(mode)
        self.lbl_engine_badge.configure(
            text=f"Emre Durak (232511049) | Aktif Motor: {get_active_engine_Summary(mode)}"
        )

    def select_and_analyze_video(self) -> None:
        self._stop_live_if_active(save_session=False)
        self._stop_playback()
        dl_dir = os.path.join(SCRIPT_DIR, "downloads")
        initial_dir = dl_dir if os.path.exists(dl_dir) else SCRIPT_DIR
        file_path = filedialog.askopenfilename(
            title="Analiz Edilecek Antrenman Videosunu Seçin",
            initialdir=initial_dir,
            filetypes=[("Video Dosyaları", "*.mp4 *.avi *.mov *.mkv"), ("Tüm Dosyalar", "*.*")],
        )
        if not file_path:
            return

        self.current_video_path = file_path
        mode = self.engine_mode_var.get()
        self.pipeline.set_engine_mode(mode)
        self.lbl_exercise.configure(
            text=f"⏳ {get_active_engine_Summary(mode)} ile Eklem ve Hareket Analiz Ediliyor...",
            fg="#FBBF24",
        )
        self.lbl_db_status.configure(
            text="⏳ Analiz sonuçları 3NF SQLite veritabanına yazılıyor...",
            bg="#1E293B",
            fg="#FBBF24",
        )
        self.root.update_idletasks()

        try:
            res, f_indices, ts_list, kps, angles = self.pipeline.process_video(file_path, render_output_path=None)
            video_id = self.db.save_video_batch(res, f_indices, ts_list, kps, angles)
            counts = self.db.get_video_record_counts(video_id)
        except Exception as e:
            messagebox.showerror("Analiz Hatası", f"Video analiz edilirken bir hata oluştu:\n{e}")
            return

        self.analysis_result = res
        self.frame_indices = f_indices
        self.all_keypoints = kps
        primary_joint = res.primary_joint
        self.valid_mask = angles[primary_joint][2] if primary_joint in angles else np.ones(len(f_indices), dtype=int)

        total_p = max(1, len(self.valid_mask))
        correct_frames = int(np.sum(self.valid_mask == 1))
        wrong_frames = int(np.sum(self.valid_mask == 0))
        correct_pct = (correct_frames / total_p) * 100.0
        wrong_pct = (wrong_frames / total_p) * 100.0

        torso_ok_pct = float(np.mean(res.torso_signal >= 150.0) * 100.0) if len(res.torso_signal) else 100.0
        sym_ok_pct = float(np.mean(res.asymmetry_signal <= 13.5) * 100.0) if len(res.asymmetry_signal) else 100.0

        view_badge = "Ön Profil" if res.camera_view == "FRONT" else ("Yan Profil - Sol" if res.camera_view == "SIDE_LEFT" else "Yan Profil - Sağ")
        self.lbl_exercise.configure(text=f"{res.predicted_exercise} [{view_badge}]", fg="#F8FAFC")
        self.lbl_reps.configure(text=f"Toplam Tekrar: {res.rep_count}")
        self.lbl_rom.configure(text=f"ROM: {res.rom_deg:.1f}°")
        self.lbl_conf.configure(text=f"Güven: %{res.confidence * 100:.1f}")

        self.lbl_correct_pct.configure(text=f"%{correct_pct:.1f} ({correct_frames} Kare)")
        self.lbl_wrong_pct.configure(text=f"%{wrong_pct:.1f} ({wrong_frames} Kare)")
        self.lbl_torso_acc.configure(
            text=f"• Bel/Gövde Doğruluğu: %{torso_ok_pct:.1f}",
            fg="#4ADE80" if torso_ok_pct >= 90 else "#F87171",
        )
        self.lbl_sym_acc.configure(
            text=f"• Kol/Dirsek Simetrisi: %{sym_ok_pct:.1f}",
            fg="#4ADE80" if sym_ok_pct >= 90 else "#FBBF24",
        )

        self._draw_percentage_bars(correct_pct, wrong_pct)
        self._update_warnings_box(res, correct_pct, wrong_pct, correct_frames, wrong_frames, torso_ok_pct, sym_ok_pct)
        self._set_db_saved_confirmation(video_id, counts)

        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(file_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame_idx = 0
        self.is_playing = True
        self.is_live_camera = False

        self.btn_play_pause.configure(state=tk.NORMAL)
        self.btn_restart.configure(state=tk.NORMAL)
        self.btn_save.configure(state=tk.NORMAL)

        self._play_next_frame()

    def _draw_percentage_bars(self, correct_pct: float, wrong_pct: float) -> None:
        self.root.update_idletasks()
        w1 = max(200, self.canvas_correct_bar.winfo_width())
        self.canvas_correct_bar.delete("all")
        self.canvas_correct_bar.create_rectangle(0, 0, w1, 13, fill="#1E293B", outline="")
        c_w = int((correct_pct / 100.0) * w1)
        if c_w > 0:
            self.canvas_correct_bar.create_rectangle(0, 0, c_w, 13, fill="#22C55E", outline="")

        w2 = max(200, self.canvas_wrong_bar.winfo_width())
        self.canvas_wrong_bar.delete("all")
        self.canvas_wrong_bar.create_rectangle(0, 0, w2, 13, fill="#1E293B", outline="")
        w_w = int((wrong_pct / 100.0) * w2)
        if w_w > 0:
            self.canvas_wrong_bar.create_rectangle(0, 0, w_w, 13, fill="#EF4444", outline="")

    def _update_warnings_box(
        self,
        res: VideoAnalysisResult,
        correct_pct: float,
        wrong_pct: float,
        correct_frames: int,
        wrong_frames: int,
        torso_ok_pct: float,
        sym_ok_pct: float,
    ) -> None:
        self.txt_warnings.configure(state=tk.NORMAL)
        self.txt_warnings.delete("1.0", tk.END)

        lines = [
            f"🤖 Aktif Modeller: {res.active_model_info} | Kadraj: {res.camera_view}",
            f"📌 Video: {res.video_name} ({res.duration_sec:.1f} sn, {res.processed_frames} kare)",
            f"📌 Doğru Form: %{correct_pct:.1f} ({correct_frames} kare) | Hatalı Form: %{wrong_pct:.1f} ({wrong_frames} kare)",
            f"📌 Bölgesel: Bel Stabilitesi %{torso_ok_pct:.1f} | Sağ-Sol Kol Simetrisi %{sym_ok_pct:.1f}",
            f"📌 Açı Aralığı ({res.primary_joint}): {res.min_angle_deg:.1f}° — {res.max_angle_deg:.1f}° (ROM: {res.rom_deg:.1f}°)",
            "─" * 52,
            "🔍 Otonom Ajan Biyomekanik Bulguları:",
        ]
        for w in res.form_warnings:
            lines.append(f"• {w}")

        self.txt_warnings.insert(tk.END, "\n".join(lines))
        self.txt_warnings.configure(state=tk.DISABLED)

    def _play_next_frame(self) -> None:
        if not self.is_playing or self.is_live_camera or self.cap is None:
            return

        ret, raw_frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_frame_idx = 0
            self.is_playing = False
            return

        frame = self.pipeline._ensure_upright(raw_frame)
        if self.analysis_result is not None and len(self.all_keypoints) > 0:
            p_idx = min(self.current_frame_idx, len(self.all_keypoints) - 1)
            frame, is_valid, reason = self.pipeline.draw_annotated_frame(
                frame, p_idx, self.analysis_result, self.all_keypoints, self.valid_mask
            )
            if is_valid:
                self.lbl_instant_status.configure(text=f"✅ Kare {p_idx+1}: {reason}", bg="#065F46", fg="#A7F3D0")
            else:
                self.lbl_instant_status.configure(text=f"❌ Kare {p_idx+1}: {reason}", bg="#7F1D1D", fg="#FECACA")
            self._draw_timeline_and_signal(p_idx)

        self._display_frame_on_label(frame)
        self.current_frame_idx += 1

        delay_ms = max(10, int(1000.0 / max(15.0, self.fps)))
        self.after_id = self.root.after(delay_ms, self._play_next_frame)

    def _render_signal_graph(
        self,
        sig: np.ndarray,
        valid_mask: np.ndarray,
        peak_frames: List[int],
        trough_frames: List[int],
        cur_idx: int,
    ) -> None:
        sw = max(300, self.signal_canvas.winfo_width())
        sh = 145
        self.signal_canvas.delete("all")

        n = len(sig)
        if n < 2:
            return

        step = max(1, n // 150)
        s_min, s_max = float(np.min(sig)) - 5.0, float(np.max(sig)) + 5.0
        s_rng = max(10.0, s_max - s_min)

        for i in range(0, n, step):
            if i < len(valid_mask) and np.any(valid_mask[i:min(len(valid_mask), i + step)] == 0):
                x0 = int((i / n) * sw)
                x1 = int((min(n, i + step) / n) * sw)
                self.signal_canvas.create_rectangle(x0, 0, x1 + 1, sh, fill="#3B1219", outline="")

        pts = []
        for i in range(0, n, max(1, n // 150)):
            px = int((i / (n - 1)) * (sw - 20)) + 10
            py = int(sh - 15 - ((sig[i] - s_min) / s_rng) * (sh - 30))
            pts.extend([px, py])
        if len(pts) >= 4:
            self.signal_canvas.create_line(*pts, fill="#38BDF8", width=2, smooth=True)

        for pk in peak_frames:
            if 0 <= pk < n:
                px = int((pk / (n - 1)) * (sw - 20)) + 10
                py = int(sh - 15 - ((sig[pk] - s_min) / s_rng) * (sh - 30))
                self.signal_canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill="#EF4444", outline="white")

        for tr in trough_frames:
            if 0 <= tr < n:
                px = int((tr / (n - 1)) * (sw - 20)) + 10
                py = int(sh - 15 - ((sig[tr] - s_min) / s_rng) * (sh - 30))
                self.signal_canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill="#F59E0B", outline="white")

        cur_px = int((min(n - 1, max(0, cur_idx)) / max(1, n - 1)) * (sw - 20)) + 10
        self.signal_canvas.create_line(cur_px, 0, cur_px, sh, fill="#FACC15", width=2)

    def _draw_timeline_and_signal(self, p_idx: int) -> None:
        res = self.analysis_result
        if res is None or len(self.valid_mask) == 0:
            return

        n = len(self.valid_mask)
        curr_sec = p_idx / max(1.0, self.fps)
        self.time_lbl.configure(text=f"{curr_sec:.1f} sn / {res.duration_sec:.1f} sn (Kare: {p_idx + 1}/{n})")

        tw = max(300, self.timeline_canvas.winfo_width())
        th = 26
        self.timeline_canvas.delete("all")

        step = max(1, n // 150)
        for i in range(0, n, step):
            x0 = int((i / n) * tw)
            x1 = int((min(n, i + step) / n) * tw)
            has_err = np.any(self.valid_mask[i:min(n, i + step)] == 0)
            col = "#EF4444" if has_err else "#22C55E"
            self.timeline_canvas.create_rectangle(x0, 2, x1 + 1, th - 2, fill=col, outline="")

        cx = int((p_idx / max(1, n - 1)) * tw)
        self.timeline_canvas.create_line(cx, 0, cx, th, fill="#FFFFFF", width=3)

        self._render_signal_graph(res.smoothed_signal, self.valid_mask, res.peak_frames, res.trough_frames, p_idx)

    def _display_frame_on_label(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        lbl_w = max(400, self.video_label.winfo_width() - 16)
        lbl_h = max(360, self.video_label.winfo_height() - 16)
        pil_img.thumbnail((lbl_w, lbl_h), Image.Resampling.LANCZOS)

        tk_img = ImageTk.PhotoImage(pil_img)
        self.video_label.configure(image=tk_img, text="")
        self.video_label.image = tk_img

    def _on_timeline_click(self, event: tk.Event) -> None:
        if self.is_live_camera or self.cap is None or self.total_frames <= 0:
            return
        tw = max(1, self.timeline_canvas.winfo_width())
        ratio = max(0.0, min(1.0, event.x / tw))
        target_frame = int(ratio * (self.total_frames - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self.current_frame_idx = target_frame
        if not self.is_playing:
            self.is_playing = True
            self._play_next_frame()
            self.is_playing = False

    def toggle_play_pause(self) -> None:
        if self.is_live_camera or self.cap is None:
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self._play_next_frame()

    def restart_video(self) -> None:
        if self.is_live_camera or self.cap is None:
            return
        self._stop_playback()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.current_frame_idx = 0
        self.is_playing = True
        self._play_next_frame()

    def export_annotated_video(self) -> None:
        if not self.current_video_path or not self.analysis_result:
            return
        save_path = filedialog.asksaveasfilename(
            title="İşlenmiş Videoyu Kaydet",
            defaultextension=".mp4",
            initialfile=f"islenmis_{self.analysis_result.video_name}",
            filetypes=[("MP4 Video", "*.mp4")],
        )
        if not save_path:
            return
        self.pipeline.render_annotated_video(
            video_path=self.current_video_path,
            output_path=save_path,
            result=self.analysis_result,
            all_keypoints=self.all_keypoints,
            valid_mask=self.valid_mask,
        )
        messagebox.showinfo("Başarılı", f"İşlenmiş video başarıyla kaydedildi:\n{save_path}")

    def toggle_live_camera(self) -> None:
        if self.is_live_camera and self.is_playing:
            self._stop_live_if_active(save_session=True)
            return

        self._stop_playback()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        mode = self.engine_mode_var.get()
        self.pipeline.set_engine_mode(mode)
        self.live_system = LiveCameraThreadingSystem(
            camera_source=0,
            max_buffer_size=2,
            engine_mode=mode,
            pipeline=self.pipeline,
        )
        if not self.live_system.start():
            err = self.live_system.last_error or "Bilgisayarınızda kullanılabilir bir web kamerası açılamadı."
            self.live_system = None
            messagebox.showwarning("Kamera Bulunamadı", err)
            return

        self.is_live_camera = True
        self.is_playing = True
        self.btn_play_pause.configure(state=tk.DISABLED)
        self.btn_restart.configure(state=tk.DISABLED)
        self.btn_save.configure(state=tk.DISABLED)
        self.lbl_exercise.configure(
            text=f"🎥 Canlı Kamera Aktif (Threading Queue=2 | {get_active_engine_Summary(mode)})",
            fg="#A78BFA",
        )
        self.lbl_db_status.configure(
            text="🎥 Canlı oturum kaydı aktif — Durdurulduğunda 3NF SQLite veritabanına yazılacak.",
            bg="#1E293B",
            fg="#A78BFA",
        )
        self.btn_live.configure(text="⏹ Kamerayı Kapat & Kaydet", bg="#DC2626")
        self._poll_live_camera()

    def _poll_live_camera(self) -> None:
        if not self.is_live_camera or not self.is_playing or self.live_system is None:
            return

        out = self.live_system.get_latest_output()
        if out is not None:
            frame, tel = out
            self._display_frame_on_label(frame)

            if tel.get("person_detected"):
                cview = tel["camera_view"]
                view_tr = "Ön Profil" if cview == "FRONT" else ("Yan - Sol" if cview == "SIDE_LEFT" else "Yan - Sağ")
                self.lbl_exercise.configure(text=f"🎥 {tel['predicted_exercise']} [{view_tr}]", fg="#F8FAFC")
                self.lbl_reps.configure(text=f"Toplam Tekrar: {tel['rep_count']}")
                self.lbl_rom.configure(text=f"ROM: {tel['rom_deg']:.1f}°")
                self.lbl_conf.configure(text=f"Açı: {tel['current_angle']:.1f}°")

                f_score = tel["form_score"]
                wrong_score = max(0.0, 100.0 - f_score)
                n_cap = max(1, tel["captured_frames"])
                self.lbl_correct_pct.configure(text=f"%{f_score:.1f} ({int(round(f_score * n_cap / 100.0))} Kare)")
                self.lbl_wrong_pct.configure(text=f"%{wrong_score:.1f}")
                self._draw_percentage_bars(f_score, wrong_score)

                torso_a = tel["torso_angle"]
                asym_a = tel["asymmetry_deg"]
                self.lbl_torso_acc.configure(
                    text=f"• Bel/Gövde Açısı: {torso_a:.1f}°",
                    fg="#4ADE80" if torso_a >= 150.0 else "#F87171",
                )
                self.lbl_sym_acc.configure(
                    text=f"• Kol Sapması: {asym_a:.1f}°",
                    fg="#4ADE80" if asym_a <= 14.5 else "#FBBF24",
                )

                if tel["is_valid"]:
                    self.lbl_instant_status.configure(
                        text=f"✅ Canlı Kare {n_cap}: {tel['status_reason']}", bg="#065F46", fg="#A7F3D0"
                    )
                else:
                    self.lbl_instant_status.configure(
                        text=f"❌ Canlı Kare {n_cap}: {tel['status_reason']}", bg="#7F1D1D", fg="#FECACA"
                    )

                self.time_lbl.configure(text=f"Canlı: {tel['elapsed_sec']:.1f} sn (Kare: {n_cap})")
                sig = tel.get("smoothed_signal", np.array([]))
                if len(sig) >= 2:
                    self._render_signal_graph(
                        sig,
                        np.ones(len(sig), dtype=int),
                        tel.get("peak_frames", []),
                        tel.get("trough_frames", []),
                        len(sig) - 1,
                    )
            else:
                self.lbl_instant_status.configure(
                    text="⏳ Canlı Kamera: Sporcu kadraja bekleniyor...", bg="#1E293B", fg="#CBD5E1"
                )

        self.after_id = self.root.after(20, self._poll_live_camera)

    def _stop_live_if_active(self, save_session: bool = True) -> None:
        if not self.is_live_camera and self.live_system is None:
            return

        self._stop_playback()
        self.is_live_camera = False
        self.btn_live.configure(text="🎥 Canlı Kamera (WebCam)", bg="#7C3AED")

        if self.live_system is not None:
            self.live_system.stop()
            if save_session:
                saved = self.live_system.save_session_to_db(self.db)
                if saved is not None:
                    video_id, res, counts = saved
                    self._set_db_saved_confirmation(video_id, counts)
                    self._update_warnings_box(
                        res,
                        res.form_score,
                        max(0.0, 100.0 - res.form_score),
                        int(round(res.form_score * res.processed_frames / 100.0)),
                        max(0, res.processed_frames - int(round(res.form_score * res.processed_frames / 100.0))),
                        float(np.mean(res.torso_signal >= 150.0) * 100.0) if len(res.torso_signal) else 100.0,
                        float(np.mean(res.asymmetry_signal <= 13.5) * 100.0) if len(res.asymmetry_signal) else 100.0,
                    )
                    messagebox.showinfo(
                        "Canlı Oturum Kaydedildi",
                        f"Canlı kamera oturumu 3NF SQLite veritabanına kaydedildi:\n\n"
                        f"• Kayıt Adı: {res.video_name}\n"
                        f"• video_id: {video_id}\n"
                        f"• Hareket: {res.predicted_exercise} ({res.rep_count} Tekrar)\n"
                        f"• frames={counts['frames']}, keypoints={counts['keypoints']} (vis>0.75), angles={counts['angles']}",
                    )
                else:
                    self.lbl_db_status.configure(
                        text="ℹ️ Canlı kamera kapatıldı (Yeterli sporcu karesi yakalanmadığı için DB kaydı oluşturulmadı).",
                        bg="#1E293B",
                        fg="#94A3B8",
                    )
            self.live_system = None

    def _stop_playback(self) -> None:
        self.is_playing = False
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None

    def _on_close(self) -> None:
        self._stop_live_if_active(save_session=False)
        self._stop_playback()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = KasAnalizMasaustuProgrami(root)
    root.mainloop()
