#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kas Analiz ve Tekrar Sayma Sistemi - Masaüstü Görsel Analiz Programı (GUI v6.3 - Evrensel 22-Sınıf 5-Fold Sürümü)
Hazırlayan: Emre Durak (Öğrenci No: 232511049)
Bölüm: Bilgisayar Mühendisliği, Kırşehir Ahi Evran Üniversitesi

Özellikler (v6.3):
- 2 Katmanlı Derin Öğrenme Mimarisi:
  * Katman 1: YOLOv11s-Pose (CUDA FP16 — MS COCO 17 Eklem) + MediaPipe PoseLandmarker (33 Eklem)
  * Katman 2: Kalite Ayıklamalı Çoklu Kaynak Veri Seti ile Eğitilen PyTorch 5-Fold Ensemble Modelleri
    (Model A: Res1D-CNN + BiGRU + Temporal Attention, 22 Egzersiz Sınıfı + Model B: Biyomekanik Form MLP)
- Arayüz üzerinden Model / Ajan Seçimi: Hibrit Füzyon (PyTorch + YOLOv11 + MediaPipe), Sadece YOLOv11-Pose veya Sadece MediaPipe
- 🧠 Model Eğitimi & Epoch Raporu Penceresi: Epoch vs. Loss/Accuracy grafiği, 22x22 & 2x2 Confusion Matrix, Precision/Recall/F1 tablosu
- 2. Dönem Threading Producer-Consumer Canlı Kamera Mimarisi (LiveCameraThreadingSystem)
- 3NF SQLite Veritabanı Yönetim ve Denetim Penceresi (DB Browser)
"""

import json
import os
import sys
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# pythonw.exe ile penceresiz (CMD'siz) başlatıldığında stdout/stderr None olur;
# ultralytics / print çağrılarının hata vermemesi için güvenli şekilde log dosyasına yönlendir.
if sys.stdout is None or sys.stderr is None:
    try:
        _log_fh = open(os.path.join(SCRIPT_DIR, "uygulama.log"), "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = _log_fh
        if sys.stderr is None:
            sys.stderr = _log_fh
    except OSError:
        _devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = _devnull
        if sys.stderr is None:
            sys.stderr = _devnull

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from kas_analiz_sistemi import (
    EXERCISE_CLASSES,
    EXERCISE_MUSCLE_GROUP_MAP,
    DatabaseManager,
    LiveCameraThreadingSystem,
    PoseAndKinematicPipeline,
    VideoAnalysisResult,
    get_active_engine_Summary,
)
from plot_analysis_dashboard import generate_analysis_dashboard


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


class TrainingReportWindow(tk.Toplevel):
    """Derin Öğrenme Modeli, Epoch ve Etiket Raporu Penceresi (Katman 2 PyTorch)."""

    def __init__(self, parent_app: "KasAnalizMasaustuProgrami", db: DatabaseManager):
        super().__init__(parent_app.root)
        self.parent_app = parent_app
        self.db = db
        self.is_training = False
        self._img_epoch_tk: Optional[ImageTk.PhotoImage] = None
        self._img_cm_tk: Optional[ImageTk.PhotoImage] = None
        self.metrics_data: Optional[Dict[str, Any]] = None

        self.title("🧠 Derin Öğrenme Modeli, Epoch ve Etiket Raporu — Katman 2 PyTorch (Emre Durak - 232511049)")
        self.geometry("1280x840")
        self.minsize(1060, 700)
        self.configure(bg="#0F172A")

        self._configure_styles()
        self._build_ui()
        self.load_report_data()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "ML.Treeview",
            background="#0B1120",
            foreground="#E2E8F0",
            fieldbackground="#0B1120",
            bordercolor="#334155",
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.configure(
            "ML.Treeview.Heading",
            background="#1E293B",
            foreground="#FBBF24",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "ML.Treeview",
            background=[("selected", "#D97706")],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure("ML.TNotebook", background="#0F172A", borderwidth=0)
        style.configure(
            "ML.TNotebook.Tab",
            background="#1E293B",
            foreground="#CBD5E1",
            padding=(14, 7),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "ML.TNotebook.Tab",
            background=[("selected", "#D97706")],
            foreground=[("selected", "#FFFFFF")],
        )

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg="#1E293B", height=58)
        header.pack(fill=tk.X, side=tk.TOP)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="🧠 Derin Öğrenme Modeli, Epoch ve Etiket Raporu (Katman 2 PyTorch Modelleri)",
            font=("Segoe UI", 12, "bold"),
            fg="#F8FAFC",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=16)

        self.lbl_ml_meta = tk.Label(
            header,
            text="Metrikler yükleniyor...",
            font=("Segoe UI", 9, "bold"),
            fg="#FBBF24",
            bg="#1E293B",
        )
        self.lbl_ml_meta.pack(side=tk.RIGHT, padx=16)

        # Üst 4 Özet Kartı
        cards_frame = tk.Frame(self, bg="#0F172A")
        cards_frame.pack(fill=tk.X, padx=16, pady=(12, 8))
        for col_i in range(4):
            cards_frame.columnconfigure(col_i, weight=1, uniform="ml_cards")

        card_specs = [
            ("epochs", "⏱️ Toplam Epoch", "Model A / Model B Eğitim Turu", "#F59E0B"),
            ("data", "🏷️ Etiketlenen Veri", "Önbellek + 3NF Veritabanı Hacmi", "#38BDF8"),
            ("perf", "🎯 Test Doğruluğu & Macro F1", "Held-Out Resmi Test + Salon Testi", "#34D399"),
            ("classes", "📊 Sınıf Sayısı", f"{len(EXERCISE_CLASSES)} Egzersiz + Biyomekanik Form", "#A78BFA"),
        ]
        self.card_vals: Dict[str, tk.Label] = {}
        self.card_subs: Dict[str, tk.Label] = {}

        for idx, (key, title_txt, sub_txt, accent) in enumerate(card_specs):
            card = tk.Frame(cards_frame, bg="#1E293B", highlightbackground=accent, highlightthickness=1, padx=12, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6))
            tk.Label(card, text=title_txt, font=("Segoe UI", 9, "bold"), fg=accent, bg="#1E293B").pack(anchor="w")
            val_lbl = tk.Label(card, text="-", font=("Segoe UI", 15, "bold"), fg="#F8FAFC", bg="#1E293B")
            val_lbl.pack(anchor="w", pady=(2, 1))
            sub_lbl = tk.Label(card, text=sub_txt, font=("Segoe UI", 8), fg="#94A3B8", bg="#1E293B")
            sub_lbl.pack(anchor="w")
            self.card_vals[key] = val_lbl
            self.card_subs[key] = sub_lbl

        # 3 Sekmeli Notebook
        self.notebook = ttk.Notebook(self, style="ML.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 8))

        # Sekme 1: Epoch vs. Loss & Accuracy Grafiği
        tab1 = tk.Frame(self.notebook, bg="#0B1120")
        self.notebook.add(tab1, text="📈 Epoch vs. Loss & Accuracy Grafiği")
        self.lbl_epoch_img = tk.Label(
            tab1,
            text="Epoch eğitim grafiği yükleniyor...",
            bg="#0B1120",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_epoch_img.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Sekme 2: Confusion Matrix & Etiket Dağılımı
        tab2 = tk.Frame(self.notebook, bg="#0B1120")
        self.notebook.add(tab2, text="🎯 Confusion Matrix & Etiket Dağılımı")

        tab2_top = tk.Frame(tab2, bg="#0B1120")
        tab2_top.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
        self.lbl_cm_img = tk.Label(
            tab2_top,
            text="Confusion Matrix görseli yükleniyor...",
            bg="#0B1120",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_cm_img.pack(fill=tk.BOTH, expand=True)

        tab2_bot = tk.Frame(tab2, bg="#1E293B", padx=8, pady=6)
        tab2_bot.pack(fill=tk.X, padx=8, pady=(2, 8))
        tk.Label(
            tab2_bot,
            text="📋 Sınıf Bazlı Precision / Recall / F1-Score ve Etiket Dağılımı Tablosu (Pure NumPy + PyTorch):",
            font=("Segoe UI", 9, "bold"),
            fg="#FBBF24",
            bg="#1E293B",
        ).pack(anchor="w", pady=(0, 4))

        tv_cols = ("Model", "Sınıf / Etiket", "Destek (Örnek)", "Precision", "Recall", "F1-Score", "Not / Bölme")
        self.tree_metrics = ttk.Treeview(
            tab2_bot, columns=tv_cols, show="headings", style="ML.Treeview", height=7
        )
        for cname, cw, anch in [
            ("Model", 125, "center"),
            ("Sınıf / Etiket", 230, "w"),
            ("Destek (Örnek)", 115, "center"),
            ("Precision", 95, "center"),
            ("Recall", 95, "center"),
            ("F1-Score", 95, "center"),
            ("Not / Bölme", 400, "w"),
        ]:
            self.tree_metrics.heading(cname, text=cname)
            self.tree_metrics.column(cname, width=cw, anchor=anch, minwidth=65)
        self.tree_metrics.tag_configure("odd", background="#0B1120")
        self.tree_metrics.tag_configure("even", background="#111C33")
        self.tree_metrics.tag_configure("summary", background="#1E3A5F", foreground="#93C5FD")
        self.tree_metrics.pack(fill=tk.X)

        # Sekme 3: Model Mimarisi & Yeniden Eğit
        tab3 = tk.Frame(self.notebook, bg="#0B1120", padx=14, pady=12)
        self.notebook.add(tab3, text="⚙️ Model Mimarisi & Yeniden Eğit")

        arch_top = tk.Frame(tab3, bg="#0B1120")
        arch_top.pack(fill=tk.X, pady=(0, 10))
        arch_top.columnconfigure(0, weight=1, uniform="arch_cols")
        arch_top.columnconfigure(1, weight=1, uniform="arch_cols")

        l1_box = tk.Frame(arch_top, bg="#1E293B", highlightbackground="#38BDF8", highlightthickness=1, padx=14, pady=12)
        l1_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            l1_box,
            text="🔷 KATMAN 1 — Ön Eğitimli Poz Kestirim Modelleri",
            font=("Segoe UI", 10, "bold"),
            fg="#38BDF8",
            bg="#1E293B",
        ).pack(anchor="w", pady=(0, 6))
        self.lbl_layer1_info = tk.Label(
            l1_box,
            text=(
                "• Ultralytics YOLOv11-Pose (yolo11n-pose.pt):\n"
                "  - MS COCO Keypoints veri seti üzerinde 300 Epoch ön eğitimli.\n"
                "  - 17 eklem noktası; salondaki diğer kişileri filtreleyen Ajan 1.\n\n"
                "• MediaPipe PoseLandmarker (pose_landmarker_full.task):\n"
                "  - BlazePose 33 3B eklem (x, y, z, visibility > 0.75).\n"
                "  - Ajan 2 (Sensör Füzyon) + Moving Average + np.interp tamamlayıcı."
            ),
            font=("Segoe UI", 9),
            fg="#E2E8F0",
            bg="#1E293B",
            justify="left",
            anchor="w",
        )
        self.lbl_layer1_info.pack(anchor="w")

        l2_box = tk.Frame(arch_top, bg="#1E293B", highlightbackground="#F59E0B", highlightthickness=1, padx=14, pady=12)
        l2_box.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            l2_box,
            text="🔶 KATMAN 2 — Kendi Veri Setimizle Eğitilen PyTorch Modelleri",
            font=("Segoe UI", 10, "bold"),
            fg="#FBBF24",
            bg="#1E293B",
        ).pack(anchor="w", pady=(0, 6))
        self.lbl_layer2_info = tk.Label(
            l2_box,
            text=(
                f"• Model A (ExerciseClassifierNet v6.3 — {len(EXERCISE_CLASSES)} Egzersiz Sınıfı, 5-Fold Ensemble):\n"
                "  - Res1D-CNN + 2-Katmanlı BiGRU + Temporal Attention + İstatistik MLP.\n"
                "  - Sızıntısız video bazlı Train / Val / Held-Out Resmi Test bölmesi.\n\n"
                "• Model B (FormQualityClassifierNet — 60 Epoch, Batch=32, AdamW):\n"
                "  - 44 biyomekanik öznitelik (eklem açıları, hız, bel/kalça, simetri, ROM).\n"
                "  - Class-Weighted CrossEntropy + Zamansal Blok Bölme."
            ),
            font=("Segoe UI", 9),
            fg="#E2E8F0",
            bg="#1E293B",
            justify="left",
            anchor="w",
        )
        self.lbl_layer2_info.pack(anchor="w")

        ctrl_row = tk.Frame(tab3, bg="#0B1120")
        ctrl_row.pack(fill=tk.X, pady=(4, 8))
        self.btn_retrain = tk.Button(
            ctrl_row,
            text="🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit",
            bg="#D97706",
            fg="white",
            activebackground="#B45309",
            activeforeground="white",
            font=("Segoe UI", 10, "bold"),
            bd=0,
            padx=18,
            pady=10,
            cursor="hand2",
            command=self._start_retraining,
        )
        self.btn_retrain.pack(side=tk.LEFT)

        self.lbl_train_status = tk.Label(
            ctrl_row,
            text="Hazır — Mevcut eğitilmiş ağırlıklar (egzersiz_siniflandirma_modeli.pt) yüklü.",
            font=("Segoe UI", 9, "bold"),
            fg="#34D399",
            bg="#0B1120",
        )
        self.lbl_train_status.pack(side=tk.LEFT, padx=14)

        self.txt_train_log = tk.Text(
            tab3,
            height=13,
            bg="#090F1D",
            fg="#CBD5E1",
            font=("Consolas", 9),
            bd=1,
            relief=tk.SOLID,
            wrap=tk.WORD,
            padx=10,
            pady=8,
        )
        self.txt_train_log.pack(fill=tk.BOTH, expand=True)

        # Alt Buton Çubuğu
        footer = tk.Frame(self, bg="#0F172A", pady=8)
        footer.pack(fill=tk.X, padx=16, pady=(0, 10))
        btn_cfg = {"font": ("Segoe UI", 9, "bold"), "bd": 0, "padx": 14, "pady": 8, "cursor": "hand2"}

        tk.Button(
            footer,
            text="🖼️ Epoch Grafiğini Tam Boyut Aç",
            bg="#2563EB",
            fg="white",
            activebackground="#1D4ED8",
            activeforeground="white",
            command=lambda: self._open_image_external("egitim_epoch_loss_accuracy.png"),
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Button(
            footer,
            text="🎯 Confusion Matrix Tam Boyut Aç",
            bg="#0D9488",
            fg="white",
            activebackground="#0F766E",
            activeforeground="white",
            command=lambda: self._open_image_external("egitim_confusion_matrix.png"),
            **btn_cfg,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            footer,
            text="🔄 Raporu Yenile",
            bg="#334155",
            fg="white",
            activebackground="#475569",
            activeforeground="white",
            command=self.load_report_data,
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

    def _open_image_external(self, filename: str) -> None:
        img_path = os.path.join(SCRIPT_DIR, filename)
        if not os.path.exists(img_path):
            messagebox.showwarning("Görsel Bulunamadı", f"Dosya henüz oluşturulmamış:\n{img_path}", parent=self)
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(img_path)  # type: ignore[attr-defined]
        except Exception as e:
            messagebox.showwarning("Açma Hatası", f"Görsel açılamadı:\n{img_path}\n({e})", parent=self)

    def _fit_image_to_label(self, img_path: str, target_label: tk.Label, max_w: int, max_h: int) -> Optional[ImageTk.PhotoImage]:
        if not os.path.exists(img_path):
            target_label.configure(image="", text=f"Görsel bulunamadı: {os.path.basename(img_path)}\n'Modeli Yeniden Eğit' butonunu kullanın.")
            return None
        pil_img = Image.open(img_path)
        pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        target_label.configure(image=tk_img, text="")
        return tk_img

    def load_report_data(self) -> None:
        metrics_path = os.path.join(SCRIPT_DIR, "model_egitim_metrikleri.json")
        epoch_png = os.path.join(SCRIPT_DIR, "egitim_epoch_loss_accuracy.png")
        cm_png = os.path.join(SCRIPT_DIR, "egitim_confusion_matrix.png")

        self._img_epoch_tk = self._fit_image_to_label(epoch_png, self.lbl_epoch_img, 1180, 610)
        self._img_cm_tk = self._fit_image_to_label(cm_png, self.lbl_cm_img, 1180, 365)

        for item in self.tree_metrics.get_children():
            self.tree_metrics.delete(item)

        if not os.path.exists(metrics_path):
            self.lbl_ml_meta.configure(text="⚠️ model_egitim_metrikleri.json bulunamadı")
            return

        with open(metrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.metrics_data = data

        meta = data.get("meta", {})
        ma = data.get("model_a_exercise", {})
        mb = data.get("model_b_form", {})
        wm = ma.get("window_metrics", {})
        fm = mb.get("metrics", {})

        ep_a = ma.get("hyperparams", {}).get("epochs", 80)
        ep_b = mb.get("hyperparams", {}).get("epochs", 60)
        self.card_vals["epochs"].configure(text=f"{ep_a} / {ep_b} Epoch")
        self.card_subs["epochs"].configure(
            text=f"Model A Best: Ep {ma.get('best_epoch', '-')} | Model B Best: Ep {mb.get('best_epoch', '-')}"
        )

        tot_f = int(meta.get("total_frames", 0))
        tot_v = int(meta.get("total_videos", 0))
        good_f = int(meta.get("good_form_frames", 0))
        bad_f = int(meta.get("bad_form_frames", 0))
        self.card_vals["data"].configure(text=f"{tot_f:,} Kare / {tot_v} Video")
        self.card_subs["data"].configure(text=f"Doğru: {good_f:,} | Hatalı: {bad_f:,} | {ma.get('train_window_count', 0)}+{ma.get('test_window_count', 0)} Pencere")

        win_acc = float(wm.get("accuracy", 0.0)) * 100.0
        mac_f1 = float(wm.get("macro_f1", 0.0)) * 100.0
        vid_acc = float(ma.get("video_accuracy", 0.0)) * 100.0
        form_acc = float(fm.get("accuracy", 0.0)) * 100.0
        per_vids = ma.get("per_video_test_results", [])
        n_te_vids = len(per_vids)
        n_vid_ok = sum(1 for vr in per_vids if vr.get("is_correct_video"))
        n_cls = len(meta.get("class_short_names", [])) or len(wm.get("per_class", [])) or len(EXERCISE_CLASSES)
        hp_a = ma.get("hyperparams", {})
        hp_b = mb.get("hyperparams", {})
        arch_a = hp_a.get("arch", ma.get("architecture", "Res1D-CNN+BiGRU"))

        self.card_vals["perf"].configure(text=f"%{win_acc:.1f} / %{mac_f1:.1f}")
        self.card_subs["perf"].configure(text=f"Video Acc: %{vid_acc:.0f} ({n_vid_ok}/{n_te_vids}) | Form Val Acc: %{form_acc:.2f}")

        self.card_vals["classes"].configure(text=f"{n_cls} Egzersiz + 2 Form")
        self.card_subs["classes"].configure(text=f"{n_cls} Egzersiz Sınıfı (Göğüs, Sırt, Omuz, Kol, Bacak, Karın)")

        self.lbl_layer2_info.configure(
            text=(
                f"• Model A ({arch_a} — {ep_a} Epoch, Batch={hp_a.get('batch_size', 64)}, {hp_a.get('optimizer', 'AdamW')}):\n"
                f"  - window={hp_a.get('window_size', 60)}, stride={hp_a.get('stride', 10)}, {meta.get('view_invariant_dim', 32)} tam-vücut kanal ({n_cls} sınıf).\n"
                f"  - {ma.get('split_strategy', 'Sızıntısız Video Bölme')}.\n\n"
                f"• Model B (FormQualityClassifierNet — {ep_b} Epoch, Batch={hp_b.get('batch_size', 32)}, {hp_b.get('optimizer', 'AdamW')}):\n"
                f"  - {meta.get('form_feature_dim', 44)} biyomekanik öznitelik (açı, hız, gövde/kalça, omuz, önkol).\n"
                f"  - {hp_b.get('loss', 'Class-Weighted CrossEntropy')} + Zamansal Blok Bölme."
            )
        )

        self.lbl_ml_meta.configure(
            text=f"Son Eğitim: {meta.get('trained_at', '-')}  |  PyTorch {meta.get('pytorch_version', '')}  |  Süre: {meta.get('elapsed_sec', '-')} sn"
        )

        # Tablo satırları
        tr_dist = ma.get("train_class_distribution", {})
        te_dist = ma.get("test_class_distribution", {})
        row_idx = 0
        for pc in wm.get("per_class", []):
            cname = pc["class_name"]
            note = f"Train Pencere: {tr_dist.get(cname, '-')} | Unseen Test: {te_dist.get(cname, '-')}"
            tag = "even" if row_idx % 2 == 0 else "odd"
            self.tree_metrics.insert(
                "", tk.END, tags=(tag,),
                values=(
                    "Model A (Egzersiz)", cname, f"{pc['support']} pencere",
                    f"%{pc['precision']*100:.2f}", f"%{pc['recall']*100:.2f}", f"%{pc['f1_score']*100:.2f}", note
                )
            )
            row_idx += 1

        self.tree_metrics.insert(
            "", tk.END, tags=("summary",),
            values=(
                "Model A (Genel)", f"Macro Ortalama ({n_cls} Sınıf)", f"{wm.get('total_samples', 0)} pencere",
                f"%{wm.get('macro_precision', 0.0)*100:.2f}", f"%{wm.get('macro_recall', 0.0)*100:.2f}",
                f"%{wm.get('macro_f1', 0.0)*100:.2f}", f"Pencere Acc: %{win_acc:.2f} | Video Acc: %{vid_acc:.1f} ({n_vid_ok}/{n_te_vids})"
            )
        )

        for pc in fm.get("per_class", []):
            tag = "even" if row_idx % 2 == 0 else "odd"
            self.tree_metrics.insert(
                "", tk.END, tags=(tag,),
                values=(
                    "Model B (Form)", pc["class_name"], f"{pc['support']} kare",
                    f"%{pc['precision']*100:.2f}", f"%{pc['recall']*100:.2f}", f"%{pc['f1_score']*100:.2f}",
                    "Zamansal Blok Bölme (Class-Weighted CrossEntropy)"
                )
            )
            row_idx += 1

        self.tree_metrics.insert(
            "", tk.END, tags=("summary",),
            values=(
                "Model B (Genel)", "Macro Ortalama (2 Sınıf)", f"{fm.get('total_samples', 0)} kare",
                f"%{fm.get('macro_precision', 0.0)*100:.2f}", f"%{fm.get('macro_recall', 0.0)*100:.2f}",
                f"%{fm.get('macro_f1', 0.0)*100:.2f}", f"Val Acc: %{form_acc:.2f}"
            )
        )

        self.txt_train_log.configure(state=tk.NORMAL)
        self.txt_train_log.delete("1.0", tk.END)
        log_lines = [
            f"Son Eğitim Zamanı : {meta.get('trained_at', '-')}",
            f"Veritabanı        : {meta.get('db_path', '-')}",
            f"Toplam Veri       : {tot_v} video, {tot_f:,} kare ({good_f:,} Doğru Form, {bad_f:,} Hatalı Form)",
            f"Model A Bölme     : {ma.get('split_strategy', '-')}",
            f"  -> Test Pencere Acc: %{win_acc:.2f} | Macro F1: %{mac_f1:.2f} | Video Acc: %{vid_acc:.1f} ({n_vid_ok}/{n_te_vids})",
            f"Model B Bölme     : {mb.get('split_strategy', '-')}",
            f"  -> Val Accuracy    : %{form_acc:.2f} | Macro F1: %{float(fm.get('macro_f1', 0.0))*100:.2f}",
            "-" * 78,
            f"Test Videoları / Blok Test Detayları ({n_te_vids} Test):",
        ]
        for vr in ma.get("per_video_test_results", []):
            log_lines.append(
                f"  • {vr['filename']}: Gerçek={vr['true_class']} | Tahmin={vr['pred_class']} "
                f"| WinAcc=%{vr['window_accuracy']*100:.1f} | Dağılım={vr['window_pred_counts']}"
            )
        self.txt_train_log.insert(tk.END, "\n".join(log_lines))
        self.txt_train_log.configure(state=tk.DISABLED)

    def _append_log_safe(self, msg: str) -> None:
        def _do() -> None:
            if not self.winfo_exists():
                return
            self.txt_train_log.configure(state=tk.NORMAL)
            self.txt_train_log.insert(tk.END, f"\n{msg}")
            self.txt_train_log.see(tk.END)
            self.txt_train_log.configure(state=tk.DISABLED)
            self.lbl_train_status.configure(text=msg[:75], fg="#FBBF24")

        self.after(0, _do)

    def _start_retraining(self) -> None:
        if self.is_training:
            return
        self.is_training = True
        self.btn_retrain.configure(state=tk.DISABLED, text="⏳ Eğitim Sürüyor...")
        self.lbl_train_status.configure(text="⏳ PyTorch eğitimi başlatılıyor...", fg="#FBBF24")
        self.txt_train_log.configure(state=tk.NORMAL)
        self.txt_train_log.delete("1.0", tk.END)
        self.txt_train_log.insert(tk.END, "=== Veritabanındaki güncel verilerle PyTorch yeniden eğitimi başlatıldı ===")
        self.txt_train_log.configure(state=tk.DISABLED)

        def _worker() -> None:
            try:
                from egitim_ve_degerlendirme import train_and_evaluate_models
                train_and_evaluate_models(
                    db_path=self.db.db_path,
                    output_dir=SCRIPT_DIR,
                    progress_cb=self._append_log_safe,
                )

                def _on_done() -> None:
                    self.is_training = False
                    if not self.winfo_exists():
                        return
                    self.btn_retrain.configure(state=tk.NORMAL, text="🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit")
                    self.lbl_train_status.configure(text="✅ Yeniden eğitim tamamlandı ve ağırlıklar güncellendi!", fg="#34D399")
                    if getattr(self.parent_app.pipeline, "ml_agent", None) is not None:
                        self.parent_app.pipeline.ml_agent.reload_model()
                    self.parent_app._on_engine_mode_change()
                    self.load_report_data()
                    messagebox.showinfo(
                        "Eğitim Tamamlandı",
                        "Model A ve Model B güncel verilerle yeniden eğitildi ve sisteme yüklendi.",
                        parent=self,
                    )

                self.after(0, _on_done)
            except Exception as exc:
                err_msg = str(exc)

                def _on_err() -> None:
                    self.is_training = False
                    if not self.winfo_exists():
                        return
                    self.btn_retrain.configure(state=tk.NORMAL, text="🔄 Modeli Veritabanındaki Verilerle Yeniden Eğit")
                    self.lbl_train_status.configure(text=f"❌ Eğitim hatası: {err_msg}", fg="#F87171")
                    messagebox.showerror("Eğitim Hatası", f"Yeniden eğitim sırasında hata oluştu:\n{err_msg}", parent=self)

                self.after(0, _on_err)

        threading.Thread(target=_worker, daemon=True).start()


class KasAnalizMasaustuProgrami:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(
            f"Kas Analiz ve Tekrar Sayma Sistemi v6.3 ({len(EXERCISE_CLASSES)} Sınıf 5-Fold PyTorch + YOLOv11s + MediaPipe) — Emre Durak (232511049)"
        )
        _ico_path = os.path.join(SCRIPT_DIR, "app_icon.ico")
        if os.path.isfile(_ico_path):
            try:
                self.root.iconbitmap(_ico_path)
            except Exception:
                pass
        self.root.geometry("1360x860")
        self.root.minsize(1160, 750)
        self.root.configure(bg="#0F172A")

        self.db = DatabaseManager(os.path.join(SCRIPT_DIR, "antrenman_analiz.db"))
        self.engine_mode_var = tk.StringVar(value="HYBRID")
        self.pipeline = PoseAndKinematicPipeline(visibility_threshold=0.75, frame_skip=1, engine_mode="HYBRID")
        self.live_system: Optional[LiveCameraThreadingSystem] = None
        self.db_browser_window: Optional[DatabaseBrowserWindow] = None
        self.ml_report_window: Optional[TrainingReportWindow] = None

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

        ml_n_cls = (
            len(self.pipeline.ml_agent.class_names)
            if getattr(self.pipeline, "ml_agent", None) is not None and self.pipeline.ml_agent.is_loaded
            else len(EXERCISE_CLASSES)
        )
        tk.Label(
            header,
            text=f"🏋️‍♂️ Otonom Antrenman Form Analizi ve Tekrar Sayma Sistemi (v6.3 — PyTorch {ml_n_cls}-Sınıf 5-Fold + YOLOv11s + MediaPipe)",
            font=("Segoe UI", 11, "bold"),
            fg="#F8FAFC",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=18)

        self.lbl_engine_badge = tk.Label(
            header,
            text=f"Emre Durak (232511049) | Aktif Motor: {get_active_engine_Summary('HYBRID', num_classes=ml_n_cls)}",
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

        self.btn_ml_report = tk.Button(
            toolbar_top,
            text="🧠 Model Eğitimi & Epoch Raporu",
            bg="#D97706",
            fg="white",
            activebackground="#B45309",
            activeforeground="white",
            command=self.open_ml_training_report,
            **btn_style,
        )
        self.btn_ml_report.pack(side=tk.LEFT, padx=6)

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
            "🚀 v6.3 Evrensel Bitirme Projesi Sürümü (22 Egzersiz Sınıfı, 5-Fold Ensemble + Bölgesel Form):\n"
            "• Ajan 1 & 2 (Katman 1 — YOLOv11s-Pose CUDA + MediaPipe PoseLandmarker): Ana sporcuya kilitlenir ve 33 eklem füzyonu yapar.\n"
            "• Ajan 3 & 5 (22 Egzersiz + Yatay/Dikey Kadraj): Res1D-CNN + BiGRU + Attention ile tüm temel kas gruplarını tanır.\n"
            "• Ajan 4 (Gelişmiş Bölgesel Form): T-Press, Bel Köprüleme, Squat, Deadlift, Plank ve Salınım hatalarını KIRMIZI işaretler.\n"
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

    def open_ml_training_report(self) -> None:
        if self.ml_report_window is not None and self.ml_report_window.winfo_exists():
            self.ml_report_window.lift()
            self.ml_report_window.focus_force()
            self.ml_report_window.load_report_data()
            return
        self.ml_report_window = TrainingReportWindow(self, self.db)

    def _on_engine_mode_change(self) -> None:
        mode = self.engine_mode_var.get()
        self.pipeline.set_engine_mode(mode)
        ml_n_cls = (
            len(self.pipeline.ml_agent.class_names)
            if getattr(self.pipeline, "ml_agent", None) is not None and self.pipeline.ml_agent.is_loaded
            else None
        )
        self.lbl_engine_badge.configure(
            text=f"Emre Durak (232511049) | Aktif Motor: {get_active_engine_Summary(mode, num_classes=ml_n_cls)}"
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
            is_valid_vid = bool(getattr(res, "is_valid_video", True))
            if is_valid_vid:
                video_id = self.db.save_video_batch(res, f_indices, ts_list, kps, angles)
                counts = self.db.get_video_record_counts(video_id)
            else:
                video_id = None
                counts = None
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

        err_parts = getattr(res, "frame_error_parts", [])
        if not is_valid_vid:
            correct_pct = 0.0
            wrong_pct = 100.0
            torso_ok_pct = 0.0
            sym_ok_pct = 0.0
        elif err_parts and len(err_parts) == len(self.valid_mask):
            torso_ok_pct = float(np.mean([p not in ("TORSO", "BOTH") for p in err_parts]) * 100.0)
            sym_ok_pct = float(np.mean([p not in ("ARMS", "BOTH") for p in err_parts]) * 100.0)
        else:
            torso_ok_pct = float(np.mean(res.torso_signal >= 150.0) * 100.0) if len(res.torso_signal) else 100.0
            sym_ok_pct = float(np.mean(res.asymmetry_signal <= 13.5) * 100.0) if len(res.asymmetry_signal) else 100.0

        view_badge = (
            "Ön Profil" if res.camera_view == "FRONT"
            else ("Arka Profil" if res.camera_view == "REAR"
            else ("Yan Profil - Sol" if res.camera_view == "SIDE_LEFT" else "Yan Profil - Sağ"))
        )
        muscle_grp = EXERCISE_MUSCLE_GROUP_MAP.get(res.predicted_exercise, "")
        grp_suffix = f" | {muscle_grp}" if muscle_grp else ""
        if not is_valid_vid:
            self.lbl_exercise.configure(text=res.predicted_exercise, fg="#F87171")
        else:
            self.lbl_exercise.configure(text=f"{res.predicted_exercise} [{view_badge}{grp_suffix}]", fg="#F8FAFC")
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
        if is_valid_vid and video_id is not None and counts is not None:
            self._set_db_saved_confirmation(video_id, counts)
        else:
            self.lbl_db_status.configure(
                text="⚠️ Sporcu Algılanamadı — Hatalı/Düşük Kalite Video Veritabanına Kaydedilmedi",
                bg="#7F1D1D",
                fg="#FECACA",
            )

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
        ]
        if getattr(res, "ml_confidence", 0.0) > 0.0:
            lines.append(
                f"🧠 PyTorch Ajan 5: {res.ml_predicted_exercise} "
                f"(ML Güven: %{res.ml_confidence * 100:.1f} | ML Form Skoru: %{res.ml_form_score:.1f})"
            )
        lines.extend([
            "─" * 52,
            "🔍 Otonom Ajan Biyomekanik Bulguları:",
        ])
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
        fh, fw = frame.shape[:2]
        if fw < 640 and fh < 480:
            s = min(640.0 / max(1, fw), 480.0 / max(1, fh), 2.5)
            frame = cv2.resize(frame, (max(1, int(round(fw * s))), max(1, int(round(fh * s)))), interpolation=cv2.INTER_CUBIC)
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
        iw, ih = pil_img.size
        scale = min(lbl_w / max(1, iw), lbl_h / max(1, ih), 2.5)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        if nw != iw or nh != ih:
            pil_img = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)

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
                view_tr = (
                    "Ön Profil" if cview == "FRONT"
                    else ("Arka Profil" if cview == "REAR"
                    else ("Yan - Sol" if cview == "SIDE_LEFT" else "Yan - Sağ"))
                )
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
