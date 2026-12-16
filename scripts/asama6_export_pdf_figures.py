#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 6 (Madde 2): Aşama 1 (run_clean24_raw) ve 24 videoluk zaman serisi analiz
panosu için tüm grafiklerin 600 DPI PNG + vektör PDF kopyalarını yeniden eğitim
yapmadan üretir.
"""

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from egitim_ve_degerlendirme import plot_confusion_matrices, plot_epoch_curves  # noqa: E402
from plot_analysis_dashboard import generate_analysis_dashboard  # noqa: E402


def main() -> None:
    a1_dir = os.path.join(REPO_ROOT, "experiments", "asama1", "run_clean24_raw")
    metrics_json = os.path.join(a1_dir, "model_egitim_metrikleri.json")
    with open(metrics_json, "r", encoding="utf-8") as f:
        m = json.load(f)

    meta = m["meta"]
    ex_res = m["model_a_exercise"]
    form_res = m["model_b_form"]

    curves_out = os.path.join(a1_dir, "egitim_epoch_loss_accuracy.png")
    cm_out = os.path.join(a1_dir, "egitim_confusion_matrix.png")
    plot_epoch_curves(
        ex_res,
        form_res,
        curves_out,
        total_videos=int(meta["total_videos"]),
        total_frames=int(meta["total_frames"]),
    )
    plot_confusion_matrices(ex_res, form_res, cm_out)

    dash_out = os.path.join(
        REPO_ROOT, "experiments", "asama6", "spor_algilama_zaman_serisi_analizi_600dpi.png"
    )
    generate_analysis_dashboard(
        db_path=os.path.join(REPO_ROOT, "antrenman_analiz.db"),
        output_path=dash_out,
        dpi=600,
        save_pdf=True,
    )

    for p in [
        curves_out,
        os.path.splitext(curves_out)[0] + ".pdf",
        cm_out,
        os.path.splitext(cm_out)[0] + ".pdf",
        dash_out,
        os.path.splitext(dash_out)[0] + ".pdf",
    ]:
        mb = os.path.getsize(p) / (1024.0 * 1024.0)
        print(f"[OK] {os.path.relpath(p, REPO_ROOT)} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
