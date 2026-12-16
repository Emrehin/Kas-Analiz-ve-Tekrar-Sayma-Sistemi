#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 6 (Madde 4 & 5):
  - Tüm tohumları, kalite filtresi manifestolarını (Hybrid ve MediaPipe-only),
    5-tohum kaynak-gruplu & klip-düzeyi bölme CSV'lerini kaydeder.
  - Tüm model ağırlıklarının (.pt / .task) SHA256 özeti ve ürettikleri tablo/CSV
    eşleme kaydını (model_weights_registry.csv) oluşturur.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from egitim_ve_degerlendirme import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_CLIP_SOURCE_CSV,
    DEFAULT_DB_PATH,
    DEFAULT_GYM_RAW_CACHE_DIR,
    build_cv_folds,
    load_cached_v6_dataset,
    load_clip_group_map,
    load_gym_raw_cache,
)

SEEDS_5 = [42, 102, 202, 302, 402]
SEEDS_ABL = [42, 102, 202]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def export_splits_and_manifests(out_dir: str) -> None:
    man_dir = os.path.join(out_dir, "manifests")
    spl_dir = os.path.join(out_dir, "splits")
    os.makedirs(man_dir, exist_ok=True)
    os.makedirs(spl_dir, exist_ok=True)

    # 1. Kalite filtresi manifestolarını kopyala (kişisel/yerel tam yol yok)
    src_hyb = os.path.join(DEFAULT_CACHE_DIR, "quality_manifest.json")
    dst_hyb = os.path.join(man_dir, "quality_manifest_hybrid.json")
    if os.path.isfile(src_hyb):
        shutil.copy2(src_hyb, dst_hyb)

    src_mp = os.path.join(REPO_ROOT, "dataset_cache_v6_mp_only", "quality_manifest.json")
    dst_mp = os.path.join(man_dir, "quality_manifest_mp_only.json")
    if os.path.isfile(src_mp):
        shutil.copy2(src_mp, dst_mp)

    # 2. 5 tohum için birebir bölme dosyalarını dışa aktar
    cached_filtered = load_cached_v6_dataset(DEFAULT_CACHE_DIR, use_quality_manifest=True)
    gym_raw = load_gym_raw_cache(DEFAULT_GYM_RAW_CACHE_DIR, DEFAULT_DB_PATH)
    group_map = load_clip_group_map(DEFAULT_CLIP_SOURCE_CSV)

    for split_mode, out_name in [
        ("grouped", "splits_source_grouped_5seeds.csv"),
        ("clip", "splits_clip_stratified_5seeds.csv"),
    ]:
        rows: List[Dict[str, Any]] = []
        for sd in SEEDS_5:
            folds_data, test_items, _ = build_cv_folds(
                cached_dataset=cached_filtered,
                db_dataset=gym_raw,
                n_folds=5,
                split_mode=split_mode,
                group_map=group_map,
                seed=sd,
                include_gym_train=True,
            )
            for f_idx, (tr_f, va_f) in enumerate(folds_data, start=1):
                for role, items in [("train", tr_f), ("val", va_f)]:
                    for it in items:
                        ck = it.get("cache_key", "")
                        rows.append({
                            "split_mode": split_mode,
                            "seed": sd,
                            "fold": f_idx,
                            "role": role,
                            "cache_key": ck,
                            "filename": it["filename"],
                            "class_id": int(it["label_id"]),
                            "group_id": it.get("group_id", group_map.get(ck, it["filename"])),
                            "domain": it.get("domain", "unknown"),
                        })
            # Dış test seti (fold=0)
            for it in test_items:
                ck = it.get("cache_key", "")
                rows.append({
                    "split_mode": split_mode,
                    "seed": sd,
                    "fold": 0,
                    "role": "external_test",
                    "cache_key": ck,
                    "filename": it["filename"],
                    "class_id": int(it["label_id"]),
                    "group_id": it.get("group_id", group_map.get(ck, it["filename"])),
                    "domain": it.get("domain", "unknown"),
                })

        out_csv = os.path.join(spl_dir, out_name)
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[OK] Bolme CSV yazildi -> {out_csv} ({len(rows)} satir)")

    # 3. Tohumlar ve yapılandırma JSON'u
    cfg = {
        "seeds_cv_5": SEEDS_5,
        "seeds_ablation_3": SEEDS_ABL,
        "form_model_b_seed": 42,
        "fold_seed_formula": "seed + fold_idx * 100",
        "window_size": 60,
        "train_val_stride": 10,
        "test_infer_stride": 6,
        "target_fps": 20.0,
        "epochs_model_a_asama1": 80,
        "epochs_model_a_asama2": 75,
        "epochs_model_b": 60,
        "manifests": {
            "hybrid": "experiments/asama6/manifests/quality_manifest_hybrid.json",
            "mp_only": "experiments/asama6/manifests/quality_manifest_mp_only.json",
        },
        "splits": {
            "source_grouped_5seeds": "experiments/asama6/splits/splits_source_grouped_5seeds.csv",
            "clip_stratified_5seeds": "experiments/asama6/splits/splits_clip_stratified_5seeds.csv",
            "clip_to_source_groups": "experiments/asama2/clip_to_source.csv",
        },
    }
    cfg_path = os.path.join(out_dir, "seeds_and_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"[OK] Tohum & yapilandirma yazildi -> {cfg_path}")

    # 4. Model ağırlıkları <-> tablo/CSV eşleme kaydı (Madde 5)
    weights_specs = [
        (
            "layer1_yolo11s_pose",
            "yolo11s-pose.pt",
            "Katman 1 (Ana)",
            "YOLOv11s-Pose (MS COCO)",
            "v6.3 / exp/*",
            "-",
            "Tum deneyler",
            "Katman 1 ham pose & user_gym_raw cikarimi (feature_diff.csv)",
        ),
        (
            "layer1_yolo11n_pose",
            "yolo11n-pose.pt",
            "Katman 1 (Yedek)",
            "YOLOv11n-Pose (MS COCO)",
            "v6.3-baseline+",
            "-",
            "-",
            "Hafif CPU/yedek GUI cikarim modu",
        ),
        (
            "layer1_mediapipe_full",
            "pose_landmarker_full.task",
            "Katman 1 (Ana)",
            "MediaPipe BlazePose 33",
            "v6.3-baseline+",
            "-",
            "Tum deneyler",
            "Katman 1 33-eklem cikarimi & YOLO-kapali ablasyon (abl_no_yolo_fusion)",
        ),
        (
            "model_a_b_v63_baseline_root",
            "egzersiz_siniflandirma_modeli.pt",
            "Katman 2 (Model A+B)",
            "v6.3-baseline (korunan)",
            "v6.3-baseline",
            "42",
            "clip_stratified (29 DB)",
            "model_egitim_metrikleri.json (kok baseline referans kaydi)",
        ),
        (
            "model_a_b_asama1_clean24_raw",
            "experiments/asama1/run_clean24_raw/egzersiz_siniflandirma_modeli.pt",
            "Katman 2 (Model A+B)",
            "v6.3 (Aşama 1)",
            "exp/asama1-tutarlilik+",
            "42",
            "clip_stratified (24 raw DB)",
            "README Bolum 6.2-6.4; asama1_metrics_summary.csv; model_a_per_class.csv; model_b_per_class.csv",
        ),
        (
            "model_a_asama2_grouped_s42",
            "experiments/asama2/model_a_grouped_seed42.pt",
            "Katman 2 (Model A)",
            "v6.3-asama2-grouped",
            "exp/asama2-model-a-eval+",
            "42",
            "source_grouped (StratifiedGroupKFold)",
            "asama2_rapor.md Bolum 2; cm_oof_grouped_tcn_bigru_600dpi; cm_test_grouped_tcn_bigru_600dpi; cv_comparison.csv",
        ),
    ]

    reg_rows = []
    for wid, rel_p, layer, ver, br, sd, smode, prod in weights_specs:
        full_p = os.path.join(REPO_ROOT, rel_p)
        if not os.path.isfile(full_p):
            raise FileNotFoundError(f"Model dosyası bulunamadı: {full_p}")
        reg_rows.append({
            "weight_id": wid,
            "file_path": rel_p,
            "layer": layer,
            "size_mb": round(os.path.getsize(full_p) / (1024.0 * 1024.0), 2),
            "sha256": _sha256(full_p),
            "version": ver,
            "branch_or_tag": br,
            "seed": sd,
            "split_mode": smode,
            "produces_tables_and_csvs": prod,
        })

    reg_csv = os.path.join(out_dir, "model_weights_registry.csv")
    with open(reg_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
        w.writeheader()
        w.writerows(reg_rows)
    print(f"[OK] Agirlik kayit tablosu yazildi -> {reg_csv} ({len(reg_rows)} agirlik)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aşama 6 manifesto, bölme ve model ağırlığı kayıt dışa aktarıcısı")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama6"))
    args = parser.parse_args()
    export_splits_and_manifests(args.out_dir)


if __name__ == "__main__":
    main()
