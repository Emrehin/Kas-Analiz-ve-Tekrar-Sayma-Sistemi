#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 2 (Madde 1 & 2): data_btc_10s (817 klip) ve data_crawl_10s (754 klip)
içindeki tüm 10 saniyelik klipleri ham kaynak videolarla (data-btc / data-crawl)
dosya adı + 64-bit DCT algısal hash (pHash) ile eşleştirir.

Çıktılar:
  - experiments/asama2/clip_to_source.csv
  - experiments/asama2/unmatched_by_class.csv
  - experiments/asama2/verify_matches/<class>_verify5.png  (GitHub'a konmaz)
  - dataset_cache_v6/phash_index.npz  (Test örtüşme denetimi için önbellek)
"""

import argparse
import csv
import hashlib
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from kas_analiz_sistemi import EXERCISE_FOLDER_TO_ID  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_cache_key(split_name: str, source_name: str, folder_key: str, fname: str) -> str:
    raw = f"{split_name}|{source_name}|{folder_key}|{fname}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def compute_phash64(bgr_frame: np.ndarray) -> np.uint64:
    """32x32 DCT sol-üst 8x8 blok (DC terimi hariç medyan eşikli) 64-bit pHash."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8].flatten()
    ac_med = float(np.median(dct[1:]))
    bits = (dct > ac_med).astype(np.uint64)
    val = np.uint64(0)
    for idx, b in enumerate(bits):
        if b:
            val |= np.uint64(1) << np.uint64(idx)
    return val


def hamming_dist_matrix(a_u64: np.ndarray, b_u64: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit Hamming mesafesi: (len(a), len(b))."""
    if len(a_u64) == 0 or len(b_u64) == 0:
        return np.empty((len(a_u64), len(b_u64)), dtype=np.int32)
    xor = np.bitwise_xor(a_u64[:, None], b_u64[None, :])
    bytes_view = xor.view(np.uint8).reshape(len(a_u64), len(b_u64), 8)
    return POPCOUNT_LUT[bytes_view].sum(axis=2, dtype=np.int32)


def sample_raw_video_phashes(video_path: str) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Ham videodan 1.0 FPS aralıklarla (en az 3 kare) pHash ve kare indeksi çıkarır."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0.0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    hashes: List[np.uint64] = []
    fidxs: List[int] = []
    if total > 0:
        step = max(1, int(round(fps)))
        indices = list(range(0, total, step))
        if len(indices) < 3 and total >= 3:
            indices = sorted(set([0, total // 2, total - 1]))
        elif len(indices) > 120:
            # Çok uzun videolarda en fazla 120 örnek al (uniform)
            indices = np.linspace(0, total - 1, 120, dtype=int).tolist()
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            hashes.append(compute_phash64(frame))
            fidxs.append(int(fi))
    else:
        idx = 0
        step = max(1, int(round(fps)))
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if idx % step == 0:
                hashes.append(compute_phash64(frame))
                fidxs.append(idx)
            idx += 1
        total = idx
    cap.release()
    dur = float(total / fps) if fps > 0 else 0.0
    return np.array(hashes, dtype=np.uint64), np.array(fidxs, dtype=np.int32), dur, total


def sample_clip_phashes(
    video_path: str,
    fracs: Tuple[float, ...] = (0.15, 0.30, 0.50, 0.70, 0.85),
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Klipten 5 yüzdelik konumda ([15%, 30%, 50%, 70%, 85%]) pHash ve kare indeksi çıkarır."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0.0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    hashes: List[np.uint64] = []
    fidxs: List[int] = []
    if total > 0:
        targets = sorted(set(min(total - 1, max(0, int(round(fr * (total - 1))))) for fr in fracs))
        for fi in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            hashes.append(compute_phash64(frame))
            fidxs.append(int(fi))
    else:
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame)
        total = len(frames)
        if total > 0:
            targets = sorted(set(min(total - 1, max(0, int(round(fr * (total - 1))))) for fr in fracs))
            for fi in targets:
                hashes.append(compute_phash64(frames[fi]))
                fidxs.append(int(fi))
    cap.release()
    dur = float(total / fps) if fps > 0 else 0.0
    return np.array(hashes, dtype=np.uint64), np.array(fidxs, dtype=np.int32), dur, total


def read_frame_rgb(video_path: str, frame_idx: int) -> Optional[Image.Image]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def save_contact_sheet(
    pairs: List[Dict[str, Any]],
    out_png: str,
    class_folder: str,
) -> None:
    """Sınıf başına en fazla 5 rastgele (klip karesi vs ham kaynak karesi) doğrulama görseli üretir."""
    if not pairs:
        return
    tile_w, tile_h = 320, 200
    header_h = 34
    pad = 10
    canvas_w = tile_w * 2 + pad * 3
    canvas_h = len(pairs) * (tile_h + header_h + pad) + pad + 36
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (pad, 10),
        f"Sinif: {class_folder} ({len(pairs)} Rastgele Ham Eslesme Dogrulamasi)",
        fill=(56, 189, 248),
        font=font,
    )

    y = 36
    for p in pairs:
        im_clip = read_frame_rgb(p["clip_path"], p["best_clip_frame_idx"])
        im_raw = read_frame_rgb(p["raw_path"], p["best_raw_frame_idx"])

        draw.text(
            (pad, y + 4),
            f"Klip: {p['clip_filename']} (fr={p['best_clip_frame_idx']})  <-->  "
            f"Ham [{p['source_origin']}]: {p['source_video']} (fr={p['best_raw_frame_idx']}) | "
            f"H_min={p['min_hamming']} H_med={p['median_hamming']:.1f}",
            fill=(248, 250, 252),
            font=font,
        )
        y_img = y + header_h
        if im_clip is not None:
            im_c = im_clip.copy()
            im_c.thumbnail((tile_w, tile_h))
            canvas.paste(im_c, (pad, y_img))
        if im_raw is not None:
            im_r = im_raw.copy()
            im_r.thumbnail((tile_w, tile_h))
            canvas.paste(im_r, (pad * 2 + tile_w, y_img))
        y += tile_h + header_h + pad

    canvas.save(out_png)


def _search_raw_pool(
    clip_h: np.ndarray,
    clip_fidx: np.ndarray,
    raw_entries: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Klibin 5 karesini bir ham video havuzundaki tüm videolarla karşılaştırır."""
    if len(clip_h) == 0 or not raw_entries:
        return None
    best: Optional[Dict[str, Any]] = None
    for raw_e in raw_entries:
        rh = raw_e["hashes"]
        if len(rh) == 0:
            continue
        dmat = hamming_dist_matrix(clip_h, rh)  # (5, T_raw)
        per_clip_min = dmat.min(axis=1)
        med_h = float(np.median(per_clip_min))
        min_h = int(per_clip_min.min())
        cnt_le10 = int((per_clip_min <= 10).sum())
        c_best_i = int(np.argmin(per_clip_min))
        r_best_j = int(np.argmin(dmat[c_best_i]))

        score = (med_h, min_h, -cnt_le10)
        if best is None or score < best["score"]:
            best = {
                "score": score,
                "raw_entry": raw_e,
                "median_hamming": med_h,
                "min_hamming": min_h,
                "matched_frames_le10": cnt_le10,
                "best_clip_frame_idx": int(clip_fidx[c_best_i]),
                "best_raw_frame_idx": int(raw_e["frame_indices"][r_best_j]),
            }
    return best


def _is_valid_raw_match(cand: Optional[Dict[str, Any]]) -> bool:
    if cand is None:
        return False
    return (cand["median_hamming"] <= 10.0) or (
        cand["matched_frames_le10"] >= 3 and cand["min_hamming"] <= 8
    )


def _list_class_folders(root_dir: str) -> Dict[str, str]:
    """lowercase_folder -> actual_folder_path eşlemesi döner."""
    mapping: Dict[str, str] = {}
    if not os.path.isdir(root_dir):
        return mapping
    for d in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, d)
        if os.path.isdir(full):
            mapping[d.strip().lower()] = full
    return mapping


def _list_videos(folder: str) -> List[str]:
    if not folder or not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if os.path.splitext(f)[1].lower() in VIDEO_EXTS
    ]


def match_all_clips(
    dataset_dir: str,
    out_dir: str,
    phash_cache_path: str,
    verify_dir: str,
    seed: int = 42,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(verify_dir, exist_ok=True)
    os.makedirs(os.path.dirname(phash_cache_path), exist_ok=True)

    btc_10s_dirs = _list_class_folders(os.path.join(dataset_dir, "verified_data", "verified_data", "data_btc_10s"))
    crawl_10s_dirs = _list_class_folders(os.path.join(dataset_dir, "verified_data", "verified_data", "data_crawl_10s"))
    raw_btc_dirs = _list_class_folders(os.path.join(dataset_dir, "raw_data", "raw_data", "data-btc"))
    raw_crawl_dirs = _list_class_folders(os.path.join(dataset_dir, "raw_data", "raw_data", "data-crawl"))

    all_classes = sorted(set(btc_10s_dirs) | set(crawl_10s_dirs))
    rng = random.Random(seed)

    clip_rows: List[Dict[str, Any]] = []
    class_summary_rows: List[Dict[str, Any]] = []

    # pHash önbelleği için kayıt listeleri (test örtüşme kontrolü için)
    all_clip_hashes_list: List[np.ndarray] = []
    all_clip_meta: List[Tuple[str, str, str, str]] = []  # (cache_key, origin, class_folder, filename)
    all_raw_hashes_list: List[np.ndarray] = []
    all_raw_meta: List[Tuple[str, str, str]] = []  # (source_origin, class_folder, filename)

    for c_idx, cls_key in enumerate(all_classes, start=1):
        class_id = EXERCISE_FOLDER_TO_ID.get(cls_key, -1)

        # 1. Ham videoları indeksle
        raw_btc_entries: List[Dict[str, Any]] = []
        raw_crawl_entries: List[Dict[str, Any]] = []
        stem_map: Dict[str, Dict[str, Any]] = {}

        for origin_tag, folder_map, target_list in [
            ("raw_btc", raw_btc_dirs, raw_btc_entries),
            ("raw_crawl", raw_crawl_dirs, raw_crawl_entries),
        ]:
            for rp in _list_videos(folder_map.get(cls_key, "")):
                rfname = os.path.basename(rp)
                rh, rfidx, rdur, rframes = sample_raw_video_phashes(rp)
                entry = {
                    "origin": origin_tag,
                    "filename": rfname,
                    "stem": os.path.splitext(rfname)[0].lower(),
                    "path": rp,
                    "hashes": rh,
                    "frame_indices": rfidx,
                    "duration_sec": rdur,
                }
                target_list.append(entry)
                stem_map[f"{origin_tag}:{entry['stem']}"] = entry
                if len(rh) > 0:
                    all_raw_hashes_list.append(rh)
                    all_raw_meta.append((origin_tag, cls_key, rfname))

        # 2. Klipleri tara ve ham kaynakla eşle
        cls_clips: List[Dict[str, Any]] = []
        for origin_tag, folder_map in [("btc_10s", btc_10s_dirs), ("crawl_10s", crawl_10s_dirs)]:
            for cp in _list_videos(folder_map.get(cls_key, "")):
                cfname = os.path.basename(cp)
                ckey = compute_cache_key("train_pool", origin_tag, cls_key, cfname)
                ch, cfidx, cdur, cframes = sample_clip_phashes(cp)
                if len(ch) > 0:
                    all_clip_hashes_list.append(ch)
                    all_clip_meta.append((ckey, origin_tag, cls_key, cfname))

                # Adım A: Dosya adı eşleşmesi kontrolü
                cstem = os.path.splitext(cfname)[0].lower()
                expected_raw_origin = "raw_btc" if origin_tag == "btc_10s" else "raw_crawl"
                fn_hit = stem_map.get(f"{expected_raw_origin}:{cstem}")

                matched_entry: Optional[Dict[str, Any]] = None
                match_info: Optional[Dict[str, Any]] = None
                match_method = "unmatched"

                if fn_hit is not None:
                    matched_entry = fn_hit
                    match_method = "filename_exact"
                    match_info = {
                        "median_hamming": 0.0,
                        "min_hamming": 0,
                        "matched_frames_le10": len(ch),
                        "best_clip_frame_idx": int(cfidx[0]) if len(cfidx) else 0,
                        "best_raw_frame_idx": 0,
                    }
                else:
                    # Adım B: Önce aynı kaynak havuzu (btc -> raw_btc, crawl -> raw_crawl)
                    primary_pool = raw_btc_entries if origin_tag == "btc_10s" else raw_crawl_entries
                    secondary_pool = raw_crawl_entries if origin_tag == "btc_10s" else raw_btc_entries

                    cand1 = _search_raw_pool(ch, cfidx, primary_pool)
                    if _is_valid_raw_match(cand1):
                        matched_entry = cand1["raw_entry"]
                        match_info = cand1
                        match_method = "phash_same_origin"
                    else:
                        cand2 = _search_raw_pool(ch, cfidx, secondary_pool)
                        if _is_valid_raw_match(cand2):
                            matched_entry = cand2["raw_entry"]
                            match_info = cand2
                            match_method = "phash_cross_origin"
                        else:
                            # En iyi adayı bilgi amaçlı sakla (eşik altında değilse eşleşmemiş kalır)
                            best_cand = cand1
                            if cand2 is not None and (best_cand is None or cand2["score"] < best_cand["score"]):
                                best_cand = cand2
                            match_info = best_cand

                cls_clips.append({
                    "cache_key": ckey,
                    "split": "train_pool",
                    "clip_origin": origin_tag,
                    "class_id": class_id,
                    "class_folder": cls_key,
                    "clip_filename": cfname,
                    "clip_path": cp,
                    "clip_hashes": ch,
                    "clip_duration_sec": round(cdur, 2),
                    "matched_entry": matched_entry,
                    "match_info": match_info,
                    "match_method": match_method,
                })

        # 3. Eşleşmeyen klipleri sınıf içinde birbirleriyle kümele (Union-Find)
        unmatched_idxs = [i for i, c in enumerate(cls_clips) if c["matched_entry"] is None]
        parent = list(range(len(unmatched_idxs)))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(len(unmatched_idxs)):
            hi = cls_clips[unmatched_idxs[i]]["clip_hashes"]
            if len(hi) == 0:
                continue
            for j in range(i + 1, len(unmatched_idxs)):
                hj = cls_clips[unmatched_idxs[j]]["clip_hashes"]
                if len(hj) == 0:
                    continue
                dmat = hamming_dist_matrix(hi, hj)
                if int((dmat.min(axis=1) <= 8).sum()) >= 2:
                    _union(i, j)

        comp_members: Dict[int, List[int]] = {}
        for ui in range(len(unmatched_idxs)):
            r = _find(ui)
            comp_members.setdefault(r, []).append(unmatched_idxs[ui])

        cluster_id_map: Dict[int, str] = {}
        cluster_counter = 0
        for root_u, members in comp_members.items():
            if len(members) > 1:
                cluster_counter += 1
                cluster_id_map[root_u] = f"cluster_{cls_key}_{cluster_counter:03d}"

        for ui, clip_i in enumerate(unmatched_idxs):
            root_u = _find(ui)
            if root_u in cluster_id_map:
                cls_clips[clip_i]["match_method"] = "clip_cluster"
                cls_clips[clip_i]["cluster_group"] = cluster_id_map[root_u]
            else:
                cls_clips[clip_i]["match_method"] = "unmatched_singleton"
                cls_clips[clip_i]["cluster_group"] = f"singleton_{cls_clips[clip_i]['cache_key']}"

        # 4. CSV satırlarını oluştur
        n_matched_raw = 0
        n_clustered = 0
        n_singleton = 0
        group_set = set()
        raw_matched_for_verify = []

        for c in cls_clips:
            me = c["matched_entry"]
            mi = c["match_info"]
            if me is not None:
                n_matched_raw += 1
                grp = f"{me['origin']}::{cls_key}::{me['filename']}"
                src_vid = me["filename"]
                src_orig = me["origin"]
                raw_matched_for_verify.append({
                    "clip_filename": c["clip_filename"],
                    "clip_path": c["clip_path"],
                    "source_video": src_vid,
                    "source_origin": src_orig,
                    "raw_path": me["path"],
                    "min_hamming": int(mi["min_hamming"]),
                    "median_hamming": float(mi["median_hamming"]),
                    "best_clip_frame_idx": int(mi["best_clip_frame_idx"]),
                    "best_raw_frame_idx": int(mi["best_raw_frame_idx"]),
                })
            else:
                grp = c["cluster_group"]
                src_vid = ""
                src_orig = ""
                if c["match_method"] == "clip_cluster":
                    n_clustered += 1
                else:
                    n_singleton += 1

            group_set.add(grp)
            clip_rows.append({
                "cache_key": c["cache_key"],
                "split": c["split"],
                "clip_origin": c["clip_origin"],
                "class_id": c["class_id"],
                "class_folder": c["class_folder"],
                "clip_filename": c["clip_filename"],
                "group_id": grp,
                "source_video": src_vid,
                "source_origin": src_orig,
                "match_method": c["match_method"],
                "median_hamming": round(float(mi["median_hamming"]), 2) if mi else 64.0,
                "min_hamming": int(mi["min_hamming"]) if mi else 64,
                "matched_frames_le10": int(mi["matched_frames_le10"]) if mi else 0,
                "clip_duration_sec": c["clip_duration_sec"],
            })

        # Sınıf başına 5 rastgele doğrulama görseli üret (Madde 2)
        sample_k = min(5, len(raw_matched_for_verify))
        sampled_verify = rng.sample(raw_matched_for_verify, sample_k) if sample_k > 0 else []
        verify_png = os.path.join(verify_dir, f"{cls_key.replace(' ', '_')}_verify5.png")
        save_contact_sheet(sampled_verify, verify_png, cls_key)

        class_summary_rows.append({
            "class_id": class_id,
            "class_folder": cls_key,
            "raw_btc_count": len(raw_btc_entries),
            "raw_crawl_count": len(raw_crawl_entries),
            "total_clips": len(cls_clips),
            "matched_raw": n_matched_raw,
            "clustered_unmatched": n_clustered,
            "singleton_unmatched": n_singleton,
            "unique_groups": len(group_set),
        })
        print(
            f"[{c_idx:02d}/{len(all_classes)}] {cls_key:<22} | clips={len(cls_clips):3d} | "
            f"raw_match={n_matched_raw:3d} | cluster={n_clustered:2d} | singleton={n_singleton:2d} | "
            f"unique_groups={len(group_set):3d}",
            flush=True,
        )

    # CSV çıktıları
    clip_csv = os.path.join(out_dir, "clip_to_source.csv")
    with open(clip_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(clip_rows[0].keys()))
        w.writeheader()
        w.writerows(clip_rows)

    unmatched_csv = os.path.join(out_dir, "unmatched_by_class.csv")
    with open(unmatched_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(class_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(class_summary_rows)

    # Test örtüşme denetimi için pHash önbelleği kaydet
    clip_h_flat = np.concatenate(all_clip_hashes_list) if all_clip_hashes_list else np.zeros(0, dtype=np.uint64)
    clip_offsets = np.cumsum([0] + [len(h) for h in all_clip_hashes_list]).astype(np.int64)
    raw_h_flat = np.concatenate(all_raw_hashes_list) if all_raw_hashes_list else np.zeros(0, dtype=np.uint64)
    raw_offsets = np.cumsum([0] + [len(h) for h in all_raw_hashes_list]).astype(np.int64)
    np.savez_compressed(
        phash_cache_path,
        clip_hashes=clip_h_flat,
        clip_offsets=clip_offsets,
        clip_meta=np.array(all_clip_meta, dtype=str),
        raw_hashes=raw_h_flat,
        raw_offsets=raw_offsets,
        raw_meta=np.array(all_raw_meta, dtype=str),
    )

    tot_clips = sum(r["total_clips"] for r in class_summary_rows)
    tot_matched = sum(r["matched_raw"] for r in class_summary_rows)
    tot_clustered = sum(r["clustered_unmatched"] for r in class_summary_rows)
    tot_single = sum(r["singleton_unmatched"] for r in class_summary_rows)
    tot_groups = sum(r["unique_groups"] for r in class_summary_rows)
    print("=" * 85, flush=True)
    print(
        f"[OZET] Toplam Klip: {tot_clips} | Ham Eslesen: {tot_matched} (%{100*tot_matched/max(1,tot_clips):.1f}) | "
        f"Kume Eslesen: {tot_clustered} | Tekil (Singleton): {tot_single} | "
        f"Toplam Benzersiz Kaynak Grubu: {tot_groups}",
        flush=True,
    )
    print(f"[OK] Ciktilar: {clip_csv}, {unmatched_csv}, {phash_cache_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="pHash ile 10s klip -> ham kaynak video eşleştirme")
    parser.add_argument("--dataset-dir", default=r"C:\Users\Emre Durak\Desktop\spordataset")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "experiments", "asama2"))
    parser.add_argument(
        "--phash-cache",
        default=os.path.join(REPO_ROOT, "dataset_cache_v6", "phash_index.npz"),
    )
    parser.add_argument(
        "--verify-dir",
        default=os.path.join(REPO_ROOT, "experiments", "asama2", "verify_matches"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    match_all_clips(args.dataset_dir, args.out_dir, args.phash_cache, args.verify_dir, args.seed)


if __name__ == "__main__":
    main()
