#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aşama 6 (Madde 6): Git deposunda katılımcı videosu, yüz içeren ekran görüntüsü
veya CSV/JSON dosyalarında kişisel veri / yerel kullanıcı yolu sızıntısı olup
olmadığını otomatik denetler.

Çıktı: experiments/asama6/privacy_audit.csv
"""

import argparse
import csv
import os
import re
import subprocess
from typing import List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v")
BAD_IMG_PAT = re.compile(r"(ekran\s*g[oö]r[uü]nt[uü]s[uü]|verify_matches)", re.IGNORECASE)
PII_PATH_PAT = re.compile(r"([A-Za-z]:\\Users\\|/Users/|/home/)", re.IGNORECASE)


def run_privacy_audit(out_csv: str) -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()

    # Tracked + experiments altındaki tüm dosyaları tara
    candidates = set(tracked)
    exp_root = os.path.join(REPO_ROOT, "experiments")
    if os.path.isdir(exp_root):
        for dp, _, fns in os.walk(exp_root):
            if "verify_matches" in dp:
                continue
            for fn in fns:
                rel = os.path.relpath(os.path.join(dp, fn), REPO_ROOT).replace("\\", "/")
                candidates.add(rel)

    video_hits = [p for p in sorted(candidates) if p.lower().endswith(VIDEO_EXTS)]
    face_img_hits = [p for p in sorted(candidates) if BAD_IMG_PAT.search(p)]

    pii_text_hits: List[Tuple[str, int]] = []
    for p in sorted(candidates):
        if not (p.startswith("experiments/") and (p.endswith(".csv") or p.endswith(".json") or p.endswith(".md"))):
            continue
        # asama1/veritabani_fark_notu.md gibi dokümanlar dışında CSV ve JSON'larda C:\Users geçmemeli
        if p.endswith(".md"):
            continue
        full_p = os.path.join(REPO_ROOT, p)
        if not os.path.isfile(full_p):
            continue
        txt = open(full_p, "r", encoding="utf-8", errors="ignore").read()
        matches = PII_PATH_PAT.findall(txt)
        if matches:
            pii_text_hits.append((p, len(matches)))

    rows = [
        ("tracked_video_files", len(video_hits), "PASS" if len(video_hits) == 0 else "FAIL", ";".join(video_hits)),
        ("tracked_face_or_verify_images", len(face_img_hits), "PASS" if len(face_img_hits) == 0 else "FAIL", ";".join(face_img_hits)),
        (
            "pii_local_paths_in_experiments_csv_json",
            len(pii_text_hits),
            "PASS" if len(pii_text_hits) == 0 else "FAIL",
            ";".join(f"{p}({c})" for p, c in pii_text_hits),
        ),
    ]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check_name", "violations", "status", "details"])
        w.writerows(rows)

    for name, cnt, status, det in rows:
        print(f"[{status}] {name}: {cnt} {det}")
    if any(r[2] == "FAIL" for r in rows):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gizlilik ve kişisel veri denetimi")
    parser.add_argument(
        "--out-csv",
        default=os.path.join(REPO_ROOT, "experiments", "asama6", "privacy_audit.csv"),
    )
    args = parser.parse_args()
    run_privacy_audit(args.out_csv)


if __name__ == "__main__":
    main()
