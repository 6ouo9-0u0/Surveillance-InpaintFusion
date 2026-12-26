"""
Re-extracts LGBM features (base + compression/PRNU) for the 35 cdnet
propainter case-variants whose forensic map/prnu/block features were
computed from the buggy 320x240 clip -- see the collaborator's 2026-09-22
report: their bicubic upscale fixed the VIDEO (propainter now matches
pristine's native resolution in all 42 cdnet cases), but the extended
features CSV still holds values extracted from the old 320x240 source, so
prnu/block (resolution-sensitive) are stale for these 35.

This script builds its OWN bicubic upscale (doesn't wait for their file
transfer) using the exact same target: each case's pristine.mp4 resolution,
mp4v codec (matching the sibling pristine/minimax/mask files in the same
extended folder, per the collaborator's reasoning: mixing h264-for-forged
with mp4v-for-everything-else inside one case is its own shortcut -- their
own control experiment found -0.04 AUC on TempFreq from codec alone).

Pipeline per case (reusing feature_extraction_extended_2026-09-05/build_mirrors_and_rows.py's
process_one() UNCHANGED, so the schema is identical to every other row in
the official CSV):
  1. bicubic-upscale forged.mp4 (320x240) -> pristine's native resolution, mp4v
  2. process_one() re-encodes that to h264/crf23/24fps/gop24 (its own build_mirror
     step) and runs blind_inpaint_detector_prev_warning_border.py +
     blob_scores_for_video + compression_scores_for_video on the result
  3. new rows REPLACE the old rows for these 35 (dataset=cdnet, case=<group>_propainter)
     in a fresh copy of the official EXTENDED csv

Stale mirror/detector-scratch/row-cache entries for these 35 case_names are
deleted first so build_mirrors_and_rows.py's existence-check caching doesn't
silently reuse the old 320x240-derived results.
"""

# --- path configuration (see generation/README.md, "Paths") ---------------
import os


def _root(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set the {name} environment variable (see generation/README.md, 'Paths').")
    return value


PROJECT_ROOT = _root("PROJECT_ROOT")
# --------------------------------------------------------------------------

import csv
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np

# modules from this repository (src/core, feature_extraction, feature_extraction/provenance)
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in ("src/core", "feature_extraction", "feature_extraction/provenance"):
    sys.path.insert(0, os.path.join(_REPO, _p))

from build_mirrors_and_rows import process_one, NEW_CODEC_ROOT, SCRATCH  # noqa: E402

ROOT = PROJECT_ROOT
OFFICIAL_CSV = f"{ROOT}/outputs_combined_lasiesta_static/feature_context_report/blob_features/all_domains_codeccontrol_with_compression_rows_EXTENDED.csv"
OUT_CSV = f"{ROOT}/outputs_combined_lasiesta_static/feature_context_report/blob_features/all_domains_codeccontrol_with_compression_rows_EXTENDED_cdnetfix.csv"
UPSCALE_DIR = f"{ROOT}/dataset_add/cdnet_resolution_fixed_2026-09-22"

# (extended-root, group) pairs for all 35 mismatched propainter cases, from the
# 2026-09-22 audit (dataset_add/cdnet_extended + dataset_add/cdnet_heldout_extended,
# forged.mp4 dims vs pristine.mp4 dims).
CASES = [
    ("cdnet_extended", "baseline_PETS2006_s1000_e1100"),
    ("cdnet_extended", "baseline_PETS2006_s300_e400"),
    ("cdnet_extended", "baseline_PETS2006_s700_e800"),
    ("cdnet_extended", "dynamicBackground_fall_s1465_e1565"),
    ("cdnet_extended", "dynamicBackground_fall_s2500_e2600"),
    ("cdnet_extended", "dynamicBackground_fall_s3500_e3600"),
    ("cdnet_extended", "dynamicBackground_fountain02_s1222_e1322"),
    ("cdnet_extended", "dynamicBackground_fountain02_s656_e756"),
    ("cdnet_extended", "shadow_busStation_s1000_e1100"),
    ("cdnet_extended", "shadow_busStation_s300_e400"),
    ("cdnet_extended", "shadow_busStation_s700_e800"),
    ("cdnet_extended", "shadow_copyMachine_s1500_e1600"),
    ("cdnet_extended", "shadow_copyMachine_s2800_e2900"),
    ("cdnet_extended", "shadow_copyMachine_s500_e600"),
    ("cdnet_extended", "shadow_cubicle_s1132_e1232"),
    ("cdnet_extended", "shadow_cubicle_s2800_e2900"),
    ("cdnet_extended", "shadow_cubicle_s6000_e6100"),
    ("cdnet_extended", "shadow_peopleInShade_s1000_e1100"),
    ("cdnet_extended", "shadow_peopleInShade_s285_e385"),
    ("cdnet_extended", "shadow_peopleInShade_s700_e800"),
    ("cdnet_heldout_extended", "badWeather_blizzard_s2000_e2100"),
    ("cdnet_heldout_extended", "badWeather_blizzard_s3200_e3300"),
    ("cdnet_heldout_extended", "badWeather_blizzard_s900_e1000"),
    ("cdnet_heldout_extended", "baseline_office_s1200_e1300"),
    ("cdnet_heldout_extended", "baseline_office_s1800_e1900"),
    ("cdnet_heldout_extended", "baseline_office_s582_e682"),
    ("cdnet_heldout_extended", "baseline_pedestrians_s302_e402"),
    ("cdnet_heldout_extended", "baseline_pedestrians_s600_e700"),
    ("cdnet_heldout_extended", "baseline_pedestrians_s900_e1000"),
    ("cdnet_heldout_extended", "nightVideos_streetCornerAtNight_s1500_e1600"),
    ("cdnet_heldout_extended", "nightVideos_streetCornerAtNight_s2500_e2600"),
    ("cdnet_heldout_extended", "nightVideos_streetCornerAtNight_s857_e957"),
    ("cdnet_heldout_extended", "shadow_bungalows_s1400_e1500"),
    ("cdnet_heldout_extended", "shadow_bungalows_s348_e448"),
    ("cdnet_heldout_extended", "shadow_bungalows_s900_e1000"),
]


def upscale_bicubic_mp4v(src_path, dst_path, target_w, target_h):
    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_path, fourcc, fps, (target_w, target_h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        writer.write(resized)
        n += 1
    cap.release()
    writer.release()
    return n


def clear_stale(case_name):
    mirror = f"{NEW_CODEC_ROOT}/cdnet/{case_name}.mp4"
    if os.path.exists(mirror):
        os.remove(mirror)
    scratch_dir = f"{SCRATCH}/cdnet__{case_name}"
    if os.path.isdir(scratch_dir):
        shutil.rmtree(scratch_dir)


def main():
    os.makedirs(UPSCALE_DIR, exist_ok=True)
    new_rows_by_case = {}
    t_start = time.time()

    for i, (ext_root, group) in enumerate(CASES):
        case_name = f"{group}_propainter"
        gdir = f"{ROOT}/dataset_add/{ext_root}/{group}"
        src = f"{gdir}/forged.mp4"
        pristine = f"{gdir}/pristine.mp4"
        mask = f"{gdir}/mask.mp4"

        cap_p = cv2.VideoCapture(pristine)
        pw, ph = int(cap_p.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_p.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_p.release()

        upscaled_path = f"{UPSCALE_DIR}/{case_name}.mp4"
        if not os.path.exists(upscaled_path):
            n_frames = upscale_bicubic_mp4v(src, upscaled_path, pw, ph)
        else:
            n_frames = None

        clear_stale(case_name)

        t0 = time.time()
        try:
            rows = process_one("cdnet", group, case_name, "propainter", upscaled_path, mask)
        except Exception as e:
            print(f"[{i+1}/{len(CASES)}] {case_name}: ERROR {e}", flush=True)
            continue
        new_rows_by_case[case_name] = rows
        print(f"[{i+1}/{len(CASES)}] {case_name}: upscaled_to={pw}x{ph} "
              f"n_frames={n_frames} -> {len(rows)} feature rows ({time.time()-t0:.1f}s)", flush=True)

    print(f"\nfeature re-extraction done for {len(new_rows_by_case)}/{len(CASES)} cases "
          f"in {time.time()-t_start:.0f}s", flush=True)

    # ---- merge into a fresh copy of the official EXTENDED csv ----
    with open(OFFICIAL_CSV, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        old_rows = list(reader)

    fix_case_names = set(new_rows_by_case.keys())
    kept = [r for r in old_rows if not (r["dataset"] == "cdnet" and r["case"] in fix_case_names)]
    n_removed = len(old_rows) - len(kept)

    added = []
    for case_name, rows in new_rows_by_case.items():
        for r in rows:
            out_row = {k: r.get(k, "") for k in fieldnames}
            added.append(out_row)

    all_rows = kept + added
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    print(f"old total rows: {len(old_rows)}  removed(stale cdnet propainter, 35 cases): {n_removed}  "
          f"added(re-extracted): {len(added)}  new total: {len(all_rows)}", flush=True)
    print(f"wrote {OUT_CSV}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
