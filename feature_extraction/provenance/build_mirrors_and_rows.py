"""
Rebuilds the official 5-way pipeline's per-frame feature rows for the
extended clips (2026-09-04), reusing the EXACT same detector/blob/compression
code as the original pipeline (extract_features_codec_controlled.py +
extract_compression_features_codeccontrol.py), so the new rows are
schema-identical and directly mergeable into a copy of the final CSV.

Does NOT touch the official codec_controlled_datasets/ directory or the
official CSV -- mirrors go to codec_controlled_datasets_extended/, and rows
are cached per-video (resumable) before being assembled into a merge-ready
CSV by merge_csv.py.

case_name = "<group>_PRISTINE" / "_propainter" / "_minimax" -- EXACTLY the
historical naming convention (verified via group_key()'s suffix-stripping
regex in train_eval_bisfd_pooled_split.py), so these rows REPLACE the
existing rows for the same case in the final CSV rather than adding new
(dataset, group) keys -- split_manifest_70_15_15.json needs zero changes.

SBI gt_label deviates deliberately from the historical whole-file convention
(PRISTINE=0/forged=1 for every frame): the whole point of the pre-roll
extension is a genuine clean lead-in, so extended sbi rows use MASK-DERIVED
per-frame labels like every other domain -- pre-roll frames get gt_label=0
correctly, at the cost of an inconsistency with the original (un-extended)
42 sbi cases' labeling scheme. Documented, not silently inherited.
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
import subprocess
import sys
import time

import cv2

# modules from this repository (src/core, feature_extraction, feature_extraction/provenance)
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in ("src/core", "feature_extraction", "feature_extraction/provenance"):
    sys.path.insert(0, os.path.join(_REPO, _p))

import imageio_ffmpeg
from blob_concentration_feature import blob_scores_for_video
from compression_forensics_features import compression_scores_for_video

from enum_extended import enumerate_all

ROOT = PROJECT_ROOT
NEW_CODEC_ROOT = f"{ROOT}/codec_controlled_datasets_extended"
DETECTOR = os.path.join(_REPO, "feature_extraction", "blind_inpaint_detector_prev_warning_border.py")
SCRATCH = f"{ROOT}/scripts_2026_09_04/rebuild_5way_pipeline/detector_scratch"
ROW_CACHE_DIR = f"{ROOT}/scripts_2026_09_04/rebuild_5way_pipeline/row_cache"

FEATURE_KEYS = [
    "smooth_score", "score", "transition", "stable_score", "texture_loss", "raw_score",
    "rgb_prev", "gray_prev", "hp_prev", "edge_prev", "lap_prev", "stable",
    "hp_low", "lap_low", "dct_low", "cooccur",
]
COMP_KEYS = ["prnu_min", "prnu_mean", "block_max", "block_mean"]


def build_mirror(src_path, out_path):
    if os.path.exists(out_path):
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-i", src_path, "-r", "24", "-g", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed for {src_path}: {r.stderr[-1000:]}")


def run_detector(video_path, out_dir):
    csv_path = os.path.join(out_dir, "frame_scores.csv")
    if os.path.exists(csv_path):
        return csv_path
    os.makedirs(out_dir, exist_ok=True)
    r = subprocess.run(
        [sys.executable, DETECTOR, "--video", video_path, "--out_dir", out_dir],
        capture_output=True, text=True,
    )
    if not os.path.exists(csv_path):
        raise RuntimeError(f"detector failed for {video_path}:\n{r.stdout[-1000:]}\n{r.stderr[-1000:]}")
    return csv_path


def gt_from_mask_video(mask_path):
    cap = cv2.VideoCapture(mask_path)
    gt = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gt.append(1.0 if frame.max() > 0 else 0.0)
    return gt


def process_one(dataset, group, case_name, variant, video_path, mask_path):
    mirror_path = f"{NEW_CODEC_ROOT}/{dataset}/{case_name}.mp4"
    build_mirror(video_path, mirror_path)

    out_dir = f"{SCRATCH}/{dataset}__{case_name}"
    csv_path = run_detector(mirror_path, out_dir)
    with open(csv_path, encoding="utf-8-sig") as f:
        frame_rows = list(csv.DictReader(f))

    blob_scores = blob_scores_for_video(mirror_path)
    blob_by_frame = {j + 1: s for j, s in enumerate(blob_scores)}

    if variant == "pristine":
        n_frames_probe = cv2.VideoCapture(mirror_path)
        total = int(n_frames_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        gt_list = [0.0] * total
    else:
        gt_list = gt_from_mask_video(mask_path)

    comp_scores = compression_scores_for_video(mirror_path)
    n_comp = len(comp_scores["prnu_min"])

    rows = []
    for fr in frame_rows:
        frame_num = int(fr["frame"])
        if frame_num >= len(gt_list):
            continue
        row = {"case": case_name, "dataset": dataset, "frame": int(frame_num),
               "gt_label": float(gt_list[frame_num])}
        for k in FEATURE_KEYS:
            row[k] = float(fr.get(k, 0.0))
        row["blob_score"] = float(blob_by_frame.get(frame_num, 0.0))
        row["boundary_blur_score"] = 0.0
        comp_idx = frame_num - 1
        if 0 <= comp_idx < n_comp:
            for k in COMP_KEYS:
                row[k] = float(comp_scores[k][comp_idx])
        else:
            for k in COMP_KEYS:
                row[k] = 0.0
        rows.append(row)
    return rows


def main():
    os.makedirs(ROW_CACHE_DIR, exist_ok=True)
    all_items = enumerate_all()
    print(f"{len(all_items)} videos to process", flush=True)

    n_done, n_new, n_fail = 0, 0, 0
    for i, (dataset, group, case_name, variant, video_path, mask_path) in enumerate(all_items):
        cache_path = f"{ROW_CACHE_DIR}/{dataset}__{case_name}.json"
        if os.path.exists(cache_path):
            n_done += 1
            continue
        t0 = time.time()
        try:
            rows = process_one(dataset, group, case_name, variant, video_path, mask_path)
        except Exception as e:
            print(f"[{i+1}/{len(all_items)}] {case_name}: ERROR {e}", flush=True)
            n_fail += 1
            continue
        with open(cache_path, "w") as f:
            json.dump(rows, f)
        n_new += 1
        print(f"[{i+1}/{len(all_items)}] {case_name}: {len(rows)} rows "
              f"({time.time()-t0:.1f}s)", flush=True)

    print(f"\nDONE: {n_done} already cached, {n_new} newly processed, {n_fail} failed", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
