#!/usr/bin/env python
"""Frame-level feature extraction: video -> rows of data/features/frame_features.csv.

Steps (identical to the pipeline that produced the released feature table):
  1. codec normalisation: 24 fps, GOP 24, H.264 (libx264) CRF 23, yuv420p
  2. blind_inpaint_detector_prev_warning_border.py -> 16 per-frame forensic descriptors
  3. blob_concentration_feature.py               -> blob_score
  4. compression_forensics_features.py           -> PRNU (min/mean) and blockiness (max/mean)
  5. frame label from the object-removal mask video (any non-zero pixel -> 1);
     pristine videos (or no mask) -> all 0. Masks are used ONLY for labels.

The 30 clip-context statistics and the activity-signed variants are not stored;
they are computed at training time (src/data.py, src/core/train_eval_bisfd_pooled_split.py).

Usage
  # one video
  python feature_extraction/extract_features.py --video v.mp4 --dataset sbi --case scene01_propainter \
      --mask v_mask.mp4 --out rows.csv
  # a whole folder: <in_dir>/<dataset>/<case>.mp4 (+ optional <case>_mask.mp4)
  python feature_extraction/extract_features.py --in-dir my_videos --out my_features.csv
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from blob_concentration_feature import blob_scores_for_video  # noqa: E402
from compression_forensics_features import compression_scores_for_video  # noqa: E402

DETECTOR = os.path.join(HERE, "blind_inpaint_detector_prev_warning_border.py")
FEATURE_KEYS = ["smooth_score", "score", "transition", "stable_score", "texture_loss", "raw_score",
                "rgb_prev", "gray_prev", "hp_prev", "edge_prev", "lap_prev", "stable",
                "hp_low", "lap_low", "dct_low", "cooccur"]
COMP_KEYS = ["prnu_min", "prnu_mean", "block_max", "block_mean"]
COLUMNS = ["case", "dataset", "frame", "gt_label"] + FEATURE_KEYS + ["blob_score", "boundary_blur_score"] + COMP_KEYS


def normalize(src, dst):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", src, "-r", "24", "-g", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not os.path.exists(dst):
        raise RuntimeError(f"ffmpeg failed for {src}: {r.stderr[-1000:]}")


def run_detector(video, out_dir):
    out = os.path.join(out_dir, "frame_scores.csv")
    r = subprocess.run([sys.executable, DETECTOR, "--video", video, "--out_dir", out_dir],
                       capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError(f"detector failed for {video}:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    with open(out, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def labels_from_mask(mask_path, n_frames):
    if not mask_path:
        return [0.0] * (n_frames + 1)
    cap, gt = cv2.VideoCapture(mask_path), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gt.append(1.0 if fr.max() > 0 else 0.0)
    return gt


def extract(video, dataset, case, mask=None, already_normalized=False):
    with tempfile.TemporaryDirectory() as tmp:
        v = video
        if not already_normalized:
            v = os.path.join(tmp, "norm.mp4")
            normalize(video, v)
        frame_rows = run_detector(v, os.path.join(tmp, "det"))
        blob = {j + 1: s for j, s in enumerate(blob_scores_for_video(v))}
        comp = compression_scores_for_video(v)
        n_total = int(cv2.VideoCapture(v).get(cv2.CAP_PROP_FRAME_COUNT))
        gt = labels_from_mask(mask, n_total)
    rows = []
    for fr in frame_rows:
        t = int(fr["frame"])
        if t >= len(gt):
            continue
        row = {"case": case, "dataset": dataset, "frame": t, "gt_label": float(gt[t])}
        row.update({k: float(fr.get(k, 0.0)) for k in FEATURE_KEYS})
        row["blob_score"] = float(blob.get(t, 0.0))
        row["boundary_blur_score"] = 0.0
        ci = t - 1
        row.update({k: float(comp[k][ci]) if 0 <= ci < len(comp["prnu_min"]) else 0.0 for k in COMP_KEYS})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--dataset", default="custom")
    ap.add_argument("--case")
    ap.add_argument("--mask", default=None)
    ap.add_argument("--in-dir", help="<in_dir>/<dataset>/<case>.mp4 (+ <case>_mask.mp4)")
    ap.add_argument("--already-normalized", action="store_true",
                    help="skip re-encoding (e.g. for the released codec-controlled clips)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    jobs = []
    if a.in_dir:
        for ds in sorted(os.listdir(a.in_dir)):
            d = os.path.join(a.in_dir, ds)
            for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if fn.endswith(".mp4") and not fn.endswith("_mask.mp4"):
                    case = fn[:-4]
                    m = os.path.join(d, f"{case}_mask.mp4")
                    jobs.append((os.path.join(d, fn), ds, case, m if os.path.exists(m) else None))
    else:
        jobs.append((a.video, a.dataset, a.case or os.path.splitext(os.path.basename(a.video))[0], a.mask))

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for i, (v, ds, case, m) in enumerate(jobs):
            rows = extract(v, ds, case, m, a.already_normalized)
            w.writerows(rows)
            print(f"[{i + 1}/{len(jobs)}] {ds}/{case}: {len(rows)} frames", flush=True)


if __name__ == "__main__":
    main()
