"""
Fix a real data bug (2026-09-03), found as a side effect of the dataset-clip-
extension investigation: cdnet_dynamicBackground_canoe and
cdnet_dynamicBackground_fountain01's existing pristine/forged/mask.mp4 are
each a concatenation of 3 non-contiguous frame-index segments (leftover from
a pipeline that reused an output folder across multiple runs without
clearing it):
  canoe:      local [0:101]=original[1:101], [101:201]=original[300:400],
              [201:449]=original[840:1086]  (the REAL forge range, per
              cdnet_forge_ranges.csv: dynamicBackground,canoe,840,1086)
  fountain01: local [0:101]=original[1:101], [101:201]=original[300:400],
              [201:303]=original[676:776]   (real range: 676,776)

Verified: mask.mp4's positive (manipulated) pixels ONLY ever appear in
segment 3 (local index >=201) for both cases -- segments 1-2 are pure
leftover filler, not a real part of either the pristine or forged story.

Fix: DISCARD segments 1-2 entirely (don't trust their provenance). Rebuild
each file as:
  [clean pre-roll: 100 frames from the ORIGINAL CDNet2014 input/ directory,
   immediately preceding the true forge_start (frames [forge_start-100 :
   forge_start) -- same, unmanipulated footage for pristine AND forged
   variants, since nothing is manipulated there by definition]
  ++
  [segment 3 AS-IS from the current file: local frames 201: onward -- this
   IS the correctly-forged/masked content, only the leftover prefix was
   buggy, not this part]

Each output file keeps ITS OWN existing resolution/frame-count (which vary
slightly across pristine/forged/minimax_forged/mask for these two cases --
a pre-existing minor inconsistency, not introduced by this fix); only the
CDNet original input/ frames get resized to match per-file as needed.

Originals are backed up (never deleted) to <case>/_pre_splice_fix_backup/
before being overwritten.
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

import os
import shutil

import cv2
import numpy as np

CDNET_ROOT = os.path.join(PROJECT_ROOT, "dataset99/CDnet_extracted/CDnet2014")
CASE_ROOT = os.path.join(PROJECT_ROOT, "all_datasets_final/cdnet")

CASES = [
    # case_dir, category, seq, forge_start, forge_end (1-indexed, inclusive, per cdnet_forge_ranges.csv)
    ("dynamicBackground_canoe", "dynamicBackground", "canoe", 840, 1086),
    ("dynamicBackground_fountain01", "dynamicBackground", "fountain01", 676, 776),
]
SEG3_LOCAL_START = 201  # local frame index where the real (segment-3) content begins, both cases
PREROLL_LEN = 100


def read_all(path, target_hw=None, start=0):
    cap = cv2.VideoCapture(path)
    frames = []
    idx = 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if idx >= start:
            if target_hw is not None and (f.shape[0], f.shape[1]) != target_hw:
                f = cv2.resize(f, (target_hw[1], target_hw[0]))
            frames.append(f)
        idx += 1
    return frames


def read_cdnet_input_range(category, seq, first, last, target_hw, gray_as_bgr=False):
    """first,last: 1-indexed inclusive CDNet frame numbers."""
    d = f"{CDNET_ROOT}/{category}/{seq}/input"
    frames = []
    for i in range(first, last + 1):
        p = f"{d}/in{i:06d}.jpg"
        f = cv2.imread(p)
        if f is None:
            print(f"    WARNING: missing {p}", flush=True)
            continue
        if (f.shape[0], f.shape[1]) != target_hw:
            f = cv2.resize(f, (target_hw[1], target_hw[0]))
        frames.append(f)
    return frames


def write_video(frames, path, fps=24.0):
    if not frames:
        return False
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return True


def main():
    for case_dir, category, seq, forge_start, forge_end in CASES:
        print(f"\n=== {case_dir} ===", flush=True)
        case_path = f"{CASE_ROOT}/{case_dir}"
        backup_dir = f"{case_path}/_pre_splice_fix_backup"
        os.makedirs(backup_dir, exist_ok=True)

        preroll_first = max(1, forge_start - PREROLL_LEN)
        preroll_last = forge_start - 1
        print(f"  clean pre-roll: CDNet original frames [{preroll_first}:{preroll_last}] "
              f"({preroll_last - preroll_first + 1} frames)", flush=True)

        for fname in ["pristine.mp4", "forged.mp4", "minimax_forged.mp4", "mask.mp4"]:
            src_path = f"{case_path}/{fname}"
            if not os.path.exists(src_path):
                print(f"  [{fname}] not found, skipping", flush=True)
                continue

            probe = cv2.VideoCapture(src_path)
            _, probe_frame = probe.read()
            if probe_frame is None:
                print(f"  [{fname}] unreadable, skipping", flush=True)
                continue
            target_hw = probe_frame.shape[:2]

            seg3_frames = read_all(src_path, target_hw, start=SEG3_LOCAL_START)
            if fname == "mask.mp4":
                preroll_frames = [np.zeros((target_hw[0], target_hw[1], 3), dtype=np.uint8)
                                   for _ in range(preroll_last - preroll_first + 1)]
            else:
                preroll_frames = read_cdnet_input_range(category, seq, preroll_first, preroll_last, target_hw)

            new_frames = preroll_frames + seg3_frames
            shutil.copy2(src_path, f"{backup_dir}/{fname}")
            write_video(new_frames, src_path)
            print(f"  [{fname}] rebuilt: preroll={len(preroll_frames)} + segment3={len(seg3_frames)} "
                  f"= {len(new_frames)} total frames (was {int(probe.get(cv2.CAP_PROP_FRAME_COUNT))})", flush=True)

    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
