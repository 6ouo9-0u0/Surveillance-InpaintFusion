"""
Clip-extension build for CDnet (2026-09-03), analogous to
build_shanghaitech_extended_clips.py: prepend real clean pre-roll from the
original CDNet2014 source sequence to each case's existing pristine/forged/
minimax_forged/mask.mp4, so downstream models have genuine clean-baseline
context instead of a window cropped tightly around the manipulation.

Does NOT touch originals in all_datasets_final/cdnet/ -- output goes to a new
dataset_add/cdnet_extended/<case>/ directory, same convention as shanghaitech.

canoe and fountain01 are SKIPPED here: they already got 100 frames of real
pre-roll via fix_cdnet_canoe_fountain01_splice.py (a bug fix, not this
extension pass) and already live in-place in all_datasets_final/cdnet/. This
script's PREROLL_LEN also =100 for consistency with that fix and with the
shanghaitech pilot.

Case name -> raw category/seq resolved via TRAIN_SEQ_TO_RAW / HELDOUT_SEQ_TO_RAW
(scripts_2026_07_28/consolidate_all_datasets.py). Suffixed case dirs
(e.g. baseline_PETS2006_s1000_e1100) embed their own forge_start/end in the
name; the 2 bare non-fixed cases (shadow_backdoor, dynamicBackground_overpass)
get their single known forge range from cdnet_forge_ranges.csv (hardcoded
below, each has exactly one row).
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
import re
import sys

import cv2

CDNET_ROOT = os.path.join(PROJECT_ROOT, "dataset99/CDnet_extracted/CDnet2014")
CASE_ROOT = os.path.join(PROJECT_ROOT, "all_datasets_final/cdnet")
OUT_ROOT = os.path.join(PROJECT_ROOT, "dataset_add/cdnet_extended")
PREROLL_LEN = 100

SKIP_CASES = {"dynamicBackground_canoe", "dynamicBackground_fountain01"}

# bare cases (no _sXXX_eYYY suffix) with a single known forge range,
# per cdnet_forge_ranges.csv -- not embedded in the directory name.
BARE_FORGE_RANGES = {
    "shadow_backdoor": (1360, 1993),
    "dynamicBackground_overpass": (2332, 2968),
}

TRAIN_SEQ_TO_RAW = {
    "baseline_PETS2006": "baseline/PETS2006", "dynamicBackground_canoe": "dynamicBackground/canoe",
    "dynamicBackground_fall": "dynamicBackground/fall", "dynamicBackground_fountain01": "dynamicBackground/fountain01",
    "dynamicBackground_fountain02": "dynamicBackground/fountain02", "dynamicBackground_overpass": "dynamicBackground/overpass",
    "shadow_backdoor": "shadow/backdoor", "shadow_busStation": "shadow/busStation",
    "shadow_copyMachine": "shadow/copyMachine", "shadow_cubicle": "shadow/cubicle",
    "shadow_peopleInShade": "shadow/peopleInShade",
}
HELDOUT_SEQ_TO_RAW = {
    "baseline_highway": "baseline/highway", "baseline_office": "baseline/office",
    "baseline_pedestrians": "baseline/pedestrians", "dynamicBackground_boats": "dynamicBackground/boats",
    "shadow_bungalows": "shadow/bungalows", "badWeather_blizzard": "badWeather/blizzard",
    "nightVideos_streetCornerAtNight": "nightVideos/streetCornerAtNight",
}
SEQ_TO_RAW = {**TRAIN_SEQ_TO_RAW, **HELDOUT_SEQ_TO_RAW}

SUFFIX_RE = re.compile(r"^(.*)_s(\d+)_e(\d+)$")


def resolve_case(case_dir):
    m = SUFFIX_RE.match(case_dir)
    if m:
        base, s, e = m.group(1), int(m.group(2)), int(m.group(3))
        return base, s, e
    if case_dir in BARE_FORGE_RANGES:
        s, e = BARE_FORGE_RANGES[case_dir]
        return case_dir, s, e
    return None, None, None


def read_all(path, target_hw=None):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if target_hw is not None and (f.shape[0], f.shape[1]) != target_hw:
            f = cv2.resize(f, (target_hw[1], target_hw[0]))
        frames.append(f)
    return frames


def read_cdnet_input_range(category, seq, first, last, target_hw):
    """first,last: 1-indexed inclusive CDNet frame numbers."""
    d = f"{CDNET_ROOT}/{category}/{seq}/input"
    frames = []
    for i in range(first, last + 1):
        p = f"{d}/in{i:06d}.jpg"
        f = cv2.imread(p)
        if f is None:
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
    case_dirs = sorted(
        d for d in os.listdir(CASE_ROOT)
        if os.path.isdir(f"{CASE_ROOT}/{d}") and not d.startswith("_")
        and d not in SKIP_CASES
    )
    print(f"{len(case_dirs)} cases to extend (skipping {len(SKIP_CASES)} already-fixed)", flush=True)

    n_ok, n_skip = 0, 0
    for case_dir in case_dirs:
        seq_key, forge_start, forge_end = resolve_case(case_dir)
        if seq_key is None or seq_key not in SEQ_TO_RAW:
            print(f"  {case_dir}: SKIPPED (cannot resolve category/seq)", flush=True)
            n_skip += 1
            continue
        category, seq = SEQ_TO_RAW[seq_key].split("/")

        preroll_last = forge_start - 1
        preroll_first = max(1, preroll_last - PREROLL_LEN + 1)
        n_preroll_avail = preroll_last - preroll_first + 1
        if n_preroll_avail < 10:
            print(f"  {case_dir}: SKIPPED (only {n_preroll_avail} pre-roll frames available)", flush=True)
            n_skip += 1
            continue

        out_dir = f"{OUT_ROOT}/{case_dir}"
        os.makedirs(out_dir, exist_ok=True)
        print(f"  {case_dir}: preroll [{preroll_first}:{preroll_last}] ({n_preroll_avail} frames)", flush=True)

        for fname in ["pristine.mp4", "forged.mp4", "minimax_forged.mp4", "mask.mp4"]:
            src_path = f"{CASE_ROOT}/{case_dir}/{fname}"
            if not os.path.exists(src_path):
                continue
            probe = cv2.VideoCapture(src_path)
            _, probe_frame = probe.read()
            if probe_frame is None:
                continue
            target_hw = probe_frame.shape[:2]

            existing_frames = read_all(src_path, target_hw)
            if fname == "mask.mp4":
                import numpy as np
                preroll_frames = [np.zeros((target_hw[0], target_hw[1], 3), dtype=np.uint8)
                                   for _ in range(n_preroll_avail)]
            else:
                preroll_frames = read_cdnet_input_range(category, seq, preroll_first, preroll_last, target_hw)

            new_frames = preroll_frames + existing_frames
            out_path = f"{out_dir}/{fname}"
            write_video(new_frames, out_path)
            print(f"    [{fname}] {len(preroll_frames)}+{len(existing_frames)}={len(new_frames)} frames", flush=True)
        n_ok += 1

    print(f"\nDONE: {n_ok} extended, {n_skip} skipped", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
