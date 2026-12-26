"""
Clip-extension build for SBI2015 (2026-09-03), analogous to
build_shanghaitech_extended_clips.py. Each case is a deterministic
non-overlapping 81-frame chop (CLIP_LEN in raw/dateset/split_frames_for_propainter.py)
of one of 8 raw sequences, so clip NN's pre-roll = frames [NN*81 - PREROLL_LEN : NN*81)
of the same sequence's sorted raw frame list (capped at PREROLL_LEN=100 for
consistency with the other 3 domains' extensions). Each sequence's own
_clip00 has zero pre-roll available and is skipped (8/42 cases, matches the
prior source-audit finding).

Source: codec_controlled_datasets/sbi/<seq>_clip<NN>_{PRISTINE,minimax,propainter}.mp4
(the codec-controlled data actually used by the pooled protocol) + masks from
newladata/SBI_masks/<seq>_clip<NN>_mask.mp4 (a separate directory, not
alongside the video variants). Raw pre-roll source: raw/dateset/<raw_dir>/
(sorted PNG frames; 2 sequences need the _extracted suffix).

Output: dataset_add/sbi_extended/<seq>_clip<NN>/ (pristine_extended.mp4,
minimax_extended.mp4, propainter_extended.mp4, mask_extended.mp4). Originals
untouched.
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

import glob
import os
import re

import cv2
import numpy as np

SRC_ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/sbi")
MASK_ROOT = os.path.join(PROJECT_ROOT, "newladata/SBI_masks")
RAW_ROOT = os.path.join(PROJECT_ROOT, "raw/dateset")
OUT_ROOT = os.path.join(PROJECT_ROOT, "dataset_add/sbi_extended")
CLIP_LEN = 81
PREROLL_LEN = 100

SEQ_RAW_DIR = {
    "Board": "Board", "Candela_m1.10": "Candela_m1.10", "CAVIAR1": "CAVIAR1",
    "CAVIAR2": "CAVIAR2", "CaVignal": "CaVignal", "HallAndMonitor": "HallAndMonitor",
    "HumanBody2": "HumanBody2_extracted", "IBMtest2": "IBMtest2_extracted",
}

CASE_RE = re.compile(r"^(.*)_clip(\d+)_PRISTINE\.mp4$")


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


def read_raw_range(seq, first, last, target_hw):
    """first,last: 0-indexed inclusive, into the sorted raw frame list."""
    raw_dir = f"{RAW_ROOT}/{SEQ_RAW_DIR[seq]}"
    all_files = sorted(glob.glob(f"{raw_dir}/*.png")) or sorted(glob.glob(f"{raw_dir}/*.jpg"))
    frames = []
    for p in all_files[first:last + 1]:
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
    cases = []
    for fname in sorted(os.listdir(SRC_ROOT)):
        m = CASE_RE.match(fname)
        if m:
            cases.append((m.group(1), int(m.group(2))))
    print(f"{len(cases)} cases found", flush=True)

    n_ok, n_skip = 0, 0
    for seq, clip_idx in cases:
        case_id = f"{seq}_clip{clip_idx:02d}"
        clip_start = clip_idx * CLIP_LEN
        preroll_last = clip_start - 1
        preroll_first = max(0, preroll_last - PREROLL_LEN + 1)
        n_preroll = preroll_last - preroll_first + 1
        if n_preroll < 10:
            print(f"  {case_id}: SKIPPED ({n_preroll} pre-roll frames available)", flush=True)
            n_skip += 1
            continue

        out_dir = f"{OUT_ROOT}/{case_id}"
        os.makedirs(out_dir, exist_ok=True)
        print(f"  {case_id}: preroll [{preroll_first}:{preroll_last}] ({n_preroll} frames)", flush=True)

        variant_map = {
            f"{case_id}_PRISTINE.mp4": ("pristine_extended.mp4", SRC_ROOT),
            f"{case_id}_minimax.mp4": ("minimax_extended.mp4", SRC_ROOT),
            f"{case_id}_propainter.mp4": ("propainter_extended.mp4", SRC_ROOT),
            f"{case_id}_mask.mp4": ("mask_extended.mp4", MASK_ROOT),
        }
        for src_fname, (out_fname, root) in variant_map.items():
            src_path = f"{root}/{src_fname}"
            if not os.path.exists(src_path):
                print(f"    [{src_fname}] not found, skipping", flush=True)
                continue
            probe = cv2.VideoCapture(src_path)
            _, probe_frame = probe.read()
            if probe_frame is None:
                continue
            target_hw = probe_frame.shape[:2]

            existing_frames = read_all(src_path, target_hw)
            if src_fname.endswith("_mask.mp4"):
                preroll_frames = [np.zeros((target_hw[0], target_hw[1], 3), dtype=np.uint8)
                                   for _ in range(n_preroll)]
            else:
                preroll_frames = read_raw_range(seq, preroll_first, preroll_last, target_hw)

            new_frames = preroll_frames + existing_frames
            write_video(new_frames, f"{out_dir}/{out_fname}")
            print(f"    [{out_fname}] {len(preroll_frames)}+{len(existing_frames)}={len(new_frames)} frames", flush=True)
        n_ok += 1

    print(f"\nDONE: {n_ok} extended, {n_skip} skipped (own-clip00, no pre-roll)", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
