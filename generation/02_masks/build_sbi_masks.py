"""
Builds mask.mp4 for each of the 42 SBI codec-controlled cases, using SBI2015's
own official per-frame GT segmentation masks (found at
raw/dateset/<seq>_masks/<seq>_%06d.png) and the exact CLIP_LEN=81 sequential
windowing scheme discovered in raw/dateset/split_frames_for_propainter.py
(clip00 = frames[0:81], clip01 = frames[81:162], ...).

Output: newladata/SBI_masks/<seq>_clip<NN>_mask.mp4 (grayscale-in-RGB, nonzero
= foreground/object, matching every other domain's mask.mp4 convention),
re-encoded to the project's standard codec spec (h264/crf23/24fps/GOP24).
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
import subprocess

import cv2
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RAW_ROOT = os.path.join(PROJECT_ROOT, "raw/dateset")
OUT_ROOT = os.path.join(PROJECT_ROOT, "newladata/SBI_masks")
CODEC_SBI_ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/sbi")
CLIP_LEN = 81

# maps each SBI "seq" name to its masks folder (folder-name inconsistencies noted)
SEQ_MASK_DIRS = {
    "Board": "Board_masks",
    "Candela_m1.10": "Candela_m1.10_masks",
    "CAVIAR1": "CAVIAR1_masks",
    "CAVIAR2": "CAVIAR2_masks",
    "CaVignal": "CaVignal_masks",
    "HallAndMonitor": "HallAndMonitor_masks",
    "HumanBody2": "HumanBody2_masks",
    "IBMtest2": "IBMtest2_masks",
}


def find_seq_and_clip_idx(case_name):
    """case_name like 'Board_clip00' -> ('Board', 0). Handles 'Candela_m1.10_clip00' too
    (seq itself contains an underscore)."""
    for seq in SEQ_MASK_DIRS:
        prefix = f"{seq}_clip"
        if case_name.startswith(prefix):
            idx = int(case_name[len(prefix):])
            return seq, idx
    raise ValueError(f"unrecognized case name: {case_name}")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    # discover all sbi cases from the codec-controlled folder
    files = sorted(f for f in os.listdir(CODEC_SBI_ROOT) if f.endswith("_PRISTINE.mp4"))
    cases = [f[: -len("_PRISTINE.mp4")] for f in files]
    print(f"total sbi cases: {len(cases)}", flush=True)

    n_ok, n_fail = 0, 0
    for case in cases:
        try:
            seq, idx = find_seq_and_clip_idx(case)
        except ValueError as e:
            print(f"  [{case}] SKIP: {e}", flush=True)
            n_fail += 1
            continue

        mask_dir = f"{RAW_ROOT}/{SEQ_MASK_DIRS[seq]}"
        if not os.path.isdir(mask_dir):
            print(f"  [{case}] SKIP: mask dir not found ({mask_dir})", flush=True)
            n_fail += 1
            continue

        mask_files = sorted(os.listdir(mask_dir))
        start = idx * CLIP_LEN
        end = min(start + CLIP_LEN, len(mask_files))
        clip_masks = mask_files[start:end]
        if not clip_masks:
            print(f"  [{case}] SKIP: no mask files in range [{start}:{end}]", flush=True)
            n_fail += 1
            continue

        # cross-check against the codec-controlled pristine's frame count
        pristine_path = f"{CODEC_SBI_ROOT}/{case}_PRISTINE.mp4"
        cap = cv2.VideoCapture(pristine_path)
        n_pristine_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(3)), int(cap.get(4))
        cap.release()

        n_masks = len(clip_masks)
        if n_masks != n_pristine_frames:
            print(f"  [{case}] WARNING: mask count {n_masks} != pristine frame count {n_pristine_frames} "
                  f"(will use min)", flush=True)

        n_use = min(n_masks, n_pristine_frames)

        raw_mask_video = f"{OUT_ROOT}/{case}_mask_raw.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(raw_mask_video, fourcc, 24.0, (w, h))
        for mf in clip_masks[:n_use]:
            img = cv2.imread(f"{mask_dir}/{mf}", cv2.IMREAD_GRAYSCALE)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
            vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        vw.release()

        out_path = f"{OUT_ROOT}/{case}_mask.mp4"
        cmd = [FFMPEG, "-y", "-i", raw_mask_video, "-r", "24", "-g", "24", "-c:v", "libx264",
               "-crf", "23", "-pix_fmt", "yuv420p", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        os.remove(raw_mask_video)
        if r.returncode != 0 or not os.path.exists(out_path):
            print(f"  [{case}] FFMPEG FAILED: {r.stderr[-500:]}", flush=True)
            n_fail += 1
            continue

        n_ok += 1
        if n_ok % 10 == 0:
            print(f"  ... {n_ok} masks built", flush=True)

    print(f"\nbuilt {n_ok} masks, {n_fail} failed", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
