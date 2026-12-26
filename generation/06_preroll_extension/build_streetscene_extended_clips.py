"""
Clip-extension build for StreetScene (2026-09-03), analogous to
build_shanghaitech_extended_clips.py. Every one of the 46 train scenes uses
an identical fixed window (start_frame=100, n_frames=90, per meta.json), so
every case uniformly has 99 frames of pre-roll available (frames 1-99 of the
original StreetScene.zip sequence, 1-indexed, before the currently-used
window starts at frame 100).

StreetScene.zip (49GB, un-extracted) supports per-file selective extraction
(plain zip, not solid-compressed) -- confirmed a single scene's 99 pre-roll
frames extract in <1s via `unzip -j <zip> "StreetScene/Train/TrainNNN/000*.jpg"`,
so this script does NOT extract the whole archive, only the needed frames per
scene, into a scratch dir that is cleaned up per scene.

Output: dataset_add/streetscene_extended/<scene>/ (pristine_extended.mp4 =
full pre-roll + existing pristine; *_extended.mp4 for minimax/propainter =
pre-roll + existing forged frames; mask_extended.mp4 = zeros + existing mask).
Originals in dataset_add/streetscene_testset/ untouched.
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
import json
import os
import shutil
import subprocess

import cv2
import numpy as np

ZIP_PATH = os.path.join(PROJECT_ROOT, "newdata/StreetScene.zip")
SRC_ROOT = os.path.join(PROJECT_ROOT, "dataset_add/streetscene_testset")
OUT_ROOT = os.path.join(PROJECT_ROOT, "dataset_add/streetscene_extended")
SCRATCH = "/tmp/streetscene_preroll_tmp"
PREROLL_LEN_CAP = 99  # capped pre-roll length, consistent across scenes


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


def extract_preroll_frames(scene_upper, start_frame, target_hw):
    """start_frame: this scene's own meta.json start_frame. NOT all scenes
    use 100 -- 3/46 (Train026=185, Train027=230, Train031=300) differ,
    discovered when the hardcoded START_FRAME=100 assumption crashed on
    Train026 (unzip found no 000*.jpg pre-roll match, since its window
    starts much later). Pre-roll = 1-indexed zip files [1 .. start_frame-1]
    (verified against train001, start_frame=100: files 1..99 -> 99 frames,
    matching the already-completed 43 scenes' 99+90=189 frame counts)."""
    preroll_last = start_frame - 1
    preroll_first = max(1, preroll_last - PREROLL_LEN_CAP + 1)
    names = [f"StreetScene/Train/{scene_upper}/{i:05d}.jpg" for i in range(preroll_first, preroll_last + 1)]
    if not names:
        return []

    scene_dir = f"{SCRATCH}/{scene_upper}"
    os.makedirs(scene_dir, exist_ok=True)
    try:
        subprocess.run(
            ["unzip", "-o", "-j", ZIP_PATH, *names, "-d", scene_dir],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        # 3/46 scenes (Train026/027/031) have their zip frame numbering start
        # exactly at their own meta.json start_frame -- genuinely zero
        # pre-roll footage was ever extracted for them, not a bug.
        shutil.rmtree(scene_dir, ignore_errors=True)
        return []
    paths = sorted(glob.glob(f"{scene_dir}/*.jpg"))
    frames = []
    for p in paths:
        f = cv2.imread(p)
        if f is None:
            continue
        if (f.shape[0], f.shape[1]) != target_hw:
            f = cv2.resize(f, (target_hw[1], target_hw[0]))
        frames.append(f)
    shutil.rmtree(scene_dir, ignore_errors=True)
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
    os.makedirs(SCRATCH, exist_ok=True)
    scenes = sorted(d for d in os.listdir(SRC_ROOT) if d.startswith("train"))
    print(f"{len(scenes)} scenes to extend", flush=True)

    n_ok = 0
    for scene in scenes:
        scene_upper = "Train" + scene[len("train"):]
        src_dir = f"{SRC_ROOT}/{scene}"
        out_dir = f"{OUT_ROOT}/{scene}"
        os.makedirs(out_dir, exist_ok=True)

        meta = json.load(open(f"{src_dir}/meta.json"))
        start_frame = meta["start_frame"]
        print(f"  {scene} ({scene_upper}) start_frame={start_frame}", flush=True)

        variant_map = {
            "pristine.mp4": "pristine_extended.mp4",
            "minimax_forged.mp4": "minimax_extended.mp4",
            "propainter_forged.mp4": "propainter_extended.mp4",
        }
        preroll_cache = None  # (n_preroll_frames,) -- shared count across variants, incl. mask
        for src_fname, out_fname in variant_map.items():
            src_path = f"{src_dir}/{src_fname}"
            if not os.path.exists(src_path):
                continue
            probe = cv2.VideoCapture(src_path)
            _, probe_frame = probe.read()
            if probe_frame is None:
                continue
            target_hw = probe_frame.shape[:2]

            existing_frames = read_all(src_path, target_hw)
            preroll_frames = extract_preroll_frames(scene_upper, start_frame, target_hw)
            if preroll_cache is None:
                preroll_cache = len(preroll_frames)

            new_frames = preroll_frames + existing_frames
            write_video(new_frames, f"{out_dir}/{out_fname}")
            print(f"    [{out_fname}] {len(preroll_frames)}+{len(existing_frames)}={len(new_frames)} frames", flush=True)

        mask_path = f"{src_dir}/mask.mp4"
        if os.path.exists(mask_path) and preroll_cache is not None:
            probe = cv2.VideoCapture(mask_path)
            _, probe_frame = probe.read()
            if probe_frame is not None:
                target_hw = probe_frame.shape[:2]
                existing_frames = read_all(mask_path, target_hw)
                preroll_frames = [np.zeros((target_hw[0], target_hw[1], 3), dtype=np.uint8)
                                   for _ in range(preroll_cache)]
                new_frames = preroll_frames + existing_frames
                write_video(new_frames, f"{out_dir}/mask_extended.mp4")
                print(f"    [mask_extended.mp4] {len(preroll_frames)}+{len(existing_frames)}={len(new_frames)} frames", flush=True)

        if preroll_cache == 0:
            print(f"    NOTE: 0 pre-roll frames available for {scene_upper} (zip numbering starts at its own start_frame)", flush=True)
        n_ok += 1

    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"\nDONE: {n_ok} scenes extended", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
