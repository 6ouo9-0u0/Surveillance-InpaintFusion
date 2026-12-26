"""
Shanghaitech clip extension pilot (2026-09-03), per user's request to fix the
"clip is cropped too tight around the manipulation, no clean baseline"
problem found in the diagnostic-case audit -- prepends REAL clean pre-roll
footage from the SAME original source video (not a separately-encoded
pristine.mp4, which risks a file-switch confound -- already measured as a
small but real effect for LASIESTA) to each of shanghaitech's 21 groups.

Every shanghaitech case's meta.json records source_video (a long .avi, 500-
900+ frames) + start_frame=100 -- i.e. the currently-used 90-frame clip is
literally source_video[100:190]. Frames [0:100] of that SAME .avi were never
used and are genuine continuous camera footage immediately preceding the
manipulated window -- no manipulation there (confirmed: frame 100 is exactly
where the existing clip begins).

Output per group (written to dataset_add/shanghaitech_extended/<group>/):
  pristine_extended.mp4   = source[0:start_frame+n_frames] entirely (source
                             is unmanipulated throughout, so no file-switch
                             at all for this variant)
  <variant>_extended.mp4  = source[0:start_frame] (clean pre-roll) ++
                             existing <variant>_forged.mp4 frames (already
                             manipulated) -- ONE file-switch point, exactly
                             at the manipulation boundary (frame=start_frame),
                             not confound-free but confined to a single,
                             semantically-meaningful transition instead of
                             smeared across the whole clip
  mask_extended.mp4       = zeros[0:start_frame] ++ existing mask frames

All frames resized to match the EXISTING variant video's own resolution
(read from propainter_forged.mp4) so the extension is consistent with
whatever resize/crop the original dataset-prep pipeline already applied.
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

import json
import os

import cv2
import numpy as np

BASE = os.path.join(PROJECT_ROOT, "dataset_add/shanghaitech_testset")
OUT_BASE = os.path.join(PROJECT_ROOT, "dataset_add/shanghaitech_extended")


def read_all(path, target_hw=None, max_frames=None):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        if max_frames is not None and len(frames) >= max_frames:
            break
        ret, f = cap.read()
        if not ret:
            break
        if target_hw is not None and (f.shape[0], f.shape[1]) != target_hw:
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
    groups = sorted(os.listdir(BASE))
    print(f"found {len(groups)} groups: {groups}", flush=True)

    summary = []
    for g in groups:
        meta_path = f"{BASE}/{g}/meta.json"
        if not os.path.exists(meta_path):
            print(f"[{g}] SKIP (no meta.json)", flush=True)
            continue
        meta = json.load(open(meta_path))
        src = meta.get("source_video")
        start_frame = meta.get("start_frame")
        n_frames = meta.get("n_frames")
        if not src or start_frame is None or not os.path.exists(src):
            print(f"[{g}] SKIP (missing source_video/start_frame or file not found: {src})", flush=True)
            continue

        propainter_path = f"{BASE}/{g}/propainter_forged.mp4"
        if not os.path.exists(propainter_path):
            print(f"[{g}] SKIP (no propainter_forged.mp4)", flush=True)
            continue
        probe = cv2.VideoCapture(propainter_path)
        _, probe_frame = probe.read()
        if probe_frame is None:
            print(f"[{g}] SKIP (propainter_forged.mp4 unreadable)", flush=True)
            continue
        target_hw = probe_frame.shape[:2]

        preroll = read_all(src, target_hw, max_frames=start_frame)
        if len(preroll) < start_frame:
            print(f"[{g}] WARNING: only got {len(preroll)}/{start_frame} pre-roll frames", flush=True)
        n_pre = len(preroll)

        out_dir = f"{OUT_BASE}/{g}"
        os.makedirs(out_dir, exist_ok=True)

        # 1. pristine_extended: entire source[0 : start_frame+n_frames], no switch at all
        full_pristine = read_all(src, target_hw, max_frames=start_frame + n_frames)
        write_video(full_pristine, f"{out_dir}/pristine_extended.mp4")

        # 2/3. minimax/propainter extended: preroll (clean) ++ existing forged frames
        mask_frames = read_all(f"{BASE}/{g}/mask.mp4", target_hw)
        zero_mask = [np.zeros_like(mask_frames[0]) for _ in range(n_pre)]
        write_video(zero_mask + mask_frames, f"{out_dir}/mask_extended.mp4")

        for variant in ["minimax", "propainter"]:
            variant_path = f"{BASE}/{g}/{variant}_forged.mp4"
            if not os.path.exists(variant_path):
                continue
            forged_frames = read_all(variant_path, target_hw)
            write_video(preroll + forged_frames, f"{out_dir}/{variant}_extended.mp4")

        total_len = n_pre + len(mask_frames)
        print(f"[{g}] OK: pre-roll={n_pre} existing={len(mask_frames)} total_extended={total_len} "
              f"(source={os.path.basename(src)})", flush=True)
        summary.append((g, n_pre, len(mask_frames), total_len))

    print("\n" + "=" * 90)
    print(f"=== DONE: {len(summary)}/{len(groups)} groups extended ===")
    for g, npre, nexist, ntot in summary:
        print(f"  {g:12s} pre-roll={npre:3d} existing={nexist:3d} total={ntot:3d}")
    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
