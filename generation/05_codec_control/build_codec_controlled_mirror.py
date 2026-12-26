"""
Codec-control experiment, Condition B: re-encode every video used anywhere in
the LODO pool (LASIESTA, CDnet train+heldout, ShanghaiTech, StreetScene) to
one identical target (h264, CRF23, 24fps, GOP=24, yuv420p) into a parallel
mirror tree, so any AUC difference vs Condition A (current, mixed-codec
originals) isolates the effect of codec/fps/GOP alone.

Motivation: found 2026-08-01 that pristine.mp4 is mostly written via
cv2.VideoWriter(fourcc="mp4v" -> reported as FMP4) while forged videos
(ProPainter's own writer, MiniMax's export_to_video) are h264 -- a partial
but pervasive confound across every domain in this project (see memory
project_codec_confound_finding.md). This does not touch content/labels at
all, only the container/codec of each existing video.

Layout: CODEC_ROOT/<dataset>/<case>.mp4 -- flat, since `case` is already a
unique identifier within a dataset for every row in bisfd.load_pool().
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
import sys

# modules from this repository (src/core, feature_extraction, feature_extraction/provenance)
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in ("src/core", "feature_extraction", "feature_extraction/provenance"):
    sys.path.insert(0, os.path.join(_REPO, _p))

import imageio_ffmpeg

import train_eval_bisfd_pooled_split as bisfd
import forensic_map_encoder_model_a as fmea

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
CODEC_ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets")


def reencode(in_path, out_path):
    if os.path.exists(out_path):
        return
    cmd = [FFMPEG, "-y", "-i", in_path, "-r", "24", "-g", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed on {in_path}:\n{r.stderr[-1500:]}")


def main():
    rows = bisfd.load_pool()
    by_case = bisfd.cw.rows_by_case(rows)
    print(f"total cases to mirror: {len(by_case)}", flush=True)

    n_done = n_skip = n_err = 0
    for i, (case, case_rows) in enumerate(sorted(by_case.items())):
        dataset = case_rows[0]["dataset"]
        out_dir = f"{CODEC_ROOT}/{dataset}"
        os.makedirs(out_dir, exist_ok=True)
        out_path = f"{out_dir}/{case}.mp4"
        if os.path.exists(out_path):
            n_skip += 1
            continue
        try:
            in_path = fmea.resolve_video_path(case, dataset)
            reencode(in_path, out_path)
            n_done += 1
        except Exception as e:
            print(f"  [{case}] ERROR: {e}", flush=True)
            n_err += 1
        if (i + 1) % 30 == 0:
            print(f"  progress {i+1}/{len(by_case)} (done={n_done} skip={n_skip} err={n_err})", flush=True)

    print(f"\nmirror build done: {n_done} re-encoded, {n_skip} already existed, {n_err} errors", flush=True)
    print("ALL_MIRROR_DONE", flush=True)


if __name__ == "__main__":
    main()
