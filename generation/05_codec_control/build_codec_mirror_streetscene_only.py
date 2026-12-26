"""
SAFE, streetscene-only version of build_codec_controlled_mirror.py.

Found 2026-08-10: bisfd.load_pool() reads LASIESTA from the OLD/STALE
frame_feature_training_table_with_boundary.csv (90-case, suffix-less names
like "LAS_I_BS_01"), which was never updated when LASIESTA was replaced with
the new 48-case suffix-based data earlier this session. Running the original
build_codec_controlled_mirror.py (which iterates bisfd.load_pool() in full)
wrote 90 stray old-scheme mirror files into codec_controlled_datasets/lasiesta/
(caught and deleted before any damage to the real 144 current files, which
use a different _PRISTINE/_propainter/_minimax naming and were never
overwritten). This script sidesteps the bug entirely by filtering the pool
to dataset=="streetscene" ONLY before mirroring -- streetscene's own source
(streetscene_rows_with_boundary.csv) is NOT affected by the stale-LASIESTA
issue.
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
    rows = [r for r in rows if r["dataset"] == "streetscene"]
    by_case = bisfd.cw.rows_by_case(rows)
    print(f"total streetscene cases to mirror: {len(by_case)}", flush=True)

    n_done = n_skip = n_err = 0
    for i, (case, case_rows) in enumerate(sorted(by_case.items())):
        dataset = case_rows[0]["dataset"]
        assert dataset == "streetscene"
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
        if (i + 1) % 20 == 0:
            print(f"  progress {i+1}/{len(by_case)} (done={n_done} skip={n_skip} err={n_err})", flush=True)

    print(f"\nmirror build done: {n_done} re-encoded, {n_skip} already existed, {n_err} errors", flush=True)
    print("ALL_MIRROR_DONE", flush=True)


if __name__ == "__main__":
    main()
