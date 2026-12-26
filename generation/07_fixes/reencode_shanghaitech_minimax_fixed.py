"""
Propagates the fixed (24fps, correct frame count) raw minimax_forged.mp4 for
the 13 previously-broken ShanghaiTech cases (see
fix_shanghaitech_minimax_10fps_bug.py) into codec_controlled_datasets/
shanghaitech/<case>_minimax.mp4, using the EXACT same re-encode command as
build_codec_controlled_mirror.py (h264/crf23/24fps/GOP24), replacing the old
214-frame broken outputs. Old codec-controlled versions backed up first.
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

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RAW_ROOT = os.path.join(PROJECT_ROOT, "dataset_add/shanghaitech_testset")
CODEC_ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/shanghaitech")

CASES = ["scene01b", "scene02", "scene03b", "scene04", "scene05b", "scene06",
         "scene07b", "scene08b", "scene09", "scene10b", "scene11", "scene12b", "scene13b"]


def reencode(in_path, out_path):
    cmd = [FFMPEG, "-y", "-i", in_path, "-r", "24", "-g", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed on {in_path}:\n{r.stderr[-1500:]}")


def main():
    import cv2
    for c in CASES:
        raw_path = f"{RAW_ROOT}/{c}/minimax_forged.mp4"
        codec_path = f"{CODEC_ROOT}/{c}_minimax.mp4"
        bak_path = f"{CODEC_ROOT}/{c}_minimax_214frame_bak.mp4"

        if os.path.exists(codec_path) and not os.path.exists(bak_path):
            os.rename(codec_path, bak_path)

        print(f"[{c}] re-encoding fixed raw -> codec-controlled...", flush=True)
        reencode(raw_path, codec_path)

        cap = cv2.VideoCapture(codec_path)
        print(f"[{c}] DONE: frames={cap.get(cv2.CAP_PROP_FRAME_COUNT):.0f} fps={cap.get(cv2.CAP_PROP_FPS):.1f}", flush=True)

    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
