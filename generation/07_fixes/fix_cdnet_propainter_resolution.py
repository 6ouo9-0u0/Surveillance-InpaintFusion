"""
CDnet's propainter videos are universally at 320x240 (ProPainter's own
internal working resolution) while pristine/minimax for the SAME case stay
at that case's true native resolution (8 distinct native resolutions found
across the 44 cdnet cases, e.g. 720x480, 720x576, 432x288, ...). Resizes
each case's propainter video UP to match its own pristine's native
resolution, same codec target as the rest of codec_controlled_datasets
(h264/crf23/24fps/GOP24, per build_codec_controlled_mirror.py), so all three
variants (pristine/propainter/minimax) of a case share one resolution.

Originals backed up to <case>_propainter_320x240_bak.mp4 before overwriting
(not deleted).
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
ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/cdnet")


def get_cases():
    fs = sorted(os.listdir(ROOT))
    cases = set()
    for f in fs:
        name = f.replace(".mp4", "")
        for suf in ["_propainter", "_minimax", "_PRISTINE"]:
            if name.endswith(suf):
                cases.add(name[: -len(suf)])
    return sorted(cases)


def resize_video(in_path, out_path, w, h):
    cmd = [FFMPEG, "-y", "-i", in_path, "-vf", f"scale={w}:{h}", "-r", "24", "-g", "24",
           "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed on {in_path}:\n{r.stderr[-1500:]}")


def main():
    cases = get_cases()
    n_fixed = n_skipped = 0
    for c in cases:
        pristine_path = f"{ROOT}/{c}_PRISTINE.mp4"
        prop_path = f"{ROOT}/{c}_propainter.mp4"
        if not (os.path.exists(pristine_path) and os.path.exists(prop_path)):
            print(f"[{c}] SKIP: missing pristine or propainter", flush=True)
            n_skipped += 1
            continue

        cap_p = cv2.VideoCapture(pristine_path)
        pw, ph = int(cap_p.get(3)), int(cap_p.get(4))
        cap_p.release()

        cap_f = cv2.VideoCapture(prop_path)
        fw, fh = int(cap_f.get(3)), int(cap_f.get(4))
        cap_f.release()

        if (pw, ph) == (fw, fh):
            print(f"[{c}] already matches ({pw}x{ph}), skipping", flush=True)
            n_skipped += 1
            continue

        bak_path = f"{ROOT}/{c}_propainter_{fw}x{fh}_bak.mp4"
        if not os.path.exists(bak_path):
            os.rename(prop_path, bak_path)
        else:
            os.remove(prop_path)  # bak already exists from a prior partial run

        print(f"[{c}] resizing propainter {fw}x{fh} -> {pw}x{ph}...", flush=True)
        resize_video(bak_path, prop_path, pw, ph)
        n_fixed += 1

    print(f"\nfixed={n_fixed} skipped={n_skipped}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
