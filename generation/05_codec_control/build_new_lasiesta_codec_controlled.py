"""
Replaces codec_controlled_datasets/lasiesta (old 90-case, ProPainter-only,
no-suffix naming) with the new 48-case pristine/propainter/minimax triplet
dataset (newladata/lasiesta/), re-encoded to the exact same codec target as
every other domain (h264/crf23/24fps/GOP24, via build_codec_controlled_mirror.py's
command) and renamed to match this project's established case-naming
convention so downstream code (bisfd.group_key, MOVING_CAMERA_CASES,
stratified_split etc.) keeps working:
  I_<rest> -> LAS_I_<rest>   (matches existing "LAS_I_MC_01" style names)
  O_<rest> -> O_<rest>       (unchanged, matches existing "O_MC_01" style names)
Suffix stays _PRISTINE / _propainter / _minimax, exactly like
cdnet/shanghaitech/streetscene, replacing LASIESTA's old inconsistent
(no-suffix forged-only, separate PRISTINE_LAS_*/PRISTINE_O_* prefix
convention).

Old 90-case folder already backed up to codec_controlled_datasets/lasiesta_90case_bak.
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
import subprocess

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SRC = os.path.join(PROJECT_ROOT, "newladata/lasiesta")
DST = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/lasiesta")


def reencode(in_path, out_path):
    cmd = [FFMPEG, "-y", "-i", in_path, "-r", "24", "-g", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed on {in_path}:\n{r.stderr[-1500:]}")


def new_case_name(old_case):
    if old_case.startswith("I_"):
        return f"LAS_{old_case}"
    return old_case  # O_* stays as-is


def main():
    # clear out the destination (already backed up) and rebuild fresh
    if os.path.isdir(DST):
        shutil.rmtree(DST)
    os.makedirs(DST, exist_ok=True)

    files = sorted(f for f in os.listdir(SRC) if f.endswith(".mp4"))
    n = 0
    for f in files:
        # f looks like "I_BS_01_PRISTINE.mp4" / "I_BS_01_propainter.mp4" / "I_BS_01_minimax.mp4"
        name = f[:-4]
        for suf in ["_PRISTINE", "_propainter", "_minimax"]:
            if name.endswith(suf):
                old_case = name[: -len(suf)]
                new_case = new_case_name(old_case)
                out_name = f"{new_case}{suf}.mp4"
                break
        else:
            print(f"  SKIP (unrecognized suffix): {f}", flush=True)
            continue

        in_path = f"{SRC}/{f}"
        out_path = f"{DST}/{out_name}"
        reencode(in_path, out_path)
        n += 1
        if n % 20 == 0:
            print(f"  ... {n}/{len(files)} re-encoded", flush=True)

    print(f"\nre-encoded {n} files into {DST}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
