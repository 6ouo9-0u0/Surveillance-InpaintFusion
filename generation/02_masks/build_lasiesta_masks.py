"""
Builds mask.mp4 for each of the 48 new-LASIESTA codec-controlled cases, using
LASIESTA's own official per-frame GT segmentation masks
(dataset2_extracted/LASIESTA_raw/LASIESTA/<seq>/<seq>-GT/*.png).

The delivered newladata/lasiesta pristine videos are a 24fps-resampled version
of the native ~30fps raw sequence (275 raw frames -> 222 delivered frames for
I_BS_01, confirmed exact match by re-running the same ffmpeg -r 24 resample on
a native-fps mask video built from the raw GT pngs). This script reproduces
that same resample per-case (reading each case's own native fps from
final_dataset/<seq>/original.mp4) so the mask frame count lines up exactly
with the codec-controlled pristine.

Output: newladata/LASIESTA_masks/<seq>_mask.mp4 (LAS_ prefix NOT added here;
caller/consumer maps LAS_I_* <-> I_* the same way build_new_lasiesta_codec_controlled.py
did), re-encoded to the project's standard codec spec (h264/crf23/24fps/GOP24).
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
RAW_ROOT = os.path.join(PROJECT_ROOT, "dataset2_extracted/LASIESTA_raw/LASIESTA")
OUT_ROOT = os.path.join(PROJECT_ROOT, "newladata/LASIESTA_masks")
CODEC_ROOT = os.path.join(PROJECT_ROOT, "codec_controlled_datasets/lasiesta")


def codec_name(seq):
    # I_* -> LAS_I_*, O_* unchanged (matches build_new_lasiesta_codec_controlled.py)
    return f"LAS_{seq}" if seq.startswith("I_") else seq


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    seqs = sorted(
        d for d in os.listdir(RAW_ROOT)
        if os.path.isdir(f"{RAW_ROOT}/{d}") and (d.startswith("I_") or d.startswith("O_"))
        and not d.endswith(("_forged_frames", "_forged_masks", "_propainter_out"))
    )
    print(f"total lasiesta sequences: {len(seqs)}", flush=True)

    n_ok, n_fail, n_mismatch = 0, 0, 0
    for seq in seqs:
        gt_dir = f"{RAW_ROOT}/{seq}/{seq}-GT"
        if not os.path.isdir(gt_dir):
            print(f"  [{seq}] SKIP: no GT dir ({gt_dir})", flush=True)
            n_fail += 1
            continue
        gt_files = sorted(os.listdir(gt_dir))
        if not gt_files:
            print(f"  [{seq}] SKIP: empty GT dir", flush=True)
            n_fail += 1
            continue

        orig_mp4 = f"{RAW_ROOT}/final_dataset/{seq}/original.mp4"
        cap = cv2.VideoCapture(orig_mp4)
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not native_fps or native_fps <= 0:
            print(f"  [{seq}] SKIP: could not read native fps from {orig_mp4}", flush=True)
            n_fail += 1
            continue

        case = codec_name(seq)
        pristine_path = f"{CODEC_ROOT}/{case}_PRISTINE.mp4"
        cap = cv2.VideoCapture(pristine_path)
        n_pristine_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(3)), int(cap.get(4))
        cap.release()
        if n_pristine_frames == 0:
            print(f"  [{seq}] SKIP: pristine not found ({pristine_path})", flush=True)
            n_fail += 1
            continue

        # build native-fps mask video from raw GT frames
        img0 = cv2.imread(f"{gt_dir}/{gt_files[0]}", cv2.IMREAD_GRAYSCALE)
        gh, gw = img0.shape[:2]
        raw_mask_video = f"{OUT_ROOT}/{case}_mask_nativefps.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(raw_mask_video, fourcc, native_fps, (gw, gh))
        for gf in gt_files:
            img = cv2.imread(f"{gt_dir}/{gf}", cv2.IMREAD_GRAYSCALE)
            vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        vw.release()

        out_path = f"{OUT_ROOT}/{case}_mask.mp4"
        cmd = [FFMPEG, "-y", "-i", raw_mask_video, "-r", "24", "-g", "24", "-c:v", "libx264",
               "-crf", "23", "-pix_fmt", "yuv420p", out_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        os.remove(raw_mask_video)
        if r.returncode != 0 or not os.path.exists(out_path):
            print(f"  [{seq}] FFMPEG FAILED: {r.stderr[-500:]}", flush=True)
            n_fail += 1
            continue

        cap = cv2.VideoCapture(out_path)
        n_mask_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        mw, mh = int(cap.get(3)), int(cap.get(4))
        cap.release()

        if n_mask_frames != n_pristine_frames:
            print(f"  [{seq}] WARNING: mask frames {n_mask_frames} != pristine frames "
                  f"{n_pristine_frames} (native_fps={native_fps}, raw_gt_n={len(gt_files)})", flush=True)
            n_mismatch += 1
        if (mw, mh) != (w, h):
            # resize mask to match pristine resolution if raw GT native res differs
            resized = f"{OUT_ROOT}/{case}_mask_resized.mp4"
            cmd2 = [FFMPEG, "-y", "-i", out_path, "-vf", f"scale={w}:{h}", "-r", "24", "-g", "24",
                    "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", resized]
            r2 = subprocess.run(cmd2, capture_output=True, text=True)
            if r2.returncode == 0 and os.path.exists(resized):
                os.replace(resized, out_path)
            else:
                print(f"  [{seq}] WARNING: resolution resize failed ({mw}x{mh} -> {w}x{h})", flush=True)

        n_ok += 1
        if n_ok % 10 == 0:
            print(f"  ... {n_ok} masks built", flush=True)

    print(f"\nbuilt {n_ok} masks, {n_fail} failed, {n_mismatch} frame-count mismatches", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
