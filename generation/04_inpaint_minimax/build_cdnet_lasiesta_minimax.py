"""
Generate MiniMax-Remover (diffusion-based) forged versions of the CDnet
held-out sequences and a sample of LASIESTA training videos, reusing their
EXISTING forgery masks (originally made for ProPainter) so the same object
region is removed by both methods -- directly extending the ShanghaiTech
dual-manipulation-method comparison to these two domains, per user request.

To keep compute tractable, each case uses a windowed ~250-frame region
centered on where its mask is actually non-empty (the real forge region),
rather than the full (sometimes 1000s-of-frames) source video.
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
import subprocess
import sys

import cv2
import numpy as np

ROOT = PROJECT_ROOT
CDNET = f"{ROOT}/dataset99/CDnet_extracted/CDnet2014"
LASIESTA_RAW = f"{ROOT}/dataset2_extracted/LASIESTA_raw/LASIESTA"
LASIESTA_MASKS = f"{ROOT}/dataset2_extracted/LASIESTA"
MINIMAX_DIR = f"{ROOT}/models/MiniMax-Remover"
OUT_DIR = f"{ROOT}/dataset_add/minimax_comparison"
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 832, 480
WINDOW = 90
GPU = "2"

HELDOUT_SEQS = {
    "badWeather_blizzard": ("badWeather/blizzard", "prepared/badWeather_blizzard_forged_masks", "badWeather/blizzard/input"),
    "baseline_highway": ("baseline/highway", "prepared/baseline_highway_forged_masks", "baseline/highway/input"),
    "baseline_office": ("baseline/office", "prepared/baseline_office_forged_masks", "baseline/office/input"),
    "baseline_pedestrians": ("baseline/pedestrians", "prepared/baseline_pedestrians_forged_masks", "baseline/pedestrians/input"),
    "dynamicBackground_boats": ("dynamicBackground/boats", "prepared/dynamicBackground_boats_forged_masks", "dynamicBackground/boats/input"),
    "shadow_bungalows": ("shadow/bungalows", "prepared/shadow_bungalows_forged_masks", "shadow/bungalows/input"),
    "nightVideos_streetCornerAtNight": ("nightVideos/streetCornerAtNight", "prepared/nightVideos_streetCornerAtNight_forged_masks", "nightVideos/streetCornerAtNight/input"),
}


def sorted_frames(d, exts=("*.png", "*.jpg", "*.bmp")):
    for e in exts:
        paths = sorted(glob.glob(os.path.join(d, e)))
        if paths:
            return paths
    return []


def find_window(mask_paths, window):
    """Return (start_idx, end_idx) 0-based, inclusive-exclusive, centered on
    the first contiguous run of non-empty masks, capped at `window` frames."""
    nz = [i for i, p in enumerate(mask_paths) if cv2.imread(p, cv2.IMREAD_GRAYSCALE).max() > 0]
    if not nz:
        return 0, min(window, len(mask_paths))
    center = (nz[0] + nz[-1]) // 2
    half = window // 2
    start = max(0, center - half)
    end = min(len(mask_paths), start + window)
    start = max(0, end - window)
    return start, end


def write_mp4(frame_paths, out_path, fps=24.0):
    first = cv2.imread(frame_paths[0])
    first = cv2.resize(first, (W, H))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for p in frame_paths:
        img = cv2.imread(p)
        img = cv2.resize(img, (W, H))
        out.write(img)
    out.release()


def run_minimax(video_path, mask_path, out_path, n_frames):
    script = f"""
import torch
from diffusers.utils import export_to_video
from decord import VideoReader
from diffusers.models import AutoencoderKLWan
from transformer_minimax_remover import Transformer3DModel
from diffusers.schedulers import UniPCMultistepScheduler
from pipeline_minimax_remover import Minimax_Remover_Pipeline

device = torch.device("cuda:0")
vae = AutoencoderKLWan.from_pretrained("./vae", torch_dtype=torch.float16)
transformer = Transformer3DModel.from_pretrained("./transformer", torch_dtype=torch.float16)
scheduler = UniPCMultistepScheduler.from_pretrained("./scheduler")
pipe = Minimax_Remover_Pipeline(vae=vae, transformer=transformer, scheduler=scheduler).to(device)

vr = VideoReader("{video_path}")
n = min({n_frames}, len(vr))
images = torch.from_numpy(vr.get_batch(list(range(n))).asnumpy())/127.5 - 1.0
vr2 = VideoReader("{mask_path}")
n2 = min(n, len(vr2))
images = images[:n2]
masks = torch.from_numpy(vr2.get_batch(list(range(n2))).asnumpy())
masks = masks[:, :, :, :1]
masks[masks > 20] = 255
masks[masks < 255] = 0
masks = masks / 255.0

result = pipe(images=images, masks=masks, num_frames=n2, height={H}, width={W},
    num_inference_steps=12, generator=torch.Generator(device=device).manual_seed(42), iterations=6).frames[0]
export_to_video(result, "{out_path}", fps=24)
print("MINIMAX_DONE")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
    r = subprocess.run([sys.executable, "-c", script], cwd=MINIMAX_DIR, env=env, capture_output=True, text=True)
    if "MINIMAX_DONE" not in r.stdout:
        raise RuntimeError(f"minimax failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def done_marker(name):
    return f"{OUT_DIR}/done_{name}.marker"


def process_case(name, frame_paths, mask_paths, start, end):
    if os.path.exists(done_marker(name)):
        print(f"[skip] {name} already done", flush=True)
        return
    case_dir = f"{OUT_DIR}/{name}"
    os.makedirs(case_dir, exist_ok=True)
    fp = frame_paths[start:end]
    mp = mask_paths[start:end]
    print(f"[{name}] window {start}:{end} ({len(fp)} frames)", flush=True)
    write_mp4(fp, f"{case_dir}/pristine.mp4")
    write_mp4(mp, f"{case_dir}/mask.mp4")
    run_minimax(f"{case_dir}/pristine.mp4", f"{case_dir}/mask.mp4", f"{case_dir}/minimax_forged.mp4", len(fp))
    with open(f"{case_dir}/meta.json", "w") as f:
        json.dump({"case": name, "window_start": start, "window_end": end, "n_frames": len(fp)}, f, indent=2)
    open(done_marker(name), "w").close()
    print(f"[{name}] DONE", flush=True)


def process_cdnet():
    for seq, (raw_rel, mask_rel, input_rel) in HELDOUT_SEQS.items():
        raw_dir = f"{CDNET}/{input_rel}"
        mask_dir = f"{CDNET}/{mask_rel}"
        frame_paths = sorted_frames(raw_dir)
        mask_paths = sorted_frames(mask_dir)
        n = min(len(frame_paths), len(mask_paths))
        frame_paths, mask_paths = frame_paths[:n], mask_paths[:n]
        start, end = find_window(mask_paths, WINDOW)
        process_case(f"cdnet_{seq}", frame_paths, mask_paths, start, end)


def process_lasiesta(sample_size=20):
    with open(f"{ROOT}/final_dataset_lasiesta/lasiesta_prepare_summary.json") as f:
        summary = json.load(f)
    cases = summary["cases"]
    step = max(1, len(cases) // sample_size)
    sampled = cases[::step][:sample_size]
    for c in sampled:
        source_case = c["source_case"]
        raw_dir = f"{LASIESTA_RAW}/{source_case}/{source_case}"
        mask_dir = f"{LASIESTA_MASKS}/{source_case}_forged_masks"
        frame_paths = sorted_frames(raw_dir)
        mask_paths = sorted_frames(mask_dir)
        n = min(len(frame_paths), len(mask_paths))
        frame_paths, mask_paths = frame_paths[:n], mask_paths[:n]
        if not frame_paths or not mask_paths:
            print(f"[skip] {c['case']}: missing frames/masks", flush=True)
            continue
        start, end = find_window(mask_paths, WINDOW)
        process_case(f"lasiesta_{c['case']}", frame_paths, mask_paths, start, end)


def main():
    print("=== CDnet held-out (7 sequences) ===", flush=True)
    process_cdnet()
    print("=== LASIESTA sample ===", flush=True)
    process_lasiesta(sample_size=20)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
