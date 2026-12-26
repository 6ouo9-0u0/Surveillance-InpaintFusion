"""
Re-run of scripts_2026_07_31/fix_streetscene_codec.py across all 46 scenes
(was 10) after the 2026-08-10 expansion. Adds a skip check (minimax_forged.mp4
already tagged fps~24) so the 10 already-fixed scenes aren't wastefully
reprocessed -- only the 36 new scenes (raw fps=10 minimax, mp4v-tagged
pristine/propainter) need the fix.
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

import cv2
import imageio_ffmpeg

ROOT = PROJECT_ROOT
TESTSET_DIR = f"{ROOT}/dataset_add/streetscene_testset"
MINIMAX_DIR = f"{ROOT}/models/MiniMax-Remover"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
N_FRAMES = 90
W, H = 832, 480
GPU = "0"

MINIMAX_SCRIPT = """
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

result = pipe(images=images, masks=masks, num_frames=n2, height={h}, width={w},
    num_inference_steps=12, generator=torch.Generator(device=device).manual_seed(42), iterations=6).frames[0]
export_to_video(result, "{out_path}", fps=24)
print("MINIMAX_DONE")
"""


def reencode_h264(in_path, out_path):
    cmd = [FFMPEG, "-y", "-i", in_path, "-r", "24", "-c:v", "libx264",
           "-crf", "23", "-pix_fmt", "yuv420p", out_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {in_path}:\n{r.stderr[-2000:]}")


def run_minimax(video_path, mask_path, out_path):
    script = MINIMAX_SCRIPT.format(video_path=video_path, mask_path=mask_path,
                                     out_path=out_path, n_frames=N_FRAMES, h=H, w=W)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
    r = subprocess.run([sys.executable, "-c", script], cwd=MINIMAX_DIR, env=env,
                        capture_output=True, text=True)
    if "MINIMAX_DONE" not in r.stdout:
        raise RuntimeError(f"minimax failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def already_fixed(scene_dir):
    minimax = f"{scene_dir}/minimax_forged.mp4"
    if not os.path.exists(minimax):
        return False
    cap = cv2.VideoCapture(minimax)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return abs(fps - 24.0) < 0.5


def main():
    scenes = sorted(d for d in os.listdir(TESTSET_DIR) if os.path.isdir(f"{TESTSET_DIR}/{d}"))
    print(f"total scenes: {len(scenes)}", flush=True)
    n_skip, n_fix = 0, 0
    for scene in scenes:
        scene_dir = f"{TESTSET_DIR}/{scene}"
        if already_fixed(scene_dir):
            n_skip += 1
            continue

        pristine = f"{scene_dir}/pristine.mp4"
        propainter = f"{scene_dir}/propainter_forged.mp4"
        minimax = f"{scene_dir}/minimax_forged.mp4"
        mask_mp4 = f"{scene_dir}/mask.mp4"

        print(f"[{scene}] re-encoding pristine.mp4 -> h264/24fps/CRF23 ...", flush=True)
        tmp = f"{scene_dir}/pristine_h264.mp4"
        reencode_h264(pristine, tmp)
        os.replace(tmp, pristine)

        print(f"[{scene}] re-encoding propainter_forged.mp4 -> h264/24fps/CRF23 ...", flush=True)
        tmp = f"{scene_dir}/propainter_h264.mp4"
        reencode_h264(propainter, tmp)
        os.replace(tmp, propainter)

        print(f"[{scene}] regenerating minimax_forged.mp4 from scratch with fps=24 ...", flush=True)
        run_minimax(pristine, mask_mp4, minimax)

        print(f"[{scene}] DONE", flush=True)
        n_fix += 1

    print(f"\nskipped (already fixed): {n_skip}, fixed: {n_fix}", flush=True)
    print("ALL_FIX_DONE", flush=True)


if __name__ == "__main__":
    main()
