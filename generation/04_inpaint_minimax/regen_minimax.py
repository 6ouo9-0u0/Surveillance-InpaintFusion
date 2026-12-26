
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

MINIMAX_DIR = os.path.join(PROJECT_ROOT, "models/MiniMax-Remover")
TESTSET_DIR = os.path.join(PROJECT_ROOT, "dataset_add/shanghaitech_testset")
N_FRAMES = 90
W, H = 832, 480
GPU = "2"

SCRIPT = """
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


def run_minimax(video_path, mask_path, out_path):
    script = SCRIPT.format(video_path=video_path, mask_path=mask_path, out_path=out_path, n_frames=N_FRAMES, h=H, w=W)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
    r = subprocess.run([sys.executable, "-c", script], cwd=MINIMAX_DIR, env=env, capture_output=True, text=True)
    if "MINIMAX_DONE" not in r.stdout:
        raise RuntimeError(f"minimax failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def main():
    scenes = sorted(os.listdir(TESTSET_DIR))
    for scene in scenes:
        scene_dir = f"{TESTSET_DIR}/{scene}"
        print(f"[{scene}] regenerating minimax_forged.mp4 with fps=24 ...", flush=True)
        out_path = f"{scene_dir}/minimax_forged.mp4"
        run_minimax(f"{scene_dir}/pristine.mp4", f"{scene_dir}/mask.mp4", out_path)
        print(f"[{scene}] DONE", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
