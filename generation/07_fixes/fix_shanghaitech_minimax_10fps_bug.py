"""
Fixes 13 ShanghaiTech minimax_forged.mp4 videos discovered to have been
generated with MiniMax-Remover's OLD buggy default (10fps, ~89 frames)
instead of the corrected fps=24 explicit setting used everywhere else in
this project (see project_codec_confound_finding memory: "MiniMax's
export_to_video defaults to 10fps unless fps=24 passed explicitly").

When the codec-control re-encode step (-r 24, forcing 24fps output) hit
these 10fps/89-frame sources, ffmpeg had to interpolate/duplicate frames to
preserve real-time duration, producing 214-frame outputs in
codec_controlled_datasets/shanghaitech/<case>_minimax.mp4 -- silently
inconsistent with the correct ~90-frame propainter/pristine siblings for
those same cases (discovered 2026-08-09, user's own manual review).

This regenerates the raw minimax_forged.mp4 with fps=24 explicit (same
pipeline/hyperparameters as add_minimax_to_consolidated.py's run_minimax:
round-up-to-16 padding safety net, num_inference_steps=25, iterations=24),
overwriting the broken file (old 10fps version backed up beforehand to
minimax_forged_10fps_bak.mp4, NOT deleted).

Downstream steps NOT done by this script (separate, larger follow-ups):
  - re-running the codec-control mirror re-encode for these 13 cases
  - re-extracting features / updating all_domains_codeccontrol_with_compression_rows.csv
  - retraining the official 5-way model (if the user wants the fix reflected
    in the official numbers)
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

ROOT = PROJECT_ROOT
TESTSET_DIR = f"{ROOT}/dataset_add/shanghaitech_testset"
MINIMAX_DIR = f"{ROOT}/models/MiniMax-Remover"
GPU = "1"

CASES = ["scene01b", "scene02", "scene03b", "scene04", "scene05b", "scene06",
         "scene07b", "scene08b", "scene09", "scene10b", "scene11", "scene12b", "scene13b"]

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

result = pipe(images=images, masks=masks, num_frames=n2, height={ph}, width={pw},
    num_inference_steps=25, generator=torch.Generator(device=device).manual_seed(42), iterations=24).frames[0]
export_to_video(result, "{padded_path}", fps=24)
print("MINIMAX_DONE")
"""


def _round16(x):
    return ((x + 15) // 16) * 16


def run_minimax(video_path, mask_path, out_path, h, w, n_frames):
    pw, ph = _round16(w), _round16(h)
    padded_path = out_path if (pw, ph) == (w, h) else out_path + ".padded.mp4"
    script = MINIMAX_SCRIPT.format(video_path=video_path, mask_path=mask_path, padded_path=padded_path,
                                    n_frames=n_frames, ph=ph, pw=pw)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
    r = subprocess.run([sys.executable, "-c", script], cwd=MINIMAX_DIR, env=env, capture_output=True, text=True, timeout=3600)
    if "MINIMAX_DONE" not in r.stdout:
        raise RuntimeError(f"minimax failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    if padded_path != out_path:
        import cv2
        cap = cv2.VideoCapture(padded_path)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, (w, h)))
        cap.release()
        writer.release()
        os.remove(padded_path)


def main():
    import cv2
    for case in CASES:
        case_dir = f"{TESTSET_DIR}/{case}"
        pristine_path = f"{case_dir}/pristine.mp4"
        mask_path = f"{case_dir}/mask.mp4"
        out_path = f"{case_dir}/minimax_forged.mp4"

        cap = cv2.VideoCapture(pristine_path)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"[{case}] regenerating minimax_forged.mp4 with fps=24 explicit ({n_frames} frames, {w}x{h})...", flush=True)
        run_minimax(pristine_path, mask_path, out_path, h, w, n_frames)

        cap2 = cv2.VideoCapture(out_path)
        new_n = cap2.get(cv2.CAP_PROP_FRAME_COUNT)
        new_fps = cap2.get(cv2.CAP_PROP_FPS)
        cap2.release()
        print(f"[{case}] DONE: new frames={new_n} fps={new_fps}", flush=True)

    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
