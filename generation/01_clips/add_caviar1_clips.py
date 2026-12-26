
# --- path configuration (see generation/README.md, "Paths") ---------------
import os


def _root(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set the {name} environment variable (see generation/README.md, 'Paths').")
    return value


DATA_ROOT = _root("DATA_ROOT")
# --------------------------------------------------------------------------

import os
import shutil
import json

src_base = os.path.join(DATA_ROOT, "datasets/SBI2015/raw/dateset/MiniMax-Remover/final_clips")
dst_base = os.path.join(DATA_ROOT, "datasets/SBI2015")

for clip_dir in sorted(os.listdir(src_base)):
    if not clip_dir.startswith("CAVIAR1_clip"):
        continue
    clip_path = os.path.join(src_base, clip_dir)
    if not os.path.isdir(clip_path):
        continue

    inner = os.path.join(clip_path, f"{clip_dir}_forged_frames", "inpaint_out.mp4")
    if not os.path.isfile(inner):
        print(f"[MISS] {inner} 없음")
        continue

    new_dir = os.path.join(dst_base, f"{clip_dir}_minimax_out", f"{clip_dir}_forged_frames")
    os.makedirs(new_dir, exist_ok=True)
    new_path = os.path.join(new_dir, "inpaint_out.mp4")
    shutil.copy2(inner, new_path)

    meta = {
        "dataset": "SBI2015",
        "seq": "CAVIAR1",
        "clip_name": clip_dir,
        "method": "minimax",
        "source_video": new_path,
    }
    with open(os.path.join(dst_base, f"{clip_dir}_minimax_out", "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"추가됨: {clip_dir}")
