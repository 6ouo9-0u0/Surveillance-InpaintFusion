"""Filesystem locations for Surveillance-InpaintFusion.

Everything is resolved relative to the repository root, so the code runs from
any checkout. The data location can be overridden with the environment
variable CIF_DATA_ROOT (default: <repo>/data). Expected layout:

    data/
      features/frame_features.csv      # 130,625 frame rows, 603 case variants
      videos/<dataset>/<case>.mp4      # codec-controlled clips (24 fps, H.264 CRF 23)
      splits/split_manifest_70_15_15.json
"""
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
CORE_DIR = os.path.join(SRC_DIR, "core")
BRANCH_DIR = os.path.join(SRC_DIR, "branches")
FEATURE_DIR = os.path.join(REPO_ROOT, "feature_extraction")

for p in (CORE_DIR, BRANCH_DIR, SRC_DIR, FEATURE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_ROOT = os.environ.get("CIF_DATA_ROOT", os.path.join(REPO_ROOT, "data"))
MAIN_CSV = os.path.join(DATA_ROOT, "features", "frame_features.csv")
VIDEO_ROOT = os.path.join(DATA_ROOT, "videos")
SPLIT_MANIFEST = os.path.join(DATA_ROOT, "splits", "split_manifest_70_15_15.json")
CHECKPOINT_DIR = os.path.join(REPO_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

DOMAINS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]


def resolve_video_path(case, dataset):
    """Codec-controlled clip for (case, dataset)."""
    return os.path.join(VIDEO_ROOT, dataset, f"{case}.mp4")


def check():
    missing = [f"{n}={p}" for n, p in (("MAIN_CSV", MAIN_CSV), ("VIDEO_ROOT", VIDEO_ROOT),
                                         ("SPLIT_MANIFEST", SPLIT_MANIFEST)) if not os.path.exists(p)]
    if missing:
        return "MISSING (derived-data archive: available on request, see README 'Data'):\n  " + "\n  ".join(missing)
    return f"OK: data found under {DATA_ROOT}"


if __name__ == "__main__":
    print(check())
