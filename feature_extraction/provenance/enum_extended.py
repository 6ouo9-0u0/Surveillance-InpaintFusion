"""
Enumerates (dataset, group, case_name, variant, video_path, mask_path) for the
official-5-way-pipeline rebuild on extended clips (2026-09-04). case_name
matches the EXACT historical naming convention (<group>_PRISTINE/_propainter/
_minimax) so that group_key(case) in train_eval_bisfd_pooled_split.py resolves
to the SAME group as the pre-extension rows -- meaning split_manifest_70_15_15.json
needs ZERO new entries; we are REPLACING existing rows for the same cases with
longer-clip versions, not adding new groups.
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

ROOT = PROJECT_ROOT

# (dataset, root_dir, pristine_fname, propainter_fname, minimax_fname, mask_fname)
DOMAIN_DIRS = [
    ("cdnet", f"{ROOT}/dataset_add/cdnet_extended",
     "pristine.mp4", "forged.mp4", "minimax_forged.mp4", "mask.mp4"),
    ("cdnet", f"{ROOT}/dataset_add/cdnet_heldout_extended",
     "pristine.mp4", "forged.mp4", "minimax_forged.mp4", "mask.mp4"),
    ("streetscene", f"{ROOT}/dataset_add/streetscene_extended",
     "pristine_extended.mp4", "propainter_extended.mp4", "minimax_extended.mp4", "mask_extended.mp4"),
    ("sbi", f"{ROOT}/dataset_add/sbi_extended",
     "pristine_extended.mp4", "propainter_extended.mp4", "minimax_extended.mp4", "mask_extended.mp4"),
    ("shanghaitech", f"{ROOT}/dataset_add/shanghaitech_extended",
     "pristine_extended.mp4", "propainter_extended.mp4", "minimax_extended.mp4", "mask_extended.mp4"),
]


def enumerate_all():
    """Returns list of (dataset, group, case_name, variant, video_path, mask_path)."""
    rows = []
    for dataset, root, pristine_f, propainter_f, minimax_f, mask_f in DOMAIN_DIRS:
        if not os.path.isdir(root):
            continue
        for group in sorted(os.listdir(root)):
            gdir = f"{root}/{group}"
            if not os.path.isdir(gdir):
                continue
            mask_path = f"{gdir}/{mask_f}"
            for variant, fname in [("pristine", pristine_f), ("propainter", propainter_f),
                                     ("minimax", minimax_f)]:
                vpath = f"{gdir}/{fname}"
                if not os.path.exists(vpath):
                    continue
                case_name = f"{group}_{'PRISTINE' if variant == 'pristine' else variant}"
                rows.append((dataset, group, case_name, variant, vpath, mask_path))
    return rows


if __name__ == "__main__":
    rows = enumerate_all()
    from collections import Counter
    by_dataset = Counter(r[0] for r in rows)
    print(f"total videos: {len(rows)}")
    for d, n in sorted(by_dataset.items()):
        n_groups = len({r[1] for r in rows if r[0] == d})
        print(f"  {d}: {n} videos, {n_groups} groups")
