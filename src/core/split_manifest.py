"""Persisted scene-group 70:15:15 split manifest (pooled protocol).

The manifest (data/splits/split_manifest_70_15_15.json) fixes, for every
seed, which source-scene groups go to train / val / test, so every model is
evaluated on exactly the same held-out groups. The split is a deterministic
function of (dataset, scene group) only; pristine and inpainted siblings of a
scene always share a partition.
"""
import os
import csv
import json
import sys


import train_eval_bisfd_pooled_split as bisfd
from pooled_split_b2 import group_stratified_split

CANONICAL_CSV = "<not-included-in-release>"
DOMAINS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
SEEDS = [0, 1, 2]
import paths as _paths
MANIFEST_PATH = _paths.SPLIT_MANIFEST


def build_and_save(path=MANIFEST_PATH, csv_path=CANONICAL_CSV, seeds=SEEDS, domains=DOMAINS):
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    manifest = {}
    for seed in seeds:
        assign, split_summary = group_stratified_split(rows, seed, domains=domains)
        # keys are (dataset, group) tuples -- JSON needs string keys
        manifest[str(seed)] = {
            "assign": {f"{d}␟{g}": s for (d, g), s in assign.items()},
            "split_summary": split_summary,
        }
    with open(path, "w") as f:
        json.dump({"domains": domains, "source_csv": csv_path, "manifest": manifest}, f, indent=2)
    print(f"wrote manifest for seeds={seeds} to {path}")
    return manifest


def load_manifest(path=MANIFEST_PATH):
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for seed_str, entry in raw["manifest"].items():
        assign = {}
        for key, split in entry["assign"].items():
            d, g = key.split("␟")
            assign[(d, g)] = split
        out[int(seed_str)] = {"assign": assign, "split_summary": entry["split_summary"]}
    return out, raw["domains"]


def assign_for_seed(seed, path=MANIFEST_PATH):
    """Convenience: returns (assign_dict, split_summary) for one seed, loading
    the manifest from disk if not already cached by the caller."""
    manifest, _ = load_manifest(path)
    entry = manifest[seed]
    return entry["assign"], entry["split_summary"]


if __name__ == "__main__":
    build_and_save()
    manifest, domains = load_manifest()
    for seed in SEEDS:
        n_groups = len(manifest[seed]["assign"])
        print(f"seed={seed}: {n_groups} total groups, split_summary={manifest[seed]['split_summary']}")
