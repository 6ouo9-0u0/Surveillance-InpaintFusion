#!/usr/bin/env python
"""Writes data/scenes.csv: one row per video (case-variant) of the benchmark with
its dataset, scene group, manipulation variant, frame range and forged-frame
count, derived from data/features/frame_features.csv.

Usage: python tools/build_scene_list.py [--out data/scenes.csv]
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401
import data  # noqa: E402


def variant(case):
    c = case.lower()
    for v in ("pristine", "propainter", "minimax"):
        if c.endswith("_" + v):
            return v
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(paths.REPO_ROOT, "data", "scenes.csv"))
    a = ap.parse_args()
    rows = data.load_rows()
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["_group"], r["case"])].append(r)
    out = []
    for (ds, g, c), rr in sorted(by.items()):
        fr = sorted(r["frame"] for r in rr)
        pos = [r["frame"] for r in rr if float(r["gt_label"]) > 0.5]
        out.append({"dataset": ds, "scene_group": g, "case": c, "variant": variant(c),
                    "n_frames": len(fr), "first_frame": fr[0], "last_frame": fr[-1],
                    "n_forged_frames": len(pos),
                    "first_forged_frame": min(pos) if pos else "", "last_forged_frame": max(pos) if pos else ""})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n_groups = len({(r["dataset"], r["scene_group"]) for r in out})
    per = defaultdict(lambda: [set(), 0])
    for r in out:
        per[r["dataset"]][0].add(r["scene_group"])
        per[r["dataset"]][1] += 1
    print(f"{len(out)} videos, {n_groups} scene groups -> {a.out}")
    for ds, (gs, n) in sorted(per.items()):
        print(f"  {ds:13s} groups {len(gs):3d}  videos {n:3d}")


if __name__ == "__main__":
    main()
