#!/usr/bin/env python
"""Does the frame-level AUC only measure video-level discrimination?

Three checks on the proposed method (DA + Source-CDF + asymmetric EMA), LODO,
6 seeds, from stored predictions:

  per-video  : ROC-AUC computed INSIDE each forged test video that contains both
               clean and forged frames (only temporal localisation counts),
               averaged per domain, then over domains and seeds. LASIESTA has no
               such video (its forged clips are forged from the first frame).
  within-forged pooled : AUC over all frames of forged videos only (no pristine video)
  forged frames vs pristine videos : positives against frames of pristine videos only

Paper values: per-video 0.9164 (0.8399 without EMA), pooled within-forged 0.8328,
forged vs pristine-only 0.8289.

Usage: python experiments/within_video_auc.py [--no-ema] [--pred-dir DIR]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import data  # noqa: E402
import fusion  # noqa: E402
import splits  # noqa: E402
from paper_tables_lodo import default_pred_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--pred-dir", default=None)
    a = ap.parse_args()
    pdir = a.pred_dir or default_pred_dir()
    rows = data.load_rows()
    per_video = np.full((6, len(paths.DOMAINS)), np.nan)
    n_vid = np.zeros((6, len(paths.DOMAINS)), int)
    pooled, vs_pristine = [], []
    for di, dom in enumerate(paths.DOMAINS):
        z = np.load(os.path.join(pdir, f"reference_{dom}.npz"))
        ref = {b: z["r35_" + b] for b in fusion.BRANCHES}
        for s in range(6):
            te = splits.lodo_adapt_splits(rows, seed=s, adapt_frac=0.2, verbose=False)[dom]["test"]
            st = np.load(os.path.join(pdir, f"{dom}_seed{s}.npz"))
            y = st["y"].astype(int)
            f = fusion.fuse({b: st["on_" + b] for b in fusion.BRANCHES}, ref, te, window=1 if a.no_ema else None)[0]
            case = np.array([r["case"] for r in te])
            pristine = np.array(["pristine" in c.lower() for c in case])
            aucs = [roc_auc_score(y[m], f[m]) for c in np.unique(case)
                    for m in [case == c] if 0 < y[m].sum() < m.sum()]
            if aucs:
                per_video[s, di], n_vid[s, di] = np.mean(aucs), len(aucs)
            fm = ~pristine
            if 0 < y[fm].sum() < fm.sum():
                pooled.append(roc_auc_score(y[fm], f[fm]))
            pm = (y == 1) | pristine
            vs_pristine.append(roc_auc_score(y[pm], f[pm]))
    tag = "no EMA" if a.no_ema else "with EMA"
    print(f"Proposed (DA, {tag})")
    print("  domain        videos/seed  per-video AUC")
    for di, dom in enumerate(paths.DOMAINS):
        print(f"  {dom:13s} {n_vid[:, di].mean():8.1f}     {np.nanmean(per_video[:, di]) if n_vid[:, di].any() else float('nan'):.4f}")
    print(f"  per-video AUC (mean over domains with such videos, then seeds): {np.nanmean(per_video):.4f}")
    print(f"  pooled within forged videos: {np.mean(pooled):.4f}")
    print(f"  forged frames vs pristine-video frames: {np.mean(vs_pristine):.4f}")


if __name__ == "__main__":
    main()
