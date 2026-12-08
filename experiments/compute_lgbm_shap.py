#!/usr/bin/env python
"""TreeSHAP (LightGBM pred_contrib) for the statistical (47-D) and compression
(36-D) LightGBM branches, source-trained vs target-adapted, on every LODO fold
(5 held-out domains x 6 seeds). Same split, features and fitting code as
run_lodo_adapt.py; only the two LGBM branches are retrained (CPU, ~30 s/fold).

Output: results/lgbm_shap_lodo.json
  {branch: {"features": [...], "cells": [{"held_out", "seed", "source": [mean|SHAP|], "adapted": [...]}]}}
"""
import json
import sys

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)

import numpy as np

import paths  # noqa: F401
import data
import splits
import lgbm_branch
import train_eval_bisfd_pooled_split as bisfd

ADAPT_FRAC = 0.2
BRANCHES = {"statistical": data.BASE_FEATS, "compression": data.COMP_FEATS}


def mean_abs_shap(ranker, rows, feats, keys):
    X, _ = bisfd.build_design(rows, feats, keys)
    contrib = ranker.predict(X, pred_contrib=True)  # (n, n_features + 1 bias)
    return np.abs(contrib[:, :-1]).mean(axis=0)


def main():
    rows = data.load_rows()
    out = {b: {"features": None, "cells": []} for b in BRANCHES}
    for seed in range(6):
        folds = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=ADAPT_FRAC, verbose=False)
        for held_out in data.DOMAINS:
            f = folds[held_out]
            for b, feats in BRANCHES.items():
                src, keys = lgbm_branch.fit_zero_shot(f["source"], feats, seed)
                ada = lgbm_branch.fit_finetuned(src, keys, f["adapt"], feats, seed)
                out[b]["features"] = list(feats) + list(keys)
                out[b]["cells"].append({
                    "held_out": held_out, "seed": seed,
                    "source": mean_abs_shap(src, f["test"], feats, keys).tolist(),
                    "adapted": mean_abs_shap(ada, f["test"], feats, keys).tolist(),
                })
            print(f"seed={seed} {held_out} done", flush=True)
    json.dump(out, open("results/lgbm_shap_lodo.json", "w"))
    print("SHAP_DONE", flush=True)


if __name__ == "__main__":
    main()
