#!/usr/bin/env python
"""Full Table-6 ablation under LODO + few-shot DA, many (domain, seed) cells in
one process (maps extracted once; source-CDF reference built once per held-out
domain with the process's first seed, as run_lodo_adapt.py does).

Per cell, branches are trained ONCE (zero-shot + DA, same code path as
run_ablation_lodo_adapt.py) and re-fused under 8 configs:
  full, wo_<branch> x5 (fusion.BRANCHES subset), no_smoothing (window=1),
  no_calibration (raw equal-weight average of branch scores, then K=32 smoothing).

Usage: python3 run_ablation_lodo_adapt_6seed.py --seeds 0 1 2 [--domains ...]
"""
import argparse
import json
import os
import sys
import time

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)

import numpy as np
import torch

import paths
import data
import splits
import fusion
import metrics
import lgbm_branch
import cnn_branch
import patch_branch
import tempfreq_branch
import run_lodo_adapt as rla

ALL_BRANCHES = list(fusion.BRANCHES)
OUT_DIR = "results/ablation_lodo_6seed"


def train_cell(held_out, seed, rows, lookup, cnn_cd_all, patch_cd_all, tf_cd_all):
    fold = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=rla.ADAPT_FRAC, verbose=False)[held_out]
    source_rows, adapt_rows, test_rows = fold["source"], fold["adapt"], fold["test"]
    torch.manual_seed(seed)
    lgbm_r, lgbm_k = lgbm_branch.fit_zero_shot(source_rows, data.BASE_FEATS, seed)
    base_lgbm = lgbm_branch.predict(lgbm_r, test_rows, data.BASE_FEATS, lgbm_k)
    ext_lgbm = lgbm_branch.predict(lgbm_branch.fit_finetuned(lgbm_r, lgbm_k, adapt_rows, data.BASE_FEATS, seed),
                                   test_rows, data.BASE_FEATS, lgbm_k)
    comp_r, comp_k = lgbm_branch.fit_zero_shot(source_rows, data.COMP_FEATS, seed)
    base_comp = lgbm_branch.predict(comp_r, test_rows, data.COMP_FEATS, comp_k)
    ext_comp = lgbm_branch.predict(lgbm_branch.fit_finetuned(comp_r, comp_k, adapt_rows, data.COMP_FEATS, seed),
                                   test_rows, data.COMP_FEATS, comp_k)
    sub = rla._case_subset
    base_cnn, ext_cnn, y_test = cnn_branch.run_zero_shot_and_finetune(
        sub(cnn_cd_all, source_rows), sub(cnn_cd_all, adapt_rows), sub(cnn_cd_all, test_rows), test_rows, seed,
        rla.CNN_HPARAMS["epochs"], rla.CNN_HPARAMS["lr"])
    base_patch, ext_patch, _ = patch_branch.run_zero_shot_and_finetune(
        sub(patch_cd_all, source_rows), sub(patch_cd_all, adapt_rows), sub(patch_cd_all, test_rows), test_rows, seed,
        rla.PATCH_HPARAMS["epochs"], rla.PATCH_HPARAMS["lr"])
    tf_train, tf_adapt, tf_test = sub(tf_cd_all, source_rows), sub(tf_cd_all, adapt_rows), sub(tf_cd_all, test_rows)
    base_tf, _, _ = tempfreq_branch.run_zero_shot_and_finetune(
        tf_train, tf_adapt, tf_test, test_rows, seed, rla.TEMPFREQ_HPARAMS["epochs"], rla.TEMPFREQ_HPARAMS["lr"])
    act_mean, act_std = tempfreq_branch.rgb_prev_stats(source_rows, lookup)
    ext_tf, _ = tempfreq_branch.run_finetune_activity(
        tf_train, tf_adapt, tf_test, test_rows, seed, rla.TEMPFREQ_HPARAMS["epochs"], rla.TEMPFREQ_HPARAMS["lr"],
        lookup, act_mean, act_std)
    base = {"lgbm": base_lgbm, "compression": base_comp, "cnn": base_cnn, "patch": base_patch, "tempfreq": base_tf}
    ext = {"lgbm": ext_lgbm, "compression": ext_comp, "cnn": ext_cnn, "patch": ext_patch, "tempfreq": ext_tf}
    return base, ext, y_test, test_rows, len(adapt_rows)


def score_configs(scores, reference, test_rows, y):
    out = {}
    for name, subset in [("full", ALL_BRANCHES)] + [(f"wo_{b}", [x for x in ALL_BRANCHES if x != b]) for b in ALL_BRANCHES]:
        fusion.BRANCHES = subset
        sm, _ = fusion.fuse(scores, reference, test_rows)
        out[name] = metrics.full_metrics(y, sm)["auc"]
    fusion.BRANCHES = ALL_BRANCHES
    sm, _ = fusion.fuse(scores, reference, test_rows, window=1)
    out["no_smoothing"] = metrics.full_metrics(y, sm)["auc"]
    raw = np.mean(np.stack([np.asarray(scores[b], dtype=float) for b in ALL_BRANCHES], axis=0), axis=0)
    sm = metrics.causal_rolling_mean(raw, test_rows, metrics.K_SMOOTH)
    out["no_calibration"] = metrics.full_metrics(y, sm)["auc"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=data.DOMAINS)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(paths.check(), flush=True)
    rows = data.load_rows()
    lookup = tempfreq_branch.build_rgb_prev_lookup(rows)
    cnn_cd_all = cnn_branch.build_all_case_maps(rows)
    patch_cd_all = patch_branch.build_all_case_maps(rows)
    tf_cd_all = tempfreq_branch.build_all_case_maps(rows)

    for held_out in args.domains:
        todo = [s for s in args.seeds if not os.path.exists(f"{OUT_DIR}/ablation_lodo_{held_out}_seed{s}.json")]
        if not todo:
            continue
        t0 = time.time()
        reference = rla.build_reference(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed=args.seeds[0])
        print(f"[{held_out}] reference built in {time.time()-t0:.0f}s", flush=True)
        for seed in todo:
            t0 = time.time()
            base, ext, y, test_rows, n_adapt = train_cell(held_out, seed, rows, lookup, cnn_cd_all, patch_cd_all, tf_cd_all)
            res = {"held_out": held_out, "seed": seed, "n_adapt": n_adapt,
                   "reference_seed": args.seeds[0],
                   "base": score_configs(base, reference, test_rows, y),
                   "da": score_configs(ext, reference, test_rows, y)}
            with open(f"{OUT_DIR}/ablation_lodo_{held_out}_seed{seed}.json", "w") as f:
                json.dump(res, f, indent=2)
            print(f"[{held_out}] seed={seed} ({time.time()-t0:.0f}s) DA: "
                  + " ".join(f"{k}={v:.4f}" for k, v in res["da"].items()), flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
