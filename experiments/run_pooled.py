#!/usr/bin/env python
"""Primary result 1: the base 5-way model under scene-grouped pooled
70:15:15 + external IITB validation. Zero-shot only -- no adaptation concept
applies to a pooled split (every domain already has most of its own groups
in the training pool, so there is no "unseen target domain" for a small
adapt-set to help with). Uses the unified, non-transductive source-CDF
fusion (see README/fusion.py) for both the val and test/IITB scoring.

Usage: python run_pooled.py --seeds 0 1 2
"""
import argparse
import csv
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

N_INNER_FOLDS = 3
CNN_HPARAMS = {"epochs": 5, "lr": 1e-4}
PATCH_HPARAMS = {"epochs": 10, "lr": 5e-4}
TEMPFREQ_HPARAMS = {"epochs": 15, "lr": 5e-3}


def train_and_score_all_branches(train_rows, eval_rows, cnn_cd, patch_cd, tf_cd, seed):
    """Zero-shot: fit all 5 branches on train_rows, score eval_rows.
    Returns dict[branch] -> np.array aligned to eval_rows."""
    torch.manual_seed(seed)
    train_cases = {r["case"] for r in train_rows}
    eval_cases = {r["case"] for r in eval_rows}

    lgbm_ranker, lgbm_keys = lgbm_branch.fit_zero_shot(train_rows, data.BASE_FEATS, seed)
    s_lgbm = lgbm_branch.predict(lgbm_ranker, eval_rows, data.BASE_FEATS, lgbm_keys)

    comp_ranker, comp_keys = lgbm_branch.fit_zero_shot(train_rows, data.COMP_FEATS, seed)
    s_comp = lgbm_branch.predict(comp_ranker, eval_rows, data.COMP_FEATS, comp_keys)

    cnn_train = cnn_branch.subset_case_data(cnn_cd, train_cases)
    cnn_eval = cnn_branch.subset_case_data(cnn_cd, eval_cases)
    cnn_model = cnn_branch.train_zero_shot(cnn_train)
    s_cnn, y_cnn = cnn_branch.dense_scores_by_row(cnn_model, cnn_eval, eval_rows)

    patch_train = patch_branch.subset_case_data(patch_cd, train_cases)
    patch_eval = patch_branch.subset_case_data(patch_cd, eval_cases)
    patch_model = patch_branch.train_zero_shot(patch_train)
    s_patch, _ = patch_branch.dense_scores_by_row(patch_model, patch_eval, eval_rows)

    tf_train = tempfreq_branch.subset_case_data(tf_cd, train_cases)
    tf_eval = tempfreq_branch.subset_case_data(tf_cd, eval_cases)
    import temporal_frequency_model as tfm
    X_tr, Y_tr, _, _ = tfm.make_windows(tf_train, stride=tfm.STRIDE_TRAIN)
    tf_model = tfm.train_freq_model(X_tr, Y_tr)
    s_tf, _ = tempfreq_branch.dense_scores_by_row(tf_model, tf_eval, eval_rows)

    y_eval = np.asarray([float(r["gt_label"]) for r in eval_rows]).astype(int)
    assert np.array_equal(y_eval, y_cnn.astype(int)), "row alignment mismatch between branches"

    return {"lgbm": s_lgbm, "compression": s_comp, "cnn": s_cnn, "patch": s_patch, "tempfreq": s_tf}, y_eval


def run_one_seed(seed, main_rows, iitb_rows, cnn_cd_all, patch_cd_all, tf_cd_all, out_dir):
    train_rows, val_rows, test_rows, split_summary = splits.pooled_70_15_15(main_rows, seed)
    print(f"[seed={seed}] split: train={len(train_rows)} val={len(val_rows)} "
          f"test={len(test_rows)} iitb={len(iitb_rows)}", flush=True)

    # --- inner 3-fold OOF -> source-CDF reference (train-only, non-transductive) ---
    print(f"[seed={seed}] building inner {N_INNER_FOLDS}-fold OOF source-CDF reference...", flush=True)
    import train_eval_bisfd_pooled_split as bisfd
    inner_folds = bisfd.group_kfold_splits(train_rows, k=N_INNER_FOLDS, seed=seed)
    oof = {b: [] for b in fusion.BRANCHES}
    for fold_idx, (inner_train, inner_val) in enumerate(inner_folds):
        if not inner_train or not inner_val:
            continue
        cnn_cd = {c: v for c, v in cnn_cd_all.items() if c in {r["case"] for r in inner_train + inner_val}}
        patch_cd = {c: v for c, v in patch_cd_all.items() if c in {r["case"] for r in inner_train + inner_val}}
        tf_cd = {c: v for c, v in tf_cd_all.items() if c in {r["case"] for r in inner_train + inner_val}}
        scores, _ = train_and_score_all_branches(inner_train, inner_val, cnn_cd, patch_cd, tf_cd, seed)
        for b in fusion.BRANCHES:
            oof[b].append(scores[b])
        print(f"  [seed={seed}] inner fold {fold_idx} done", flush=True)
    reference = fusion.build_source_cdf_reference({b: np.concatenate(oof[b]) for b in fusion.BRANCHES})

    # --- official pass: fit on train_rows, score val+test+iitb ---
    eval_rows = val_rows + test_rows + iitb_rows
    print(f"[seed={seed}] official pass: train={len(train_rows)} eval={len(eval_rows)}", flush=True)
    final_scores, y_eval = train_and_score_all_branches(train_rows, eval_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
    smoothed, _ = fusion.fuse(final_scores, reference, eval_rows)

    n_val, n_test = len(val_rows), len(test_rows)
    y_val, y_test, y_iitb = y_eval[:n_val], y_eval[n_val:n_val + n_test], y_eval[n_val + n_test:]
    s_val, s_test, s_iitb = smoothed[:n_val], smoothed[n_val:n_val + n_test], smoothed[n_val + n_test:]

    per_domain_test = {}
    for d in data.DOMAINS:
        mask = np.array([r["dataset"] == d for r in test_rows])
        if mask.sum() == 0 or len(set(y_test[mask].tolist())) < 2:
            continue
        per_domain_test[d] = metrics.full_metrics(y_test[mask], s_test[mask])

    result = {
        "seed": seed, "split_summary": split_summary,
        "per_domain_test": per_domain_test,
        "pooled_test": metrics.full_metrics(y_test, s_test),
        "iitb": metrics.full_metrics(y_iitb, s_iitb),
    }
    with open(f"{out_dir}/pooled_seed{seed}.json", "w") as f:
        json.dump(result, f, indent=2)
    macro, worst = metrics.aggregate_by_domain({d: m["auc"] for d, m in per_domain_test.items()}, data.DOMAINS)
    print(f"[seed={seed}] macro AUC={macro:.4f} worst={worst:.4f} "
          f"iitb AUC={result['iitb']['auc']:.4f}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out-dir", default=paths.RESULTS_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(paths.check(), flush=True)
    main_rows = data.load_rows()
    iitb_rows = data.load_iitb_rows()
    print(f"main_rows={len(main_rows)} iitb_rows={len(iitb_rows)}", flush=True)

    print("extracting CNN maps...", flush=True)
    cnn_cd_all = cnn_branch.build_all_case_maps(main_rows + iitb_rows)
    print("extracting patch maps...", flush=True)
    patch_cd_all = patch_branch.build_all_case_maps(main_rows + iitb_rows)
    print("extracting tempfreq signals...", flush=True)
    tf_cd_all = tempfreq_branch.build_all_case_maps(main_rows + iitb_rows)

    results = []
    for seed in args.seeds:
        t0 = time.time()
        results.append(run_one_seed(seed, main_rows, iitb_rows, cnn_cd_all, patch_cd_all, tf_cd_all, args.out_dir))
        print(f"[seed={seed}] done in {time.time()-t0:.0f}s", flush=True)

    macro = [metrics.aggregate_by_domain({d: m["auc"] for d, m in r["per_domain_test"].items()}, data.DOMAINS)[0]
             for r in results]
    worst = [metrics.aggregate_by_domain({d: m["auc"] for d, m in r["per_domain_test"].items()}, data.DOMAINS)[1]
             for r in results]
    iitb = [r["iitb"]["auc"] for r in results]
    print(f"\n{len(results)}-seed summary: macro={np.mean(macro):.4f}+-{np.std(macro, ddof=1) if len(macro)>1 else 0:.4f} "
          f"worst={np.mean(worst):.4f}+-{np.std(worst, ddof=1) if len(worst)>1 else 0:.4f} "
          f"iitb={np.mean(iitb):.4f}+-{np.std(iitb, ddof=1) if len(iitb)>1 else 0:.4f}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
