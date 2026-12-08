#!/usr/bin/env python
"""Primary result 2: LODO + few-shot adaptation (base vs activity_ext), the
DA claim's dedicated protocol. Unified, non-transductive source-CDF fusion
(same rule as run_pooled.py).

Reference-reuse (per the collaborator's 2026-09-25 cost analysis): for a
given held-out domain, the source pool (the other 4 domains, in full) does
not depend on seed or config, so the inner-3-fold OOF source-CDF reference is
built ONCE per held-out domain and reused across every seed and both
configs -- 5 reference-builds total instead of (5 domains x N seeds).

activity_ext's TempFreq branch uses the +ext activity-input variant (rgb_prev
as a learned input) -- the DA package's deployed configuration.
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

CNN_HPARAMS = {"epochs": 5, "lr": 1e-4}
PATCH_HPARAMS = {"epochs": 10, "lr": 5e-4}
TEMPFREQ_HPARAMS = {"epochs": 10, "lr": 5e-3}  # fine-tune stage; source stage keeps its own 15@1e-3 (temporal_frequency_model.EPOCHS/LR)
N_INNER_FOLDS = 3
ADAPT_FRAC = 0.2


def _case_subset(cd, rows):
    cases = {r["case"] for r in rows}
    return {c: v for c, v in cd.items() if c in cases}


def zero_shot_scores(source_rows, eval_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed):
    """Fits all 5 branches zero-shot on source_rows, scores eval_rows.
    Returns dict[branch] -> array."""
    torch.manual_seed(seed)
    lgbm_ranker, lgbm_keys = lgbm_branch.fit_zero_shot(source_rows, data.BASE_FEATS, seed)
    s_lgbm = lgbm_branch.predict(lgbm_ranker, eval_rows, data.BASE_FEATS, lgbm_keys)
    comp_ranker, comp_keys = lgbm_branch.fit_zero_shot(source_rows, data.COMP_FEATS, seed)
    s_comp = lgbm_branch.predict(comp_ranker, eval_rows, data.COMP_FEATS, comp_keys)

    cnn_model = cnn_branch.train_zero_shot(_case_subset(cnn_cd_all, source_rows))
    s_cnn, y_eval = cnn_branch.dense_scores_by_row(cnn_model, _case_subset(cnn_cd_all, eval_rows), eval_rows)

    patch_model = patch_branch.train_zero_shot(_case_subset(patch_cd_all, source_rows))
    s_patch, _ = patch_branch.dense_scores_by_row(patch_model, _case_subset(patch_cd_all, eval_rows), eval_rows)

    import temporal_frequency_model as tfm
    tf_train = _case_subset(tf_cd_all, source_rows)
    X_tr, Y_tr, _, _ = tfm.make_windows(tf_train, stride=tfm.STRIDE_TRAIN)
    tf_model = tfm.train_freq_model(X_tr, Y_tr)
    s_tf, _ = tempfreq_branch.dense_scores_by_row(tf_model, _case_subset(tf_cd_all, eval_rows), eval_rows)

    return {"lgbm": s_lgbm, "compression": s_comp, "cnn": s_cnn, "patch": s_patch, "tempfreq": s_tf}, y_eval.astype(int)


def build_reference(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed):
    """ONE inner-3-fold OOF source-CDF reference for this held-out domain,
    from its source pool (the other 4 domains). Reused across all seeds and
    both configs for this held_out domain."""
    source_rows = [r for r in rows if r["dataset"] != held_out]
    import train_eval_bisfd_pooled_split as bisfd
    inner_folds = bisfd.group_kfold_splits(source_rows, k=N_INNER_FOLDS, seed=seed)
    oof = {b: [] for b in fusion.BRANCHES}
    for fold_idx, (inner_train, inner_val) in enumerate(inner_folds):
        if not inner_train or not inner_val:
            continue
        scores, _ = zero_shot_scores(inner_train, inner_val, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
        for b in fusion.BRANCHES:
            oof[b].append(scores[b])
        print(f"  [{held_out}] reference inner fold {fold_idx} done", flush=True)
    return fusion.build_source_cdf_reference({b: np.concatenate(oof[b]) for b in fusion.BRANCHES})


def run_cell(held_out, seed, rows, cnn_cd_all, patch_cd_all, tf_cd_all, reference, lookup):
    folds = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=ADAPT_FRAC, verbose=False)
    fold = folds[held_out]
    source_rows, adapt_rows, test_rows = fold["source"], fold["adapt"], fold["test"]

    torch.manual_seed(seed)
    # LGBM: base = zero-shot fit; activity_ext = continued boosting on adapt
    lgbm_ranker, lgbm_keys = lgbm_branch.fit_zero_shot(source_rows, data.BASE_FEATS, seed)
    base_lgbm = lgbm_branch.predict(lgbm_ranker, test_rows, data.BASE_FEATS, lgbm_keys)
    ft_lgbm_ranker = lgbm_branch.fit_finetuned(lgbm_ranker, lgbm_keys, adapt_rows, data.BASE_FEATS, seed)
    ext_lgbm = lgbm_branch.predict(ft_lgbm_ranker, test_rows, data.BASE_FEATS, lgbm_keys)

    comp_ranker, comp_keys = lgbm_branch.fit_zero_shot(source_rows, data.COMP_FEATS, seed)
    base_comp = lgbm_branch.predict(comp_ranker, test_rows, data.COMP_FEATS, comp_keys)
    ft_comp_ranker = lgbm_branch.fit_finetuned(comp_ranker, comp_keys, adapt_rows, data.COMP_FEATS, seed)
    ext_comp = lgbm_branch.predict(ft_comp_ranker, test_rows, data.COMP_FEATS, comp_keys)

    cnn_train = _case_subset(cnn_cd_all, source_rows)
    cnn_adapt = _case_subset(cnn_cd_all, adapt_rows)
    cnn_test = _case_subset(cnn_cd_all, test_rows)
    base_cnn, ext_cnn, y_test = cnn_branch.run_zero_shot_and_finetune(
        cnn_train, cnn_adapt, cnn_test, test_rows, seed, CNN_HPARAMS["epochs"], CNN_HPARAMS["lr"])

    patch_train = _case_subset(patch_cd_all, source_rows)
    patch_adapt = _case_subset(patch_cd_all, adapt_rows)
    patch_test = _case_subset(patch_cd_all, test_rows)
    base_patch, ext_patch, _ = patch_branch.run_zero_shot_and_finetune(
        patch_train, patch_adapt, patch_test, test_rows, seed, PATCH_HPARAMS["epochs"], PATCH_HPARAMS["lr"])

    tf_train = _case_subset(tf_cd_all, source_rows)
    tf_adapt = _case_subset(tf_cd_all, adapt_rows)
    tf_test = _case_subset(tf_cd_all, test_rows)
    # base config: plain tempfreq (no activity input)
    base_tf, _, _ = tempfreq_branch.run_zero_shot_and_finetune(
        tf_train, tf_adapt, tf_test, test_rows, seed, TEMPFREQ_HPARAMS["epochs"], TEMPFREQ_HPARAMS["lr"])
    # activity_ext config: +ext activity-input variant
    act_mean, act_std = tempfreq_branch.rgb_prev_stats(source_rows, lookup)
    ext_tf, _ = tempfreq_branch.run_finetune_activity(
        tf_train, tf_adapt, tf_test, test_rows, seed,
        TEMPFREQ_HPARAMS["epochs"], TEMPFREQ_HPARAMS["lr"], lookup, act_mean, act_std)

    base_scores = {"lgbm": base_lgbm, "compression": base_comp, "cnn": base_cnn, "patch": base_patch, "tempfreq": base_tf}
    ext_scores = {"lgbm": ext_lgbm, "compression": ext_comp, "cnn": ext_cnn, "patch": ext_patch, "tempfreq": ext_tf}

    smoothed_base, _ = fusion.fuse(base_scores, reference, test_rows)
    smoothed_ext, _ = fusion.fuse(ext_scores, reference, test_rows)

    return {
        "held_out": held_out, "seed": seed,
        "n_source": len(source_rows), "n_adapt": len(adapt_rows), "n_test": len(test_rows),
        "base": metrics.full_metrics(y_test, smoothed_base),
        "activity_ext": metrics.full_metrics(y_test, smoothed_ext),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--domains", nargs="+", default=None)
    ap.add_argument("--out-dir", default=paths.RESULTS_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    domains = args.domains or data.DOMAINS

    print(paths.check(), flush=True)
    rows = data.load_rows()
    lookup = tempfreq_branch.build_rgb_prev_lookup(rows)
    print(f"rows={len(rows)}", flush=True)

    print("extracting CNN maps (all rows, seed-independent)...", flush=True)
    cnn_cd_all = cnn_branch.build_all_case_maps(rows)
    print("extracting patch maps...", flush=True)
    patch_cd_all = patch_branch.build_all_case_maps(rows)
    print("extracting tempfreq signals...", flush=True)
    tf_cd_all = tempfreq_branch.build_all_case_maps(rows)

    all_results = []
    for held_out in domains:
        t0 = time.time()
        reference = build_reference(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed=args.seeds[0])
        print(f"[{held_out}] reference built in {time.time()-t0:.0f}s", flush=True)
        for seed in args.seeds:
            t0 = time.time()
            r = run_cell(held_out, seed, rows, cnn_cd_all, patch_cd_all, tf_cd_all, reference, lookup)
            all_results.append(r)
            with open(f"{args.out_dir}/lodo_adapt_results.json", "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"[{held_out}] seed={seed}: base AUC={r['base']['auc']:.4f} "
                  f"activity_ext AUC={r['activity_ext']['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    macro_base = np.mean([r["base"]["auc"] for r in all_results])
    macro_ext = np.mean([r["activity_ext"]["auc"] for r in all_results])
    print(f"\nmacro AUC: base={macro_base:.4f} activity_ext={macro_ext:.4f} "
          f"delta={macro_ext-macro_base:+.4f}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
