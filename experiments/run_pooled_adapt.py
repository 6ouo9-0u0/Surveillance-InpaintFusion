#!/usr/bin/env python
"""DA folded INTO the pooled protocol (not just LODO): trains the base 5-way
model on the pooled 70:15:15 train split (same split_manifest as
run_pooled.py, so directly comparable), then for EACH domain carves a small
labeled adapt-set out of THAT domain's own val_rows and fine-tunes every
branch on it (same warm-start mechanism as run_lodo_adapt.py -- LGBM
continued boosting, neural branches continued gradient descent, TempFreq's
+ext activity input), scoring both the zero-shot ("base") and fine-tuned
("activity_ext") model on the SAME test_rows for that domain.

This answers a different question than run_lodo_adapt.py's LODO+adapt: not
"can a small adapt-set rescue a domain the model never saw," but "does a
small extra domain-specific nudge help even a model that already saw a
little of every domain during pooled training." Both are real experiments;
neither substitutes for the other.

Usage: python run_pooled_adapt.py --seeds 0 1 2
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

N_INNER_FOLDS = 3
ADAPT_FRAC = 0.2  # fraction of each domain's OWN val groups used as its adapt-set
CNN_HPARAMS = {"epochs": 5, "lr": 1e-4}
PATCH_HPARAMS = {"epochs": 10, "lr": 5e-4}
TEMPFREQ_HPARAMS = {"epochs": 10, "lr": 5e-3}  # fine-tune stage; source stage keeps its own 15@1e-3 (temporal_frequency_model.EPOCHS/LR)


def _case_subset(cd, rows):
    cases = {r["case"] for r in rows}
    return {c: v for c, v in cd.items() if c in cases}


def zero_shot_scores(train_rows, eval_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed):
    torch.manual_seed(seed)
    lgbm_ranker, lgbm_keys = lgbm_branch.fit_zero_shot(train_rows, data.BASE_FEATS, seed)
    s_lgbm = lgbm_branch.predict(lgbm_ranker, eval_rows, data.BASE_FEATS, lgbm_keys)
    comp_ranker, comp_keys = lgbm_branch.fit_zero_shot(train_rows, data.COMP_FEATS, seed)
    s_comp = lgbm_branch.predict(comp_ranker, eval_rows, data.COMP_FEATS, comp_keys)

    cnn_model = cnn_branch.train_zero_shot(_case_subset(cnn_cd_all, train_rows))
    s_cnn, y_eval = cnn_branch.dense_scores_by_row(cnn_model, _case_subset(cnn_cd_all, eval_rows), eval_rows)

    patch_model = patch_branch.train_zero_shot(_case_subset(patch_cd_all, train_rows))
    s_patch, _ = patch_branch.dense_scores_by_row(patch_model, _case_subset(patch_cd_all, eval_rows), eval_rows)

    import temporal_frequency_model as tfm
    tf_train = _case_subset(tf_cd_all, train_rows)
    X_tr, Y_tr, _, _ = tfm.make_windows(tf_train, stride=tfm.STRIDE_TRAIN)
    tf_model = tfm.train_freq_model(X_tr, Y_tr)
    s_tf, _ = tempfreq_branch.dense_scores_by_row(tf_model, _case_subset(tf_cd_all, eval_rows), eval_rows)

    scores = {"lgbm": s_lgbm, "compression": s_comp, "cnn": s_cnn, "patch": s_patch, "tempfreq": s_tf}
    models = {"lgbm": (lgbm_ranker, lgbm_keys), "compression": (comp_ranker, comp_keys),
              "cnn": cnn_model, "patch": patch_model, "tempfreq": tf_model}
    return scores, y_eval.astype(int), models


def build_reference(train_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed):
    import train_eval_bisfd_pooled_split as bisfd
    inner_folds = bisfd.group_kfold_splits(train_rows, k=N_INNER_FOLDS, seed=seed)
    oof = {b: [] for b in fusion.BRANCHES}
    for fold_idx, (inner_train, inner_val) in enumerate(inner_folds):
        if not inner_train or not inner_val:
            continue
        scores, _, _ = zero_shot_scores(inner_train, inner_val, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
        for b in fusion.BRANCHES:
            oof[b].append(scores[b])
        print(f"  reference inner fold {fold_idx} done", flush=True)
    return fusion.build_source_cdf_reference({b: np.concatenate(oof[b]) for b in fusion.BRANCHES})


def domain_adapt_split(val_rows, domain, seed, adapt_frac=ADAPT_FRAC):
    """Carves this domain's own val_rows into (adapt, remaining) by group
    hash -- same deterministic mechanism as splits.lodo_adapt_splits, applied
    within one domain's val groups instead of a whole held-out domain."""
    import train_eval_bisfd_pooled_split as bisfd
    dom_rows = [r for r in val_rows if r["dataset"] == domain]
    groups = sorted({r["_group"] for r in dom_rows})
    adapt_groups = {g for g in groups if (bisfd._raw_hash_value(domain, g, seed) / 2.0 ** 64) < adapt_frac}
    adapt_rows = [r for r in dom_rows if r["_group"] in adapt_groups]
    return adapt_rows


def run_one_seed(seed, main_rows, cnn_cd_all, patch_cd_all, tf_cd_all, lookup, out_dir):
    train_rows, val_rows, test_rows, split_summary = splits.pooled_70_15_15(main_rows, seed)
    print(f"[seed={seed}] split: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}", flush=True)

    print(f"[seed={seed}] building source-CDF reference...", flush=True)
    reference = build_reference(train_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed)

    print(f"[seed={seed}] official zero-shot pass on train_rows...", flush=True)
    zs_scores, y_test_base, models = zero_shot_scores(train_rows, test_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
    smoothed_base, _ = fusion.fuse(zs_scores, reference, test_rows)
    base_full = metrics.full_metrics(y_test_base, smoothed_base)

    per_domain_result = {}
    for dom in data.DOMAINS:
        dom_test_mask = np.array([r["dataset"] == dom for r in test_rows])
        if dom_test_mask.sum() == 0:
            continue
        y_dom_test = y_test_base[dom_test_mask]
        s_dom_base = smoothed_base[dom_test_mask]
        dom_test_rows = [r for r, m in zip(test_rows, dom_test_mask) if m]
        if len(set(y_dom_test.tolist())) < 2:
            continue
        base_metrics = metrics.full_metrics(y_dom_test, s_dom_base)

        adapt_rows = domain_adapt_split(val_rows, dom, seed)
        if len(adapt_rows) < 5:
            print(f"  [{dom}] adapt-set too small ({len(adapt_rows)} rows), skipping activity_ext", flush=True)
            per_domain_result[dom] = {"base": base_metrics, "activity_ext": None, "n_adapt": len(adapt_rows)}
            continue

        torch.manual_seed(seed)
        lgbm_ranker, lgbm_keys = models["lgbm"]
        ft_lgbm = lgbm_branch.fit_finetuned(lgbm_ranker, lgbm_keys, adapt_rows, data.BASE_FEATS, seed)
        s_lgbm = lgbm_branch.predict(ft_lgbm, dom_test_rows, data.BASE_FEATS, lgbm_keys)

        comp_ranker, comp_keys = models["compression"]
        ft_comp = lgbm_branch.fit_finetuned(comp_ranker, comp_keys, adapt_rows, data.COMP_FEATS, seed)
        s_comp = lgbm_branch.predict(ft_comp, dom_test_rows, data.COMP_FEATS, comp_keys)

        cnn_adapt_cd = _case_subset(cnn_cd_all, adapt_rows)
        cnn_test_cd = _case_subset(cnn_cd_all, dom_test_rows)
        import copy
        cnn_model = copy.deepcopy(models["cnn"])
        X_adapt, Y_adapt, _, _, _ = __import__("forensic_map_encoder_model_a").make_windows(
            cnn_adapt_cd, stride=__import__("forensic_map_encoder_model_a").STRIDE_TRAIN)
        cnn_model = cnn_branch.finetune(cnn_model, X_adapt, Y_adapt, seed, CNN_HPARAMS["epochs"], CNN_HPARAMS["lr"])
        s_cnn, _ = cnn_branch.dense_scores_by_row(cnn_model, cnn_test_cd, dom_test_rows)

        patch_adapt_cd = _case_subset(patch_cd_all, adapt_rows)
        patch_test_cd = _case_subset(patch_cd_all, dom_test_rows)
        import patch_mil_model as pmm
        patch_model = copy.deepcopy(models["patch"])
        X_adapt_p, Y_adapt_p, _, _ = pmm.make_windows(patch_adapt_cd, stride=pmm.STRIDE_TRAIN)
        patch_model = patch_branch.finetune(patch_model, X_adapt_p, Y_adapt_p, seed,
                                             PATCH_HPARAMS["epochs"], PATCH_HPARAMS["lr"])
        s_patch, _ = patch_branch.dense_scores_by_row(patch_model, patch_test_cd, dom_test_rows)

        # +ext changes TempFreq's input dimensionality (adds the activity channel), so
        # there is no "continue from the plain zero-shot model" path for this branch --
        # same as run_lodo_adapt.py, it retrains from scratch WITH the activity input on
        # the full pooled train_rows, then fine-tunes on this domain's adapt-set.
        tf_train_cd = _case_subset(tf_cd_all, train_rows)
        tf_adapt_cd = _case_subset(tf_cd_all, adapt_rows)
        tf_test_cd = _case_subset(tf_cd_all, dom_test_rows)
        act_mean, act_std = tempfreq_branch.rgb_prev_stats(train_rows, lookup)
        s_tf, _ = tempfreq_branch.run_finetune_activity(
            tf_train_cd, tf_adapt_cd, tf_test_cd, dom_test_rows, seed,
            TEMPFREQ_HPARAMS["epochs"], TEMPFREQ_HPARAMS["lr"], lookup, act_mean, act_std)

        ext_scores = {"lgbm": s_lgbm, "compression": s_comp, "cnn": s_cnn, "patch": s_patch, "tempfreq": s_tf}
        smoothed_ext, _ = fusion.fuse(ext_scores, reference, dom_test_rows)
        ext_metrics = metrics.full_metrics(y_dom_test, smoothed_ext)

        per_domain_result[dom] = {"base": base_metrics, "activity_ext": ext_metrics, "n_adapt": len(adapt_rows)}
        print(f"  [{dom}] base AUC={base_metrics['auc']:.4f} activity_ext AUC={ext_metrics['auc']:.4f} "
              f"(n_adapt={len(adapt_rows)})", flush=True)

    result = {"seed": seed, "split_summary": split_summary, "pooled_base_full": base_full,
              "per_domain": per_domain_result}
    with open(f"{out_dir}/pooled_adapt_seed{seed}.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out-dir", default=paths.RESULTS_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(paths.check(), flush=True)
    main_rows = data.load_rows()
    lookup = tempfreq_branch.build_rgb_prev_lookup(main_rows)
    print(f"main_rows={len(main_rows)}", flush=True)

    print("extracting CNN maps...", flush=True)
    cnn_cd_all = cnn_branch.build_all_case_maps(main_rows)
    print("extracting patch maps...", flush=True)
    patch_cd_all = patch_branch.build_all_case_maps(main_rows)
    print("extracting tempfreq signals...", flush=True)
    tf_cd_all = tempfreq_branch.build_all_case_maps(main_rows)

    results = []
    for seed in args.seeds:
        t0 = time.time()
        results.append(run_one_seed(seed, main_rows, cnn_cd_all, patch_cd_all, tf_cd_all, lookup, args.out_dir))
        print(f"[seed={seed}] done in {time.time()-t0:.0f}s", flush=True)

    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
