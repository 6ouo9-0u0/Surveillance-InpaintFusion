#!/usr/bin/env python
"""DA On/Off with an identical model structure: the temporal-frequency branch
uses the same 35-D input (34 spectral + z-scored rgb_prev activity) in the
source-CDF reference, the zero-shot (DA off) model and the adapted (DA on)
model. DA off and DA on share one source-trained TF model; DA on is that model
fine-tuned on the adapt split. All other branches follow train_cell().

Also re-runs the branch / smoothing / calibration ablation (score_configs) for
both settings against the new 35-D reference, and against the old 34-D
reference for comparison.

Usage: python3 run_da_onoff_35d.py --domains sbi cdnet --seeds 0 1 2 3 4 5
Output: results/da_onoff_35d/<domain>_seed<s>.json (+ .npz raw scores)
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
import lgbm_branch
import cnn_branch
import patch_branch
import tempfreq_branch
import temporal_frequency_model as tfm
import run_lodo_adapt as rla
from run_ablation_lodo_adapt_6seed import score_configs, ALL_BRANCHES

OUT_DIR = "results/da_onoff_35d"


def tf_activity_model(train_rows, train_cd, lookup, seed):
    """Source-trained 35-D TF model (same procedure as run_finetune_activity)."""
    torch.manual_seed(seed)
    mean, std = tempfreq_branch.rgb_prev_stats(train_rows, lookup)
    activity = (lookup, mean, std)
    X, Y, c, f = tfm.make_windows(train_cd, stride=tfm.STRIDE_TRAIN)
    X = tempfreq_branch._augment_activity(X, c, f, *activity)
    return tfm.train_freq_model(X, Y), activity


def build_reference_35d(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, lookup, seed):
    """Same inner-3-fold OOF reference as rla.build_reference, but the TF
    branch is the 35-D activity model."""
    source_rows = [r for r in rows if r["dataset"] != held_out]
    import train_eval_bisfd_pooled_split as bisfd
    inner_folds = bisfd.group_kfold_splits(source_rows, k=rla.N_INNER_FOLDS, seed=seed)
    oof = {b: [] for b in fusion.BRANCHES}
    oof_old_tf = []
    for fold_idx, (inner_train, inner_val) in enumerate(inner_folds):
        if not inner_train or not inner_val:
            continue
        scores, _ = rla.zero_shot_scores(inner_train, inner_val, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
        oof_old_tf.append(scores["tempfreq"])
        model, activity = tf_activity_model(inner_train, rla._case_subset(tf_cd_all, inner_train), lookup, seed)
        scores["tempfreq"], _ = tempfreq_branch.dense_scores_by_row(
            model, rla._case_subset(tf_cd_all, inner_val), inner_val, activity=activity)
        for b in fusion.BRANCHES:
            oof[b].append(scores[b])
        print(f"  [{held_out}] reference inner fold {fold_idx} done", flush=True)
    oof = {b: np.concatenate(v) for b, v in oof.items()}
    ref35 = fusion.build_source_cdf_reference(oof)
    ref34 = fusion.build_source_cdf_reference({**oof, "tempfreq": np.concatenate(oof_old_tf)})
    return ref35, ref34


def train_cell_35d(held_out, seed, rows, lookup, cnn_cd_all, patch_cd_all, tf_cd_all):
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
    # TF: one 35-D source model -> zero-shot scores, then fine-tune -> adapted scores
    tf_test = sub(tf_cd_all, test_rows)
    model, activity = tf_activity_model(source_rows, sub(tf_cd_all, source_rows), lookup, seed)
    base_tf, _ = tempfreq_branch.dense_scores_by_row(model, tf_test, test_rows, activity=activity)
    X_ad, Y_ad, c_ad, f_ad = tfm.make_windows(sub(tf_cd_all, adapt_rows), stride=tfm.STRIDE_TRAIN)
    X_ad = tempfreq_branch._augment_activity(X_ad, c_ad, f_ad, *activity)
    model = tempfreq_branch.finetune(model, X_ad, Y_ad, seed, rla.TEMPFREQ_HPARAMS["epochs"],
                                     rla.TEMPFREQ_HPARAMS["lr"])
    ext_tf, _ = tempfreq_branch.dense_scores_by_row(model, tf_test, test_rows, activity=activity)
    base = {"lgbm": base_lgbm, "compression": base_comp, "cnn": base_cnn, "patch": base_patch, "tempfreq": base_tf}
    ext = {"lgbm": ext_lgbm, "compression": ext_comp, "cnn": ext_cnn, "patch": ext_patch, "tempfreq": ext_tf}
    return base, ext, y_test, test_rows, len(adapt_rows)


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
        todo = [s for s in args.seeds if not os.path.exists(f"{OUT_DIR}/{held_out}_seed{s}.json")]
        if not todo:
            continue
        t0 = time.time()
        ref_path = f"{OUT_DIR}/reference_{held_out}.npz"
        if os.path.exists(ref_path):
            z = np.load(ref_path)
            ref35 = {b: z["r35_" + b] for b in ALL_BRANCHES}
            ref34 = {b: z["r34_" + b] for b in ALL_BRANCHES}
        else:
            ref35, ref34 = build_reference_35d(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, lookup, seed=0)
            np.savez(ref_path, **{"r35_" + b: ref35[b] for b in ALL_BRANCHES},
                     **{"r34_" + b: ref34[b] for b in ALL_BRANCHES})
        print(f"[{held_out}] reference ready ({time.time()-t0:.0f}s)", flush=True)
        for seed in todo:
            t0 = time.time()
            base, ext, y, test_rows, n_adapt = train_cell_35d(held_out, seed, rows, lookup,
                                                              cnn_cd_all, patch_cd_all, tf_cd_all)
            res = {"held_out": held_out, "seed": seed, "n_adapt": n_adapt, "reference_seed": 0,
                   "da_off_ref35": score_configs(base, ref35, test_rows, y),
                   "da_on_ref35": score_configs(ext, ref35, test_rows, y),
                   "da_off_ref34": score_configs(base, ref34, test_rows, y),
                   "da_on_ref34": score_configs(ext, ref34, test_rows, y)}
            np.savez_compressed(f"{OUT_DIR}/{held_out}_seed{seed}.npz", y=np.asarray(y, dtype=np.int8),
                                case=np.array([r["case"] for r in test_rows]),
                                **{"off_" + b: np.asarray(base[b]) for b in ALL_BRANCHES},
                                **{"on_" + b: np.asarray(ext[b]) for b in ALL_BRANCHES})
            with open(f"{OUT_DIR}/{held_out}_seed{seed}.json", "w") as f:
                json.dump(res, f, indent=2)
            print(f"[{held_out}] seed={seed} ({time.time()-t0:.0f}s) full AUC  off={res['da_off_ref35']['full']:.4f}"
                  f"  on={res['da_on_ref35']['full']:.4f}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
