#!/usr/bin/env python
"""Pooled 70:15:15 (+IITB) and in-domain 70:15:15 re-run under the unified
35-D model structure used by run_da_onoff_35d.py:

  - temporal-frequency branch = 35-D (34 spectral + z-scored rgb_prev) in the
    source-CDF reference, the zero-shot model and the adapted model;
  - DA off and DA on share the same source-trained models; DA on fine-tunes
    copies of them on the adapt rows (LGBM continued boosting +800 trees,
    CNN 5 ep @1e-4, Patch 10 ep @5e-4, TF 10 ep @5e-3).

Splits are unchanged from run_pooled_adapt.py (pooled: per-domain adapt set =
20% of that domain's own val groups) and run_indomain.py (70:15:15 per
domain), so results are directly comparable with the earlier runs.

Usage:
  python3 run_pooled_indomain_35d.py pooled   --seeds 0 1 2
  python3 run_pooled_indomain_35d.py indomain --seeds 0 1 --domains cdnet sbi
Output: results/pooled_indomain_35d/{pooled_seed<s>,indomain_<dom>_seed<s>}.json
"""
import argparse
import copy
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
import temporal_frequency_model as tfm
import forensic_map_encoder_model_a as fmea
import patch_mil_model as pmm
import run_lodo_adapt as rla
from run_pooled_adapt import domain_adapt_split
from run_da_onoff_35d import tf_activity_model

OUT_DIR = "results/pooled_indomain_35d"
B = list(fusion.BRANCHES)
sub = rla._case_subset


def fit_sources(train_rows, cd, lookup, seed):
    cnn_cd, patch_cd, tf_cd = cd
    torch.manual_seed(seed)
    m = {"lgbm": lgbm_branch.fit_zero_shot(train_rows, data.BASE_FEATS, seed),
         "compression": lgbm_branch.fit_zero_shot(train_rows, data.COMP_FEATS, seed)}
    torch.manual_seed(seed)
    m["cnn"] = cnn_branch.train_zero_shot(sub(cnn_cd, train_rows))
    torch.manual_seed(seed)
    m["patch"] = patch_branch.train_zero_shot(sub(patch_cd, train_rows))
    m["tempfreq"] = tf_activity_model(train_rows, sub(tf_cd, train_rows), lookup, seed)
    return m


def score(m, rows, cd):
    cnn_cd, patch_cd, tf_cd = cd
    s = {"lgbm": lgbm_branch.predict(m["lgbm"][0], rows, data.BASE_FEATS, m["lgbm"][1]),
         "compression": lgbm_branch.predict(m["compression"][0], rows, data.COMP_FEATS, m["compression"][1])}
    s["cnn"], y = cnn_branch.dense_scores_by_row(m["cnn"], sub(cnn_cd, rows), rows)
    s["patch"], _ = patch_branch.dense_scores_by_row(m["patch"], sub(patch_cd, rows), rows)
    model, activity = m["tempfreq"]
    s["tempfreq"], _ = tempfreq_branch.dense_scores_by_row(model, sub(tf_cd, rows), rows, activity=activity)
    return s, np.asarray(y).astype(int)


def adapt(m, adapt_rows, cd, seed):
    cnn_cd, patch_cd, tf_cd = cd
    a = {"lgbm": (lgbm_branch.fit_finetuned(m["lgbm"][0], m["lgbm"][1], adapt_rows, data.BASE_FEATS, seed), m["lgbm"][1]),
         "compression": (lgbm_branch.fit_finetuned(m["compression"][0], m["compression"][1], adapt_rows,
                                                   data.COMP_FEATS, seed), m["compression"][1])}
    X, Y, _, _, _ = fmea.make_windows(sub(cnn_cd, adapt_rows), stride=fmea.STRIDE_TRAIN)
    a["cnn"] = cnn_branch.finetune(copy.deepcopy(m["cnn"]), X, Y, seed, rla.CNN_HPARAMS["epochs"], rla.CNN_HPARAMS["lr"])
    X, Y, _, _ = pmm.make_windows(sub(patch_cd, adapt_rows), stride=pmm.STRIDE_TRAIN)
    a["patch"] = patch_branch.finetune(copy.deepcopy(m["patch"]), X, Y, seed, rla.PATCH_HPARAMS["epochs"],
                                       rla.PATCH_HPARAMS["lr"])
    del X
    model, activity = m["tempfreq"]
    X, Y, c, f = tfm.make_windows(sub(tf_cd, adapt_rows), stride=tfm.STRIDE_TRAIN)
    X = tempfreq_branch._augment_activity(X, c, f, *activity)
    a["tempfreq"] = (tempfreq_branch.finetune(copy.deepcopy(model), X, Y, seed, rla.TEMPFREQ_HPARAMS["epochs"],
                                              rla.TEMPFREQ_HPARAMS["lr"]), activity)
    return a


def reference_35d(train_rows, cd, lookup, seed):
    import train_eval_bisfd_pooled_split as bisfd
    oof = {b: [] for b in B}
    for i, (itr, iva) in enumerate(bisfd.group_kfold_splits(train_rows, k=rla.N_INNER_FOLDS, seed=seed)):
        if not itr or not iva:
            continue
        s, _ = score(fit_sources(itr, cd, lookup, seed), iva, cd)
        for b in B:
            oof[b].append(s[b])
        print(f"  reference inner fold {i} done", flush=True)
    return fusion.build_source_cdf_reference({b: np.concatenate(v) for b, v in oof.items()})


def run_pooled(seed, main_rows, iitb_rows, cd, lookup):
    train_rows, val_rows, test_rows, split_summary = splits.pooled_70_15_15(main_rows, seed)
    t0 = time.time()
    ref = reference_35d(train_rows, cd, lookup, seed)
    print(f"[pooled seed={seed}] reference {time.time()-t0:.0f}s", flush=True)
    m = fit_sources(train_rows, cd, lookup, seed)
    eval_rows = test_rows + iitb_rows
    s, y = score(m, eval_rows, cd)
    sm, _ = fusion.fuse(s, ref, eval_rows)
    nt = len(test_rows)
    y_test, s_test = y[:nt], sm[:nt]
    res = {"seed": seed, "split_summary": split_summary, "pooled_test": metrics.full_metrics(y_test, s_test),
           "iitb": metrics.full_metrics(y[nt:], sm[nt:]), "per_domain": {}}
    for d in data.DOMAINS:
        mask = np.array([r["dataset"] == d for r in test_rows])
        if mask.sum() == 0 or len(set(y_test[mask].tolist())) < 2:
            continue
        dom_test = [r for r, k in zip(test_rows, mask) if k]
        entry = {"base": metrics.full_metrics(y_test[mask], s_test[mask])}
        adapt_rows = domain_adapt_split(val_rows, d, seed)
        entry["n_adapt"] = len(adapt_rows)
        if len(adapt_rows) >= 5:
            sa, ya = score(adapt(m, adapt_rows, cd, seed), dom_test, cd)
            sma, _ = fusion.fuse(sa, ref, dom_test)
            entry["activity_ext"] = metrics.full_metrics(ya, sma)
        else:
            entry["activity_ext"] = None
        res["per_domain"][d] = entry
        ext = entry["activity_ext"]["auc"] if entry["activity_ext"] else float("nan")
        print(f"  [pooled seed={seed}] {d}: base={entry['base']['auc']:.4f} adapt={ext:.4f} (n_adapt={len(adapt_rows)})",
              flush=True)
    json.dump(res, open(f"{OUT_DIR}/pooled_seed{seed}.json", "w"), indent=2)
    print(f"[pooled seed={seed}] iitb={res['iitb']['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)


def run_indomain(dom, seed, rows, cd, lookup):
    fold = splits.indomain_701020_splits(rows, seed=seed, fracs=(0.7, 0.15, 0.15), verbose=False)[dom]
    pre, ad, te = fold["pretrain"], fold["adapt"], fold["test"]
    t0 = time.time()
    ref = reference_35d(pre, cd, lookup, seed)
    m = fit_sources(pre, cd, lookup, seed)
    s, y = score(m, te, cd)
    sa, _ = score(adapt(m, ad, cd, seed), te, cd)
    res = {"domain": dom, "seed": seed, "n_pretrain": len(pre), "n_adapt": len(ad), "n_test": len(te),
           "fracs": [0.7, 0.15, 0.15],
           "pretrain_70": metrics.full_metrics(y, fusion.fuse(s, ref, te)[0]),
           "pretrain_70_plus_adapt": metrics.full_metrics(y, fusion.fuse(sa, ref, te)[0])}
    json.dump(res, open(f"{OUT_DIR}/indomain_{dom}_seed{seed}.json", "w"), indent=2)
    print(f"[indomain {dom} seed={seed}] base={res['pretrain_70']['auc']:.4f} "
          f"adapt={res['pretrain_70_plus_adapt']['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pooled", "indomain"])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=data.DOMAINS)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(paths.check(), flush=True)
    rows = data.load_rows()
    iitb = data.load_iitb_rows() if args.mode == "pooled" else []
    lookup = tempfreq_branch.build_rgb_prev_lookup(rows + iitb)
    cd = (cnn_branch.build_all_case_maps(rows + iitb), patch_branch.build_all_case_maps(rows + iitb),
          tempfreq_branch.build_all_case_maps(rows + iitb))
    for s in args.seeds:
        if args.mode == "pooled":
            if not os.path.exists(f"{OUT_DIR}/pooled_seed{s}.json"):
                run_pooled(s, rows, iitb, cd, lookup)
        else:
            for d in args.domains:
                if not os.path.exists(f"{OUT_DIR}/indomain_{d}_seed{s}.json"):
                    run_indomain(d, s, rows, cd, lookup)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
