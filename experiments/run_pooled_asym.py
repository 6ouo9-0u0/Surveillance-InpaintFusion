#!/usr/bin/env python
"""Pooled 70:15:15 + IITB rerun that SAVES per-frame branch scores, so the
fused score can be re-smoothed without retraining. Same training path as
run_ablation_pooled.py (inner 3-fold OOF source-CDF reference, then fit on
train, score val+test+IITB). For each seed reports, for smoother in
{K=32 causal mean (paper), asymmetric EMA rise 1.0 / decay 0.01}:
  full + 5 leave-one-branch-out configs, no smoothing, no calibration;
  test macro/worst over the five domains and IITB AUC.
The K=32 'full' row must reproduce results/ablation_pooled_seed<s>.json up to
GPU nondeterminism of the neural branches (reported as repro).

Usage: CUDA_VISIBLE_DEVICES=<g> python3 run_pooled_asym.py --seeds 0
Output: results/pooled_asym/seed<s>.json, seed<s>_scores.npz
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)

import paths  # noqa: F401
import data
import splits
import fusion
import metrics
from run_pooled import train_and_score_all_branches, N_INNER_FOLDS

OUT = "results/pooled_asym"
ALL_BRANCHES = list(fusion.BRANCHES)
UP, DN = 1.0, 0.01


def asym_smooth(fused, rows):
    order = defaultdict(list)
    for i, r in enumerate(rows):
        order[(r["dataset"], r["case"])].append(i)
    out = np.zeros(len(fused))
    for ix in order.values():
        ix = sorted(ix, key=lambda i: int(rows[i]["frame"]))
        s = fused[ix[0]]
        for i in ix:
            x = fused[i]
            s += (UP if x > s else DN) * (x - s)
            out[i] = s
    return out


def calibrated_mean(scores, reference, branches):
    return np.mean(np.stack([metrics.source_cdf_transform(reference[b], scores[b]) for b in branches]), axis=0)


def evaluate(s, y, test_rows, n_val, n_test):
    s_test, y_test = s[n_val:n_val + n_test], y[n_val:n_val + n_test]
    per = {}
    for d in data.DOMAINS:
        m = np.array([r["dataset"] == d for r in test_rows])
        if m.sum() and len(set(y_test[m].tolist())) == 2:
            per[d] = metrics.full_metrics(y_test[m], s_test[m])["auc"]
    macro, worst = metrics.aggregate_by_domain(per, data.DOMAINS)
    iitb = metrics.full_metrics(y[n_val + n_test:], s[n_val + n_test:])["auc"]
    return {"macro_auc": macro, "worst_auc": worst, "iitb_auc": iitb, "per_domain_auc": per}


def run_one_seed(seed, main_rows, iitb_rows, cnn_cd_all, patch_cd_all, tf_cd_all):
    train_rows, val_rows, test_rows, _ = splits.pooled_70_15_15(main_rows, seed)
    import train_eval_bisfd_pooled_split as bisfd
    oof = {b: [] for b in ALL_BRANCHES}
    for fi, (itr, iva) in enumerate(bisfd.group_kfold_splits(train_rows, k=N_INNER_FOLDS, seed=seed)):
        if not itr or not iva:
            continue
        cases = {r["case"] for r in itr + iva}
        sc, _ = train_and_score_all_branches(itr, iva,
                                             {c: v for c, v in cnn_cd_all.items() if c in cases},
                                             {c: v for c, v in patch_cd_all.items() if c in cases},
                                             {c: v for c, v in tf_cd_all.items() if c in cases}, seed)
        for b in ALL_BRANCHES:
            oof[b].append(sc[b])
        print(f"[seed={seed}] inner fold {fi} done", flush=True)
    ref_raw = {b: np.concatenate(oof[b]) for b in ALL_BRANCHES}
    reference = fusion.build_source_cdf_reference(ref_raw)

    eval_rows = val_rows + test_rows + iitb_rows
    scores, y = train_and_score_all_branches(train_rows, eval_rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed)
    y = np.asarray(y).astype(int)
    n_val, n_test = len(val_rows), len(test_rows)
    np.savez_compressed(f"{OUT}/seed{seed}_scores.npz", y=y, n_val=n_val, n_test=n_test,
                        **{"s_" + b: np.asarray(scores[b]) for b in ALL_BRANCHES},
                        **{"ref_" + b: ref_raw[b] for b in ALL_BRANCHES})

    configs = {"full": ALL_BRANCHES, **{f"wo_{b}": [x for x in ALL_BRANCHES if x != b] for b in ALL_BRANCHES}}
    res = {"seed": seed, "k32": {}, "asym": {}}
    for name, br in configs.items():
        fused = calibrated_mean(scores, reference, br)
        res["k32"][name] = evaluate(metrics.causal_rolling_mean(fused, eval_rows, metrics.K_SMOOTH), y, test_rows, n_val, n_test)
        res["asym"][name] = evaluate(asym_smooth(fused, eval_rows), y, test_rows, n_val, n_test)
    fused = calibrated_mean(scores, reference, ALL_BRANCHES)
    res["no_smoothing"] = evaluate(fused, y, test_rows, n_val, n_test)
    raw = np.mean(np.stack([np.asarray(scores[b], dtype=float) for b in ALL_BRANCHES]), axis=0)
    res["k32"]["no_calibration"] = evaluate(metrics.causal_rolling_mean(raw, eval_rows, metrics.K_SMOOTH), y, test_rows, n_val, n_test)
    res["asym"]["no_calibration"] = evaluate(asym_smooth(raw, eval_rows), y, test_rows, n_val, n_test)
    old_path = f"results/ablation_pooled_seed{seed}.json"
    old = json.load(open(old_path))["configs"]["full"] if os.path.exists(old_path) else None
    if old:
        res["repro_vs_paper_full"] = {"paper_macro": old["macro_auc"], "paper_worst": old["worst_auc"],
                                  "new_k32_macro": res["k32"]["full"]["macro_auc"],
                                  "new_k32_worst": res["k32"]["full"]["worst_auc"]}
    json.dump(res, open(f"{OUT}/seed{seed}.json", "w"), indent=1)
    f = lambda d: f"macro={d['macro_auc']:.4f} worst={d['worst_auc']:.4f} iitb={d['iitb_auc']:.4f}"
    print(f"[seed={seed}] K32 full {f(res['k32']['full'])} | asym full {f(res['asym']['full'])} | "
          f"paper K32 macro={old['macro_auc']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print(paths.check(), flush=True)
    main_rows = data.load_rows()
    iitb_rows = data.load_iitb_rows()
    import cnn_branch, patch_branch, tempfreq_branch
    cnn_cd_all = cnn_branch.build_all_case_maps(main_rows + iitb_rows)
    patch_cd_all = patch_branch.build_all_case_maps(main_rows + iitb_rows)
    tf_cd_all = tempfreq_branch.build_all_case_maps(main_rows + iitb_rows)
    print("maps ready", flush=True)
    for s in args.seeds:
        if not os.path.exists(f"{OUT}/seed{s}.json"):
            run_one_seed(s, main_rows, iitb_rows, cnn_cd_all, patch_cd_all, tf_cd_all)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
