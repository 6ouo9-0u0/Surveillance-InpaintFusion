#!/usr/bin/env python
"""In-domain 70:15:15 control re-run (same 35-D unified pipeline and split as
run_pooled_indomain_35d.py indomain mode) that SAVES per-frame branch scores
(pretrain-only and +adapt) and the source-CDF reference, so the fused score
can be re-smoothed without retraining. Reports, per (domain, seed):
  K=32 causal mean (as in the earlier run), asymmetric EMA (rise 1.0 /
  decay 0.01, final framework) and no smoothing, for pretrain_70 and +adapt.
K=32 pretrain_70 should reproduce results/pooled_indomain_35d up to GPU
nondeterminism; +adapt is not bit-exact (fine-tuning nondeterminism).

Usage: CUDA_VISIBLE_DEVICES=<g> python3 run_indomain_asym.py --seeds 0 3
Output: results/indomain_asym/{dom}_seed{s}.json, {dom}_seed{s}_scores.npz
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)

import numpy as np

import paths
import data
import splits
import fusion
import metrics
import cnn_branch
import patch_branch
import tempfreq_branch
from run_pooled_indomain_35d import fit_sources, score, adapt, reference_35d

OUT = "results/indomain_asym"
B = list(fusion.BRANCHES)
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


def evaluate(scores, ref, rows, y):
    raw, _ = fusion.fuse(scores, ref, rows, window=1)
    k32, _ = fusion.fuse(scores, ref, rows, window=32)
    return {"k32": metrics.full_metrics(y, k32),
            "asym": metrics.full_metrics(y, asym_smooth(np.asarray(raw, float), rows)),
            "no_smoothing": metrics.full_metrics(y, raw)}


def run_cell(dom, seed, rows, cd, lookup):
    fold = splits.indomain_701020_splits(rows, seed=seed, fracs=(0.7, 0.15, 0.15), verbose=False)[dom]
    pre, ad, te = fold["pretrain"], fold["adapt"], fold["test"]
    t0 = time.time()
    ref = reference_35d(pre, cd, lookup, seed)
    m = fit_sources(pre, cd, lookup, seed)
    s, y = score(m, te, cd)
    sa, _ = score(adapt(m, ad, cd, seed), te, cd)
    np.savez_compressed(f"{OUT}/{dom}_seed{seed}_scores.npz", y=y,
                        **{"base_" + b: np.asarray(s[b]) for b in B},
                        **{"adapt_" + b: np.asarray(sa[b]) for b in B},
                        **{"ref_" + b: np.asarray(ref[b]) for b in B})
    res = {"domain": dom, "seed": seed, "n_pretrain": len(pre), "n_adapt": len(ad), "n_test": len(te),
           "pretrain_70": evaluate(s, ref, te, y), "pretrain_70_plus_adapt": evaluate(sa, ref, te, y)}
    old = f"results/pooled_indomain_35d/indomain_{dom}_seed{seed}.json"
    if os.path.exists(old):
        o = json.load(open(old))
        res["repro_vs_35d_k32"] = {"old_base": o["pretrain_70"]["auc"], "old_adapt": o["pretrain_70_plus_adapt"]["auc"]}
    json.dump(res, open(f"{OUT}/{dom}_seed{seed}.json", "w"), indent=1)
    g = lambda k, sm: res[k][sm]["auc"]
    print(f"[{dom} seed={seed}] base k32={g('pretrain_70','k32'):.4f} asym={g('pretrain_70','asym'):.4f} | "
          f"adapt k32={g('pretrain_70_plus_adapt','k32'):.4f} asym={g('pretrain_70_plus_adapt','asym'):.4f} "
          f"| old k32 base/adapt={res.get('repro_vs_35d_k32')} ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--domains", nargs="+", default=data.DOMAINS)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print(paths.check(), flush=True)
    rows = data.load_rows()
    lookup = tempfreq_branch.build_rgb_prev_lookup(rows)
    cd = (cnn_branch.build_all_case_maps(rows), patch_branch.build_all_case_maps(rows),
          tempfreq_branch.build_all_case_maps(rows))
    for s in args.seeds:
        for d in args.domains:
            if not os.path.exists(f"{OUT}/{d}_seed{s}.json"):
                run_cell(d, s, rows, cd, lookup)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
