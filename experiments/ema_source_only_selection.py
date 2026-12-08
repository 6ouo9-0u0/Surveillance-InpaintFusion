"""Source-only selection of the asymmetric-EMA rates (no target data of any kind).
For each held-out domain: rebuild the source-only OOF rows (same inner 3-fold,
seed 0, used for the frozen Source-CDF reference), fuse the stored OOF branch
scores exactly like the deployed pipeline, and pick (up, dn) maximising the
macro AUC over the 4 SOURCE domains. Then apply the chosen pair to the held-out
domain test scores (ZS and DA, 6 seeds).

Usage: python experiments/ema_source_only_selection.py [pred_dir]   (~10 min, CPU)"""
import json, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths, data, splits, metrics, fusion  # noqa
import train_eval_bisfd_pooled_split as bisfd
from paper_tables_lodo import default_pred_dir
ALL_BRANCHES = fusion.BRANCHES
N_INNER_FOLDS, ADAPT_FRAC = 3, 0.2
PRED = sys.argv[1] if len(sys.argv) > 1 else default_pred_dir()
DOMS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
UPS = [0.3, 0.5, 0.7, 1.0]
DNS = [0.002, 0.005, 0.01, 0.02, 0.03]
GRID = [(u, d) for u in UPS for d in DNS]


def asym(raw, rows, up, dn):
    order = defaultdict(list)
    for i, r in enumerate(rows):
        order[(r["dataset"], r["case"])].append(i)
    out = np.zeros(len(raw))
    for ix in order.values():
        ix = sorted(ix, key=lambda i: int(rows[i]["frame"]))
        s = raw[ix[0]]
        for i in ix:
            s += (up if raw[i] > s else dn) * (raw[i] - s)
            out[i] = s
    return out


def macro_auc(y, s, rows, doms):
    ds = np.array([r["dataset"] for r in rows])
    return np.mean([roc_auc_score(y[ds == d], s[ds == d]) for d in doms])


rows = data.load_rows()
res = {"choice": {}, "cells": {}}
for dom in DOMS:
    z = np.load(os.path.join(PRED, f"reference_{dom}.npz"))
    ref = {b: z["r35_" + b] for b in ALL_BRANCHES}
    src = [r for r in rows if r["dataset"] != dom]
    oof_rows = []
    for tr, va in bisfd.group_kfold_splits(src, k=N_INNER_FOLDS, seed=0):
        if tr and va:
            oof_rows += va
    assert len(oof_rows) == len(ref["lgbm"]), (dom, len(oof_rows), len(ref["lgbm"]))
    y = np.array([int(float(r["gt_label"])) for r in oof_rows])
    raw, _ = fusion.fuse({b: ref[b] for b in ALL_BRANCHES}, ref, oof_rows, window=1)
    srcd = [d for d in DOMS if d != dom]
    print(dom, "source OOF raw-fused macro AUC", round(macro_auc(y, raw, oof_rows, srcd), 4), flush=True)
    sc = {f"{u}|{d}": macro_auc(y, asym(raw, oof_rows, u, d), oof_rows, srcd) for u, d in GRID}
    best = max(sc, key=sc.get)
    res["choice"][dom] = {"best": best, "source_auc": sc}
    print("  picked", best, round(sc[best], 4), "| (1.0,0.01):", round(sc["1.0|0.01"], 4), flush=True)
    u, d = map(float, best.split("|"))
    for seed in range(6):
        te = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=ADAPT_FRAC, verbose=False)[dom]["test"]
        st = np.load(os.path.join(PRED, f"{dom}_seed{seed}.npz"))
        yt = st["y"].astype(int)
        for mode in ("off", "on"):
            r1, _ = fusion.fuse({b: st[f"{mode}_{b}"] for b in ALL_BRANCHES}, ref, te, window=1)
            res["cells"][f"{mode}|{dom}|{seed}"] = {
                "selected": roc_auc_score(yt, asym(r1, te, u, d)),
                "fixed": roc_auc_score(yt, asym(r1, te, 1.0, 0.01))}
os.makedirs(paths.RESULTS_DIR, exist_ok=True)
json.dump(res, open(os.path.join(paths.RESULTS_DIR, "ema_source_only_selection.json"), "w"), indent=1)
for mode in ("off", "on"):
    S = np.array([[res["cells"][f"{mode}|{d}|{s}"]["selected"] for d in DOMS] for s in range(6)])
    F = np.array([[res["cells"][f"{mode}|{d}|{s}"]["fixed"] for d in DOMS] for s in range(6)])
    print(f"== {mode}: source-selected macro {S.mean(1).mean():.4f}±{S.mean(1).std(ddof=1):.4f} worst {S.min(1).mean():.4f}±{S.min(1).std(ddof=1):.4f}"
          f" | fixed macro {F.mean(1).mean():.4f} worst {F.min(1).mean():.4f} | per-dom sel {np.round(S.mean(0),4)}")
