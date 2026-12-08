#!/usr/bin/env python
"""LODO numbers for the proposed framework with the asymmetric causal smoother
(rise rate 1.0, decay rate 0.01) in place of the K=32 causal mean, plus paired

Writes results/lodo_asym_cells.json and prints table-ready numbers."""
import csv
import json
import sys
from collections import defaultdict

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

import paths  # noqa: F401
import data
import splits
import metrics
import run_lodo_adapt as rla
from run_ablation_lodo_adapt_6seed import ALL_BRANCHES, fusion

UP, DN = 1.0, 0.01
DOMS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
fusion.BRANCHES = ALL_BRANCHES


def asym(v):
    out = np.empty(len(v))
    s = v[0]
    for t, x in enumerate(v):
        s += (UP if x > s else DN) * (x - s)
        out[t] = s
    return out


rows = data.load_rows()
cells = {}
for dom in DOMS:
    z = np.load(f"results/da_onoff_35d/reference_{dom}.npz")
    ref = {b: z["r35_" + b] for b in ALL_BRANCHES}
    for seed in range(6):
        te = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=rla.ADAPT_FRAC, verbose=False)[dom]["test"]
        st = np.load(f"results/da_onoff_35d/{dom}_seed{seed}.npz")
        y = st["y"].astype(int)
        order = defaultdict(list)
        for i, r in enumerate(te):
            order[r["case"]].append(i)
        for mode in ("off", "on"):
            raw, _ = fusion.fuse({b: st[f"{mode}_{b}"] for b in ALL_BRANCHES}, ref, te, window=1)
            k32, _ = fusion.fuse({b: st[f"{mode}_{b}"] for b in ALL_BRANCHES}, ref, te, window=32)
            s = np.zeros(len(raw))
            for ix in order.values():
                ix = sorted(ix, key=lambda i: int(te[i]["frame"]))
                s[ix] = asym(raw[ix])
            cells[f"{mode}|{dom}|{seed}"] = {"asym": metrics.full_metrics(y, s), "k32": metrics.full_metrics(y, k32)}
        print(dom, seed, flush=True)
json.dump(cells, open("results/lodo_asym_cells.json", "w"), indent=1)


def arr(mode, sm, key="auc"):
    return np.array([[cells[f"{mode}|{d}|{s}"][sm][key] for d in DOMS] for s in range(6)])


def ms(a):
    return f"{a.mean():.4f}±{a.std(ddof=1):.4f}"


for sm in ("k32", "asym"):
    off, on = arr("off", sm), arr("on", sm)
    print(f"\n== Proposed, smoother={sm} ==")
    for j, d in enumerate(DOMS):
        dl = on[:, j] - off[:, j]
        print(f"{d:13s} off {ms(off[:, j])}  on {ms(on[:, j])}  Δ {dl.mean():+.4f} ({(dl > 0).sum()}/6)")
    for nm, f in (("macro", lambda a: a.mean(1)), ("worst", lambda a: a.min(1))):
        dl = f(on) - f(off)
        print(f"{nm:13s} off {ms(f(off))}  on {ms(f(on))}  Δ {dl.mean():+.4f} ({(dl > 0).sum()}/6)")
    print("domain-seed pairs improved:", int((on > off).sum()), "/30")
    print("recall@.1fpr macro off/on:", arr("off", sm, "recall_at_.1fpr").mean(), arr("on", sm, "recall_at_.1fpr").mean())

# External-baseline paired comparisons (MumPy / RelayFormer / ViLocal) are not
# part of this release: their per-frame outputs come from the baselines' own code.
