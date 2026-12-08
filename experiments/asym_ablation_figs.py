#!/usr/bin/env python
"""Re-measure everything that still used the K=32 causal mean, now with the
asymmetric causal smoother (rise 1.0, decay 0.01). No retraining: uses saved
branch scores.
  (1) LODO leave-one-branch-out ablation, ZS and DA, 6 seeds x 5 domains,
      plus no-smoothing and no-calibration rows -> results/lodo_asym_ablation.json
  (2) pooled per-domain branch-removal deltas (results/pooled_asym/seed*.json)
  (3) figures/fig8_branch_heatmaps_asym.{pdf,png}: left pooled ZS 6-seed mean,
      right LODO DA-gain contribution 6-seed mean
  (4) figures/fig7_case_timeline_asym.{pdf,png}: ShanghaiTech scene01_propainter
      seed 0, ZS vs DA, asym-smoothed
Original figures are not overwritten."""
import json
import sys
from collections import defaultdict

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)
import numpy as np
from scipy import stats

import paths  # noqa: F401
import data
import splits
import metrics
import run_lodo_adapt as rla
from run_ablation_lodo_adapt_6seed import ALL_BRANCHES, fusion

UP, DN = 1.0, 0.01
DOMS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
FIG = "results/figures"
_os.makedirs(FIG, exist_ok=True)
fusion.BRANCHES = ALL_BRANCHES


def asym(v):
    out = np.empty(len(v))
    s = v[0]
    for t, x in enumerate(v):
        s += (UP if x > s else DN) * (x - s)
        out[t] = s
    return out


def smooth_cases(f, te, order):
    s = np.zeros(len(f))
    for ix in order:
        s[ix] = asym(f[ix])
    return s


rows = data.load_rows()
CONFIGS = ["full"] + [f"wo_{b}" for b in ALL_BRANCHES] + ["no_smoothing", "no_calibration"]
cells = {}
timeline = None
for dom in DOMS:
    z = np.load(f"results/da_onoff_35d/reference_{dom}.npz")
    ref = {b: z["r35_" + b] for b in ALL_BRANCHES}
    for seed in range(6):
        te = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=rla.ADAPT_FRAC, verbose=False)[dom]["test"]
        st = np.load(f"results/da_onoff_35d/{dom}_seed{seed}.npz")
        y = st["y"].astype(int)
        g = defaultdict(list)
        for i, r in enumerate(te):
            g[r["case"]].append(i)
        order = [sorted(ix, key=lambda i: int(te[i]["frame"])) for ix in g.values()]
        for mode in ("off", "on"):
            sc = {b: st[f"{mode}_{b}"] for b in ALL_BRANCHES}
            cal = {b: metrics.source_cdf_transform(ref[b], sc[b]) for b in ALL_BRANCHES}
            for c in CONFIGS:
                if c == "no_calibration":
                    s = smooth_cases(np.mean([np.asarray(sc[b], float) for b in ALL_BRANCHES], 0), te, order)
                else:
                    br = [b for b in ALL_BRANCHES if c != f"wo_{b}"]
                    f = np.mean([cal[b] for b in br], 0)
                    s = f if c == "no_smoothing" else smooth_cases(f, te, order)
                m = metrics.full_metrics(y, s)
                cells[f"{mode}|{c}|{dom}|{seed}"] = {"auc": m["auc"], "recall_at_.1fpr": m["recall_at_.1fpr"]}
                if c == "full" and dom == "shanghaitech" and seed == 0:
                    ix = [o for o in order if te[o[0]]["case"] == "scene01_propainter"]
                    if ix:
                        timeline = timeline or {}
                        timeline[mode] = (np.array([int(te[i]["frame"]) for i in ix[0]]), s[ix[0]], y[ix[0]])
        print(dom, seed, flush=True)
json.dump(cells, open("results/lodo_asym_ablation.json", "w"), indent=1)


def arr(mode, c):
    return np.array([[cells[f"{mode}|{c}|{d}|{s}"]["auc"] for d in DOMS] for s in range(6)])


print("\n== LODO ablation (asym), mean±sd over 6 seeds ==")
for mode, nm in (("off", "ZS"), ("on", "DA")):
    F = arr(mode, "full")
    for c in CONFIGS:
        A = arr(mode, c)
        dm, dw = A.mean(1) - F.mean(1), A.min(1) - F.min(1)
        p = stats.ttest_rel(A.mean(1), F.mean(1)).pvalue if c != "full" else float("nan")
        print(f"{nm} {c:15s} macro {A.mean(1).mean():.4f}±{A.mean(1).std(ddof=1):.4f} worst {A.min(1).mean():.4f}±{A.min(1).std(ddof=1):.4f}"
              f"  Δmacro {dm.mean():+.4f} ({(dm < 0).sum()}/6 lower, p={p:.3f}) Δworst {dw.mean():+.4f}")

# pooled
P = [json.load(open(f"results/pooled_asym/seed{s}.json")) for s in range(6)]
pool_delta = np.zeros((5, 5))
for j, b in enumerate(ALL_BRANCHES):
    for i, d in enumerate(DOMS):
        pool_delta[i, j] = np.mean([p["asym"]["full"]["per_domain_auc"][d] - p["asym"][f"wo_{b}"]["per_domain_auc"][d] for p in P])
print("\n== pooled ablation (asym) ==")
for c in ["full"] + [f"wo_{b}" for b in ALL_BRANCHES] + ["no_calibration"]:
    m = np.array([p["asym"][c]["macro_auc"] for p in P]); w = np.array([p["asym"][c]["worst_auc"] for p in P])
    m0 = np.array([p["asym"]["full"]["macro_auc"] for p in P]); w0 = np.array([p["asym"]["full"]["worst_auc"] for p in P])
    print(f"{c:15s} macro {m.mean():.4f}±{m.std(ddof=1):.4f} worst {w.mean():.4f}±{w.std(ddof=1):.4f} Δmacro {(m - m0).mean():+.4f} ({((m - m0) < 0).sum()}/6 lower) Δworst {(w - w0).mean():+.4f}")
m = np.array([p["no_smoothing"]["macro_auc"] for p in P]); w = np.array([p["no_smoothing"]["worst_auc"] for p in P])
m0 = np.array([p["asym"]["full"]["macro_auc"] for p in P]); w0 = np.array([p["asym"]["full"]["worst_auc"] for p in P])
print(f"{'no_smoothing':15s} macro {m.mean():.4f}±{m.std(ddof=1):.4f} worst {w.mean():.4f}±{w.std(ddof=1):.4f} Δmacro {(m - m0).mean():+.4f} ({((m - m0) < 0).sum()}/6 lower) Δworst {(w - w0).mean():+.4f}")
print("pooled per-domain contribution (full - wo):\n", np.round(pool_delta, 3))

# DA-gain contribution: (gain full) - (gain without branch), 6-seed mean
da_delta = np.zeros((5, 5))
for j, b in enumerate(ALL_BRANCHES):
    gf = arr("on", "full") - arr("off", "full")
    gw = arr("on", f"wo_{b}") - arr("off", f"wo_{b}")
    da_delta[:, j] = (gf - gw).mean(0)
print("LODO DA-gain contribution:\n", np.round(da_delta, 3))
json.dump({"pooled_zs_contribution": pool_delta.tolist(), "lodo_da_gain_contribution": da_delta.tolist(),
           "domains": DOMS, "branches": ALL_BRANCHES}, open("results/branch_heatmap_asym.json", "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

cmap = LinearSegmentedColormap.from_list("bwr_soft", ["#7aa6e0", "#ececec", "#e88a8a"])
vmax = max(np.abs(pool_delta).max(), np.abs(da_delta).max())
fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
for ax, M, t in ((axes[0], pool_delta, "Branch contribution to\nzero-shot AUC (pooled, 6-seed mean)"),
                 (axes[1], da_delta, "Branch contribution to\nDA gain (LODO, 6-seed mean)")):
    im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(ALL_BRANCHES, rotation=35, ha="right")
    ax.set_yticks(range(5)); ax.set_yticklabels(DOMS)
    ax.set_title(t)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=9, color="#222")
fig.colorbar(im, ax=axes, label="Δ AUC when branch is kept (full − w/o branch)", shrink=0.9)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG}/fig8_branch_heatmaps_asym.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

if timeline:
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    fr, _, yy = timeline["off"]
    on = fr[yy == 1]
    if len(on):
        ax.axvspan(on.min(), on.max(), color="#f3d6d6", alpha=0.55, lw=0, label="GT manipulated")
    ax.plot(*timeline["off"][:2], "--", color="#666", lw=1.6, label="zero-shot")
    ax.plot(*timeline["on"][:2], color="#7aa6e0", lw=1.8, label="adapted (DA)")
    ax.axhline(0.5, color="#bbb", ls=":", lw=1)
    ax.set_xlabel("Frame index"); ax.set_ylabel("Detection score")
    ax.set_title("ShanghaiTech scene01_propainter (seed 0): zero-shot vs. adapted")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/fig7_case_timeline_asym.{ext}", dpi=200, bbox_inches="tight")
    print("fig7 onset frame", on.min() if len(on) else None)
else:
    print("fig7: case not found in seed-0 test split")
