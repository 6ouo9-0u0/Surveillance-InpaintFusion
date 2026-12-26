#!/usr/bin/env python
"""Source-CDF vs. alternative score normalisers (LODO, ZS and DA, 6 seeds).

Every normaliser is fitted on the SAME frozen source-only OOF branch scores that
define the Source-CDF reference (reference_<dom>.npz, r35_<branch>), applied to
the stored target branch scores, followed by the identical equal-weight mean and
case-wise asymmetric EMA (rise 1.0, decay 0.01). No retraining.

  raw      : no normalisation (= Table 9 "without Source-CDF")
  minmax   : (r - min_S) / (max_S - min_S)
  zscore   : (r - mean_S) / std_S
  robust_z : (r - median_S) / (1.4826 * MAD_S)
  tanh     : 0.5 * (tanh(0.01 * (r - mean_S) / std_S) + 1)   (Jain et al. 2005)
  cdf      : empirical source CDF (Proposed)

Paper (DA, with EMA): cdf 0.8269±0.0094 > minmax 0.7842 > robust_z 0.7641 >
tanh 0.7567 > zscore 0.7561 > raw 0.6736; ZS: all within 0.706-0.712.

Usage: python experiments/normalizer_comparison_lodo.py [--pred-dir DIR]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import data  # noqa: E402
import fusion  # noqa: E402
import metrics  # noqa: E402
import splits  # noqa: E402
from paper_tables_lodo import default_pred_dir  # noqa: E402

NAMES = ["raw", "minmax", "zscore", "robust_z", "tanh", "cdf"]


def normalizers(ref):
    mu, sd = ref.mean(), ref.std() + 1e-12
    lo, hi = ref.min(), ref.max()
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med)) + 1e-12
    return {"raw": lambda x: x,
            "minmax": lambda x: (x - lo) / (hi - lo + 1e-12),
            "zscore": lambda x: (x - mu) / sd,
            "robust_z": lambda x: (x - med) / mad,
            "tanh": lambda x: 0.5 * (np.tanh(0.01 * (x - mu) / sd) + 1),
            "cdf": lambda x: metrics.source_cdf_transform(ref, x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=None)
    a = ap.parse_args()
    pdir = a.pred_dir or default_pred_dir()
    rows = data.load_rows()
    auc = {(m, n, sm): np.zeros((6, len(paths.DOMAINS))) for m in ("off", "on") for n in NAMES for sm in ("ema", "noema")}
    for di, dom in enumerate(paths.DOMAINS):
        z = np.load(os.path.join(pdir, f"reference_{dom}.npz"))
        norm = {b: normalizers(z["r35_" + b]) for b in fusion.BRANCHES}
        for s in range(6):
            te = splits.lodo_adapt_splits(rows, seed=s, adapt_frac=0.2, verbose=False)[dom]["test"]
            st = np.load(os.path.join(pdir, f"{dom}_seed{s}.npz"))
            y = st["y"].astype(int)
            for mode in ("off", "on"):
                for n in NAMES:
                    u = np.mean([norm[b][n](st[f"{mode}_{b}"]) for b in fusion.BRANCHES], 0)
                    auc[(mode, n, "noema")][s, di] = metrics.full_metrics(y, u)["auc"]
                    auc[(mode, n, "ema")][s, di] = metrics.full_metrics(y, fusion.asymmetric_ema(u, te))["auc"]
        print(f"  {dom} done", flush=True)
    os.makedirs(paths.RESULTS_DIR, exist_ok=True)
    json.dump({"|".join(k): v.round(6).tolist() for k, v in auc.items()},
              open(os.path.join(paths.RESULTS_DIR, "normalizer_comparison_lodo.json"), "w"), indent=1)
    for sm in ("ema", "noema"):
        for mode in ("on", "off"):
            print(f"\n== {'DA' if mode == 'on' else 'ZS'}, {'with asymmetric EMA (final pipeline)' if sm == 'ema' else 'no smoothing'}")
            C = auc[(mode, "cdf", sm)]
            for n in NAMES:
                A = auc[(mode, n, sm)]
                m, w = A.mean(1), A.min(1)
                tail = "" if n == "cdf" else (f" | CDF - it {np.mean(C.mean(1) - m):+.4f} ({(C.mean(1) > m).sum()}/6, "
                                              f"p={stats.ttest_rel(C.mean(1), m).pvalue:.1e})")
                print(f"  {n:9s} macro {m.mean():.4f} ± {m.std(ddof=1):.4f}  worst {w.mean():.4f} ± {w.std(ddof=1):.4f}{tail}")


if __name__ == "__main__":
    main()
