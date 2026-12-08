#!/usr/bin/env python
"""Fig. 9: Pearson correlation between domain-mean, z-scored 23-feature profiles
(17 statistical + 6 compression descriptors). Describes the feature profiles,
not transfer AUC. Writes results/domain_correlation.json (+ .png if matplotlib)."""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402

import numpy as np  # noqa: E402

import data  # noqa: E402


def main():
    rows = data.load_rows()
    feats = data.BASE_FEATS + data.COMP_FEATS
    doms = data.DOMAINS
    acc = {d: collections.defaultdict(list) for d in doms}
    for r in rows:
        if r["dataset"] in acc:
            for f in feats:
                if r.get(f) is not None:
                    acc[r["dataset"]][f].append(float(r[f]))
    prof = np.array([[np.mean(acc[d][f]) if acc[d][f] else np.nan for f in feats] for d in doms])
    sd = np.nanstd(prof, 0, ddof=1)
    sd[sd == 0] = 1.0
    z = np.nan_to_num((prof - np.nanmean(prof, 0)) / sd)
    corr = np.corrcoef(z)
    print(f"{len(feats)} features")
    print("            " + " ".join(f"{d[:10]:>11s}" for d in doms))
    for d, row in zip(doms, corr):
        print(f"{d[:11]:11s} " + " ".join(f"{v:+11.2f}" for v in row))
    os.makedirs(paths.RESULTS_DIR, exist_ok=True)
    json.dump({"domains": doms, "features": feats, "pearson": corr.round(4).tolist()},
              open(os.path.join(paths.RESULTS_DIR, "domain_correlation.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4.3))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(doms)), doms, rotation=30)
        ax.set_yticks(range(len(doms)), doms)
        for i in range(len(doms)):
            for j in range(len(doms)):
                ax.text(j, i, f"{corr[i, j]:+.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label="Pearson r")
        fig.tight_layout()
        fig.savefig(os.path.join(paths.RESULTS_DIR, "domain_correlation.png"), dpi=200)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
