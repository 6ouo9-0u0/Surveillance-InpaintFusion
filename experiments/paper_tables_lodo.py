#!/usr/bin/env python
"""Re-computes every LODO number of the paper from stored per-branch scores.

Input : <pred_dir>/<domain>_seed<s>.npz and reference_<domain>.npz, written by
        run_da_onoff_35d.py (or the precomputed copies shipped in the data
        archive under data/predictions/da_onoff_35d/).
Output: results/paper_tables_lodo.json and Markdown tables on stdout for
          Table 4/7 (Proposed, Without DA; per-domain mean +- SD)
          Table 5   (Proposed per-seed macro AUC)
          Table 9   (without temporal smoothing / without Source-CDF)
          Fig. 11   (single branch vs. five-branch fusion)
          Table S1  (domain x seed AUC arrays)

No training is performed; runs in about a minute on CPU.

Usage: python experiments/paper_tables_lodo.py [--pred-dir DIR]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402  (puts src/core and src/branches on sys.path)

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import data  # noqa: E402
import fusion  # noqa: E402
import metrics  # noqa: E402
import splits  # noqa: E402

DOMS = paths.DOMAINS
NAMES = {"lasiesta": "LASIESTA", "shanghaitech": "ShanghaiTech", "cdnet": "CDnet2014",
         "streetscene": "StreetScene", "sbi": "SBI"}
BR = fusion.BRANCHES
BR_NAMES = {"lgbm": "Statistical (LightGBM, 47-D)", "compression": "Compression (LightGBM, 36-D)",
            "cnn": "Residual (CNN-TCN)", "patch": "Local patch (MIL)", "tempfreq": "Temporal-frequency (35-D)"}
SEEDS = range(6)
ADAPT_FRAC = 0.2


def default_pred_dir():
    for d in (os.path.join(paths.RESULTS_DIR, "da_onoff_35d"),
              os.path.join(paths.DATA_ROOT, "predictions", "da_onoff_35d")):
        if os.path.exists(os.path.join(d, "sbi_seed0.npz")):
            return d
    sys.exit("No stored predictions found. Run experiments/run_da_onoff_35d.py or "
             "unpack the derived-data archive (data/predictions/da_onoff_35d; available on request, see README).")


def configs(st, mode, ref, te):
    """All score configurations evaluated in the paper for one (domain, seed, mode)."""
    sc = {b: st[f"{mode}_{b}"] for b in BR}
    out = {"full": fusion.fuse(sc, ref, te)[0],                       # Proposed
           "no_smoothing": fusion.fuse(sc, ref, te, window=1)[0],     # Table 9, row 2
           "no_cdf": fusion.asymmetric_ema(np.mean([sc[b] for b in BR], 0), te)}  # Table 9, row 3
    for b in BR:                                                      # Fig. 11
        q = metrics.source_cdf_transform(ref[b], sc[b])
        out["single_" + b] = fusion.asymmetric_ema(q, te)
    return out


def ms(a):
    return f"{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=None)
    a = ap.parse_args()
    pdir = a.pred_dir or default_pred_dir()
    print(f"predictions: {pdir}")

    rows = data.load_rows()
    auc = {}  # (mode, config) -> array [seed, domain]
    for di, dom in enumerate(DOMS):
        z = np.load(os.path.join(pdir, f"reference_{dom}.npz"))
        ref = {b: z["r35_" + b] for b in BR}
        for s in SEEDS:
            te = splits.lodo_adapt_splits(rows, seed=s, adapt_frac=ADAPT_FRAC, verbose=False)[dom]["test"]
            st = np.load(os.path.join(pdir, f"{dom}_seed{s}.npz"))
            y = st["y"].astype(int)
            assert len(y) == len(te), f"{dom} seed{s}: prediction/split length mismatch"
            for mode in ("off", "on"):
                for name, score in configs(st, mode, ref, te).items():
                    auc.setdefault((mode, name), np.zeros((6, len(DOMS))))[s, di] = metrics.full_metrics(y, score)["auc"]
        print(f"  {dom} done", flush=True)

    def macro(mode, name):
        return auc[(mode, name)].mean(1)

    def worst(mode, name):
        return auc[(mode, name)].min(1)

    res = {}
    # Table 4 / 7
    print("\n### Table 7 - LODO with and without branch-specific target adaptation\n")
    print("| Held-out domain | Without DA | Proposed (EMA + DA) | Δ AUC (improved seeds) |\n|---|---|---|---|")
    for di, d in enumerate(DOMS):
        off, on = auc[("off", "full")][:, di], auc[("on", "full")][:, di]
        print(f"| {NAMES[d]} | {ms(off)} | {ms(on)} | {np.mean(on - off):+.4f} ({int((on > off).sum())}/6) |")
    mo, mn = macro("off", "full"), macro("on", "full")
    print(f"| Macro AUC | {ms(mo)} | {ms(mn)} | {np.mean(mn - mo):+.4f} ({int((mn > mo).sum())}/6) |")
    wo, wn = worst("off", "full"), worst("on", "full")
    print(f"| Seed-wise minimum | {ms(wo)} | {ms(wn)} | {np.mean(wn - wo):+.4f} |")

    # Table 5
    print("\n### Table 5 - Proposed (EMA + DA) macro AUC per seed\n")
    print("| " + " | ".join(f"Seed {s}" for s in SEEDS) + " |\n|" + "---|" * 6)
    print("| " + " | ".join(f"{v:.4f}" for v in mn) + " |")

    # Table 9
    print("\n### Table 9 - Score-processing ablations (macro AUC)\n")
    print("| Configuration | Without DA | Δ | With DA | Δ |\n|---|---|---|---|---|")
    for name, label in (("full", "Proposed"), ("no_smoothing", "Without temporal smoothing"),
                        ("no_cdf", "Without Source-CDF calibration")):
        cells = []
        for mode in ("off", "on"):
            m, f = macro(mode, name), macro(mode, "full")
            d = "–" if name == "full" else f"{np.mean(m - f):+.4f} ({int((m < f).sum())}/6)"
            cells += [ms(m), d]
        print(f"| {label} | " + " | ".join(cells) + " |")

    # Fig. 11
    print("\n### Fig. 11 - Single branch vs. five-branch fusion (macro / seed-wise worst AUC)\n")
    print("| Branch | ZS macro | ZS worst | DA macro | DA worst | fusion better (DA seeds, paired p) |\n|---|---|---|---|---|---|")
    for b in BR + ["full"]:
        name = "full" if b == "full" else "single_" + b
        label = "**Five-branch fusion**" if b == "full" else BR_NAMES[b]
        tail = "–"
        if b != "full":
            dm = macro("on", "full") - macro("on", name)
            tail = f"{int((dm > 0).sum())}/6, p={stats.ttest_rel(macro('on', 'full'), macro('on', name)).pvalue:.1e}"
        print(f"| {label} | {ms(macro('off', name))} | {ms(worst('off', name))} | "
              f"{ms(macro('on', name))} | {ms(worst('on', name))} | {tail} |")

    # Table S1 + JSON
    for (mode, name), arr in auc.items():
        res[f"{mode}|{name}"] = {"auc_seed_by_domain": arr.round(6).tolist(), "domains": DOMS,
                                 "macro_per_seed": arr.mean(1).round(6).tolist()}
    p = stats.ttest_rel(mn, mo).pvalue
    print(f"\nDA On vs Off paired t-test over seeds: p = {p:.2e}")
    os.makedirs(paths.RESULTS_DIR, exist_ok=True)
    out = os.path.join(paths.RESULTS_DIR, "paper_tables_lodo.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"wrote {out} (Table S1 arrays: key 'on|full' / 'off|full')")


if __name__ == "__main__":
    main()
