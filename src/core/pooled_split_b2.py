"""Scene-group split utilities for the pooled 70:15:15 protocol
(group_stratified_split, apply_split, assert_no_leakage), plus helper code
from an auxiliary residual-fusion experiment that is not part of the final
framework. Only the split utilities are used by the released pipeline.
"""
import os
import csv
import json
import random
import sys


import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, recall_score

import lodo_fusion as lf
import train_eval_bisfd_pooled_split as bisfd
from b2_full_oof_lodo import (
    FEATS_A3, EVIDENCE_COLS, K, N_INNER_FOLDS, ALPHAS, TARGET_FPR,
    causal_rolling_mean, recall_at_fpr, partial_auc, build_evidence_matrix,
    MatchedMLPResidual, fit_calibration, train_residual, predict_residual,
    cross_fit_a3_anchor,
)

CSV_PATH = "<not-included-in-release>"
IITB_CSV = "<not-included-in-release>"
DOMAINS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
# CORRECTED 2026-08-22: sbi was previously excluded from the primary macro as
# "reference only" due to a documented resolution/fps data bug (see
# project_data_quality_fixes_2026_08_09.md) -- direct re-verification this
# session (ffprobe-equivalent cv2 check on both newladata/SBI/ raw source and
# codec_controlled_datasets/sbi/, all 42 cases) found ZERO resolution
# mismatches and ZERO fps/frame-count mismatches. The documented bug is not
# present in the current data (likely fixed via a later clean redelivery that
# earlier notes did not reflect). Per the evaluation protocol
# instruction, sbi is now a full domain in the primary macro, not reference-only.
FAIR_DOMAINS = DOMAINS
SEEDS = [0, 1, 2]
FRAC_TRAIN = 0.70
FRAC_VAL = 0.15


def load_pool(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["frame"] = int(float(r["frame"]))
    return rows


def group_stratified_split(rows, seed, domains=DOMAINS, frac_train=FRAC_TRAIN, frac_val=FRAC_VAL):
    """Per-domain group split (70/15/15 by GROUP count, not row count).
    Every group (scene) -- which always bundles pristine+propainter+minimax
    together -- goes entirely to one split. Returns {(dataset,group): split}
    plus a summary dict for reporting."""
    rng = random.Random(seed)
    assign = {}
    summary = {}
    for d in domains:
        groups = sorted(set(bisfd.group_key(r["case"]) for r in rows if r["dataset"] == d))
        rng.shuffle(groups)
        n = len(groups)
        n_val = max(1, round(n * frac_val)) if n >= 3 else max(0, n - 2)
        n_test = max(1, round(n * (1 - frac_train - frac_val))) if n >= 3 else max(0, n - n_val - 1)
        n_train = n - n_val - n_test
        train_g, val_g, test_g = groups[:n_train], groups[n_train:n_train + n_val], groups[n_train + n_val:]
        for g in train_g:
            assign[(d, g)] = "train"
        for g in val_g:
            assign[(d, g)] = "val"
        for g in test_g:
            assign[(d, g)] = "test"
        summary[d] = {"n_groups": n, "train_groups": len(train_g), "val_groups": len(val_g), "test_groups": len(test_g)}
    return assign, summary


def apply_split(rows, assign):
    split_of_row = [assign[(r["dataset"], bisfd.group_key(r["case"]))] for r in rows]
    train_rows = [r for r, s in zip(rows, split_of_row) if s == "train"]
    val_rows = [r for r, s in zip(rows, split_of_row) if s == "val"]
    test_rows = [r for r, s in zip(rows, split_of_row) if s == "test"]
    return train_rows, val_rows, test_rows


def assert_no_leakage(train_rows, val_rows, test_rows):
    def groupset(rs):
        return set((r["dataset"], bisfd.group_key(r["case"])) for r in rs)
    g_tr, g_va, g_te = groupset(train_rows), groupset(val_rows), groupset(test_rows)
    assert not (g_tr & g_va), f"train/val group overlap: {g_tr & g_va}"
    assert not (g_tr & g_te), f"train/test group overlap: {g_tr & g_te}"
    assert not (g_va & g_te), f"val/test group overlap: {g_va & g_te}"
    print("LEAKAGE_ASSERT_PASSED: no group appears in more than one of train/val/test", flush=True)


def domain_report_rows(rows, domains=DOMAINS):
    from collections import Counter
    cnt = Counter(r["dataset"] for r in rows)
    return {d: cnt.get(d, 0) for d in domains}


def macro_auc(y, s, rows, domains=FAIR_DOMAINS):
    out = {}
    for d in domains:
        mask = np.array([r["dataset"] == d for r in rows])
        if mask.sum() == 0 or len(set(y[mask].tolist())) < 2:
            continue
        out[d] = roc_auc_score(y[mask], s[mask])
    return out


def run_seed(rows, iitb_rows, seed):
    # loads the persisted canonical manifest (split_manifest.py) if present,
    # so any FUTURE rerun of B2 shares exactly the same held-out groups per
    # seed as pooled_split_5way.py and any other model trained against it
    # (fixed manifest for fair comparison). Falls back to a
    # fresh computation (byte-identical given the same seed/case universe,
    # verified 2026-08-22) if the manifest file doesn't exist yet.
    try:
        import split_manifest
        assign, split_summary = split_manifest.assign_for_seed(seed)
    except FileNotFoundError:
        assign, split_summary = group_stratified_split(rows, seed)
    train_rows, val_rows, test_rows = apply_split(rows, assign)
    assert_no_leakage(train_rows, val_rows, test_rows)

    y_train = bisfd.cw.labels(train_rows).astype(int)
    y_val = bisfd.cw.labels(val_rows).astype(int)
    y_test = bisfd.cw.labels(test_rows).astype(int)
    y_iitb = bisfd.cw.labels(iitb_rows).astype(int)

    print(f"[seed={seed}] split groups: {split_summary}", flush=True)
    print(f"[seed={seed}] split rows: train={len(train_rows)} val={len(val_rows)} "
          f"test={len(test_rows)} iitb={len(iitb_rows)}", flush=True)
    print(f"[seed={seed}] per-domain rows: train={domain_report_rows(train_rows)} "
          f"val={domain_report_rows(val_rows)} test={domain_report_rows(test_rows)}", flush=True)

    # full-train-fit anchor, scored on val/test/iitb (deploy-style, never OOF)
    print(f"[seed={seed}] fitting A3 anchor on full train + scoring val/test/iitb...", flush=True)
    a3_val = lf.lgbm_train_predict(train_rows, val_rows, FEATS_A3, seed=seed)
    a3_test = lf.lgbm_train_predict(train_rows, test_rows, FEATS_A3, seed=seed)
    a3_iitb = lf.lgbm_train_predict(train_rows, iitb_rows, FEATS_A3, seed=seed)
    smooth_val_anchor = causal_rolling_mean(a3_val, val_rows, K)
    smooth_test_anchor = causal_rolling_mean(a3_test, test_rows, K)
    smooth_iitb_anchor = causal_rolling_mean(a3_iitb, iitb_rows, K)

    # OOF anchor on train only (for training the residual without leakage)
    print(f"[seed={seed}] cross-fitting A3 anchor on train (OOF, {N_INNER_FOLDS}-fold)...", flush=True)
    smooth_train_anchor_oof = cross_fit_a3_anchor(train_rows, seed)

    cal_a, cal_b = fit_calibration(smooth_train_anchor_oof, y_train)
    l_anchor_train = (cal_a * smooth_train_anchor_oof + cal_b).astype(np.float32)
    l_anchor_val = (cal_a * smooth_val_anchor + cal_b).astype(np.float32)
    l_anchor_test = (cal_a * smooth_test_anchor + cal_b).astype(np.float32)
    l_anchor_iitb = (cal_a * smooth_iitb_anchor + cal_b).astype(np.float32)

    z_train, lo, hi = build_evidence_matrix(train_rows)
    z_val, _, _ = build_evidence_matrix(val_rows, lo, hi)
    z_test, _, _ = build_evidence_matrix(test_rows, lo, hi)
    z_iitb, _, _ = build_evidence_matrix(iitb_rows, lo, hi)

    # Exact reference for the alpha=0 identity check: sigmoid of the SAME
    # calibrated float32 logit that predict_residual() will use at alpha=0
    # (NOT the raw float64 smooth_val_anchor -- comparing against that instead
    # gives spurious ~1e-3 "mismatches" on domains with tightly-clustered,
    # heavily-autocorrelated causal-smoothed scores, e.g. cdnet, purely from
    # float32 rounding of near-duplicate values, not a real logic bug).
    exact_alpha0_prob = 1 / (1 + np.exp(-l_anchor_val))
    anchor_val_per_domain = macro_auc(y_val, exact_alpha0_prob, val_rows)
    # secondary, looser reference against the RAW anchor score (sign-adjusted
    # for cal_a<0) -- should be close but may drift up to ~1e-3 from float32
    # quantization on tightly-clustered scores; only a genuine red flag if the
    # gap is much larger (that magnitude is what the original LGBMRanker
    # calibration bug produced, ~0.1).
    anchor_val_per_domain_raw = macro_auc(y_val, smooth_val_anchor, val_rows)
    if cal_a < 0:
        anchor_val_per_domain_raw = {d: 1.0 - v for d, v in anchor_val_per_domain_raw.items()}

    best_alpha, best_macro = 0.0, -1
    alpha_val_results = {}
    for alpha in ALPHAS:
        model, scale = train_residual(z_train, l_anchor_train, y_train, alpha, seed)
        pred_val = predict_residual(model, scale, z_val, l_anchor_val, alpha)
        per_domain = macro_auc(y_val, pred_val, val_rows)
        if not per_domain:
            continue
        macro = float(np.mean(list(per_domain.values())))
        alpha_val_results[alpha] = {"macro": macro, "per_domain": per_domain}
        print(f"[seed={seed}] alpha={alpha}: val macro AUC={macro:.4f} per-domain={per_domain}", flush=True)
        if alpha == 0.0:
            # sanity check: at alpha=0 the fused logit is an EXACT monotonic
            # transform of the calibrated anchor alone, so per-domain AUC
            # must bitwise-match sigmoid(l_anchor_val)'s own AUC -- this is
            # the same identity-check pattern that caught the LGBMRanker
            # calibration bug in b2_full_oof_lodo.py, verified here too.
            max_diff = max(abs(per_domain[d] - anchor_val_per_domain[d]) for d in per_domain)
            max_diff_raw = max(abs(per_domain[d] - anchor_val_per_domain_raw[d]) for d in per_domain)
            status = "OK" if max_diff < 1e-6 else "MISMATCH"
            raw_status = "ok(float32 precision noise)" if max_diff_raw < 0.005 else "SUSPICIOUSLY LARGE"
            print(f"[seed={seed}] ALPHA0_IDENTITY_CHECK max_diff={max_diff:.2e} status={status} | "
                  f"vs_raw_anchor max_diff={max_diff_raw:.2e} ({raw_status}) (cal_a={cal_a:.4f})", flush=True)
        if macro > best_macro:
            best_macro, best_alpha = macro, alpha
    print(f"[seed={seed}] selected alpha={best_alpha} (val macro AUC={best_macro:.4f})", flush=True)

    # final model: trained on train ONLY (val's role is selection only, per spec)
    final_model, final_scale = train_residual(z_train, l_anchor_train, y_train, best_alpha, seed)
    pred_test = predict_residual(final_model, final_scale, z_test, l_anchor_test, best_alpha)
    pred_iitb = predict_residual(final_model, final_scale, z_iitb, l_anchor_iitb, best_alpha)

    def full_metrics(y, s):
        # F1/recall on a CLASS-BALANCED subset (all positives + an equal
        # count of randomly-undersampled negatives, fixed seed=42) -- AUC
        # stays on the full set (rank-based, unaffected by imbalance); see
        # joint_hybrid_phase0.py's identical convention, 2026-08-25.
        rng_bal = np.random.RandomState(42)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            n_take = min(len(pos_idx), len(neg_idx))
            pos_sel = rng_bal.choice(pos_idx, n_take, replace=False) if len(pos_idx) > n_take else pos_idx
            neg_sel = rng_bal.choice(neg_idx, n_take, replace=False) if len(neg_idx) > n_take else neg_idx
            bal_idx = np.concatenate([pos_sel, neg_sel])
            pred_bal = (s[bal_idx] >= 0.5).astype(int)
            f1_pct = float(f1_score(y[bal_idx], pred_bal, zero_division=0)) * 100
            recall_pct = float(recall_score(y[bal_idx], pred_bal, zero_division=0)) * 100
        else:
            f1_pct = float("nan")
            recall_pct = float("nan")
        return {
            "auc": float(roc_auc_score(y, s)),
            "recall_at_.1fpr": recall_at_fpr(y, s),
            "pauc_.1": partial_auc(y, s, 0.1),
            "f1_pct": f1_pct,
            "recall_pct": recall_pct,
        }

    per_domain_test = {}
    for d in FAIR_DOMAINS:
        mask = np.array([r["dataset"] == d for r in test_rows])
        if mask.sum() == 0:
            continue
        yd = y_test[mask]
        if len(set(yd.tolist())) < 2:
            continue
        per_domain_test[d] = {
            "anchor": full_metrics(yd, smooth_test_anchor[mask]),
            "b2": full_metrics(yd, pred_test[mask]),
        }

    pooled_anchor = full_metrics(y_test, smooth_test_anchor)
    pooled_b2 = full_metrics(y_test, pred_test)
    iitb_anchor = full_metrics(y_iitb, smooth_iitb_anchor)
    iitb_b2 = full_metrics(y_iitb, pred_iitb)

    # raw per-row scores for test+IITB (both anchor and b2), for a future
    # group-level bootstrap CI without re-running -- same rationale as
    # pooled_split_5way.py's raw_test/raw_iitb (2026-08-22)
    raw_test = [{"case": r["case"], "frame": int(r["frame"]), "dataset": r["dataset"],
                 "label": int(y_test[i]), "anchor_score": float(smooth_test_anchor[i]),
                 "b2_score": float(pred_test[i])}
                for i, r in enumerate(test_rows)]
    raw_iitb = [{"case": r["case"], "frame": int(r["frame"]), "dataset": r["dataset"],
                 "label": int(y_iitb[i]), "anchor_score": float(smooth_iitb_anchor[i]),
                 "b2_score": float(pred_iitb[i])}
                for i, r in enumerate(iitb_rows)]

    return {
        "split_summary": split_summary,
        "best_alpha": best_alpha,
        "per_domain_test": per_domain_test,
        "pooled_test": {"anchor": pooled_anchor, "b2": pooled_b2},
        "iitb": {"anchor": iitb_anchor, "b2": iitb_b2},
        "raw_test": raw_test,
        "raw_iitb": raw_iitb,
    }


def summarize(per_seed, seeds_used):
    print("\n" + "=" * 90)
    print(f"=== {len(per_seed)}-seed summary (seeds={seeds_used}) ===", flush=True)

    alphas_chosen = [res["best_alpha"] for res in per_seed]
    fallback_rate = sum(1 for a in alphas_chosen if a == 0.0) / len(alphas_chosen)
    print(f"alpha chosen per seed: {alphas_chosen}  anchor-fallback rate (alpha=0): {fallback_rate:.2f}")

    for d in FAIR_DOMAINS:
        aucs_anchor = [res["per_domain_test"][d]["anchor"]["auc"] for res in per_seed if d in res["per_domain_test"]]
        aucs_b2 = [res["per_domain_test"][d]["b2"]["auc"] for res in per_seed if d in res["per_domain_test"]]
        if not aucs_anchor:
            print(f"  {d}: no test rows in any seed")
            continue
        print(f"  {d}: AUC anchor={np.mean(aucs_anchor):.4f}+-{np.std(aucs_anchor, ddof=1):.4f} "
              f"b2={np.mean(aucs_b2):.4f}+-{np.std(aucs_b2, ddof=1):.4f} "
              f"(delta={np.mean(aucs_b2)-np.mean(aucs_anchor):+.4f})")

    seed_macro_anchor = []
    seed_macro_b2 = []
    seed_worst_anchor = []
    seed_worst_b2 = []
    seed_recall_anchor, seed_recall_b2 = [], []
    seed_pauc_anchor, seed_pauc_b2 = [], []
    seed_f1pct_anchor, seed_f1pct_b2 = [], []
    seed_recallpct_anchor, seed_recallpct_b2 = [], []
    for res in per_seed:
        d_anchor = [res["per_domain_test"][d]["anchor"]["auc"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        d_b2 = [res["per_domain_test"][d]["b2"]["auc"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        seed_macro_anchor.append(np.mean(d_anchor))
        seed_macro_b2.append(np.mean(d_b2))
        seed_worst_anchor.append(np.min(d_anchor))
        seed_worst_b2.append(np.min(d_b2))
        r_anchor = [res["per_domain_test"][d]["anchor"]["recall_at_.1fpr"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        r_b2 = [res["per_domain_test"][d]["b2"]["recall_at_.1fpr"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        seed_recall_anchor.append(np.mean(r_anchor))
        seed_recall_b2.append(np.mean(r_b2))
        p_anchor = [res["per_domain_test"][d]["anchor"]["pauc_.1"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        p_b2 = [res["per_domain_test"][d]["b2"]["pauc_.1"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        seed_pauc_anchor.append(np.mean(p_anchor))
        seed_pauc_b2.append(np.mean(p_b2))
        f1_anchor = [res["per_domain_test"][d]["anchor"]["f1_pct"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        f1_b2 = [res["per_domain_test"][d]["b2"]["f1_pct"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        seed_f1pct_anchor.append(np.mean(f1_anchor))
        seed_f1pct_b2.append(np.mean(f1_b2))
        rc_anchor = [res["per_domain_test"][d]["anchor"]["recall_pct"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        rc_b2 = [res["per_domain_test"][d]["b2"]["recall_pct"] for d in FAIR_DOMAINS if d in res["per_domain_test"]]
        seed_recallpct_anchor.append(np.mean(rc_anchor))
        seed_recallpct_b2.append(np.mean(rc_b2))

    macro_anchor, macro_b2 = np.mean(seed_macro_anchor), np.mean(seed_macro_b2)
    worst_anchor, worst_b2 = np.mean(seed_worst_anchor), np.mean(seed_worst_b2)
    pooled_anchor_auc = np.mean([res["pooled_test"]["anchor"]["auc"] for res in per_seed])
    pooled_b2_auc = np.mean([res["pooled_test"]["b2"]["auc"] for res in per_seed])
    iitb_anchor_auc = np.mean([res["iitb"]["anchor"]["auc"] for res in per_seed])
    iitb_b2_auc = np.mean([res["iitb"]["b2"]["auc"] for res in per_seed])

    print(f"\n(primary metric: macro AUC, domain-equal-weighted, {len(FAIR_DOMAINS)}-domain "
          f"incl. sbi -- sbi's documented data bug found NOT present on re-verification 2026-08-22)")
    print(f"macro AUC (mean+-std over seeds): anchor={macro_anchor:.4f}+-{np.std(seed_macro_anchor, ddof=1):.4f} "
          f"b2={macro_b2:.4f}+-{np.std(seed_macro_b2, ddof=1):.4f} delta={macro_b2-macro_anchor:+.4f}")
    print(f"worst-domain AUC: anchor={worst_anchor:.4f}+-{np.std(seed_worst_anchor, ddof=1):.4f} "
          f"b2={worst_b2:.4f}+-{np.std(seed_worst_b2, ddof=1):.4f} delta={worst_b2-worst_anchor:+.4f}")
    print(f"pooled AUC (secondary, row-weighted): anchor={pooled_anchor_auc:.4f} b2={pooled_b2_auc:.4f} "
          f"delta={pooled_b2_auc-pooled_anchor_auc:+.4f}")
    print(f"macro Recall@.1FPR: anchor={np.mean(seed_recall_anchor):.4f}+-{np.std(seed_recall_anchor, ddof=1):.4f} "
          f"b2={np.mean(seed_recall_b2):.4f}+-{np.std(seed_recall_b2, ddof=1):.4f}")
    print(f"macro pAUC(.1): anchor={np.mean(seed_pauc_anchor):.4f}+-{np.std(seed_pauc_anchor, ddof=1):.4f} "
          f"b2={np.mean(seed_pauc_b2):.4f}+-{np.std(seed_pauc_b2, ddof=1):.4f}")
    print(f"IITB (external, never touched for alpha/cap selection): "
          f"anchor={iitb_anchor_auc:.4f}+-{np.std([res['iitb']['anchor']['auc'] for res in per_seed], ddof=1):.4f} "
          f"b2={iitb_b2_auc:.4f}+-{np.std([res['iitb']['b2']['auc'] for res in per_seed], ddof=1):.4f} "
          f"delta={iitb_b2_auc-iitb_anchor_auc:+.4f}")

    # percentage-scale F1/recall @ threshold=0.5, reporting convention --
    # plain values, no win-count
    print(f"\nF1 (%, threshold=0.5)     : anchor={np.mean(seed_f1pct_anchor):.1f}  b2={np.mean(seed_f1pct_b2):.1f}")
    print(f"recall (%, threshold=0.5) : anchor={np.mean(seed_recallpct_anchor):.1f}  b2={np.mean(seed_recallpct_b2):.1f}")

    n_domains_up = sum(1 for d in FAIR_DOMAINS
                        if np.mean([res["per_domain_test"][d]["b2"]["auc"] for res in per_seed if d in res["per_domain_test"]]) >
                        np.mean([res["per_domain_test"][d]["anchor"]["auc"] for res in per_seed if d in res["per_domain_test"]]))
    direction_consistent = all(seed_macro_b2[i] > seed_macro_anchor[i] for i in range(len(per_seed)))
    print(f"\ndomains AUC improved: {n_domains_up}/{len(FAIR_DOMAINS)}  "
          f"direction consistent across seeds: {direction_consistent}  "
          f"alpha anchor-fallback rate: {fallback_rate:.2f}")
    print("\n[NOTE] This is a complementary robustness check to the formal LODO REJECT verdict "
          "in b2_full_oof_lodo.py -- not a re-adjudication of that verdict.")
    print("\nALL_DONE", flush=True)
    return {
        "macro_auc": {"anchor": macro_anchor, "b2": macro_b2, "delta": macro_b2 - macro_anchor,
                      "anchor_std": float(np.std(seed_macro_anchor, ddof=1)), "b2_std": float(np.std(seed_macro_b2, ddof=1))},
        "worst_auc": {"anchor": worst_anchor, "b2": worst_b2, "delta": worst_b2 - worst_anchor},
        "pooled_auc": {"anchor": pooled_anchor_auc, "b2": pooled_b2_auc},
        "iitb_auc": {"anchor": iitb_anchor_auc, "b2": iitb_b2_auc, "delta": iitb_b2_auc - iitb_anchor_auc},
        "n_domains_up": n_domains_up, "direction_consistent": direction_consistent,
        "alpha_fallback_rate": fallback_rate, "alphas_chosen": alphas_chosen,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="run a single seed and dump JSON (for parallel execution)")
    ap.add_argument("--out", type=str, default=None, help="output JSON path for --seed mode")
    ap.add_argument("--aggregate", nargs="+", default=None, help="paths to per-seed JSON files to aggregate instead of running")
    args = ap.parse_args()

    if args.aggregate:
        per_seed = []
        seeds_used = []
        for p in args.aggregate:
            with open(p) as f:
                d = json.load(f)
            per_seed.append(d["result"])
            seeds_used.append(d["seed"])
        summarize(per_seed, seeds_used)
        return

    print(f"pooled 70:15:15 group-stratified split + IITB external validation, "
          f"K={K}, ALPHAS={ALPHAS}", flush=True)
    rows = load_pool(CSV_PATH)
    rows = bisfd.add_signed(rows)
    iitb_rows = load_pool(IITB_CSV)
    print(f"pooled rows: {len(rows)}  IITB rows: {len(iitb_rows)}", flush=True)

    if args.seed is not None:
        print(f"\n########## seed={args.seed} (single-seed mode) ##########", flush=True)
        result = run_seed(rows, iitb_rows, args.seed)
        out_path = args.out or f"pooled_b2_seed{args.seed}.json"
        with open(out_path, "w") as f:
            json.dump({"seed": args.seed, "result": result}, f, indent=2)
        print(f"\nwrote {out_path}", flush=True)
        print("ALL_DONE", flush=True)
        return

    per_seed = []
    for seed in SEEDS:
        print(f"\n########## seed={seed} ##########", flush=True)
        per_seed.append(run_seed(rows, iitb_rows, seed))
    summarize(per_seed, SEEDS)


if __name__ == "__main__":
    main()
