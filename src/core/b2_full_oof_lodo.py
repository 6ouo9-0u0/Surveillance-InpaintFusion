"""Helper routines (group-cross-fitting, calibration utilities) reused by the
split code. The auxiliary residual model defined here is not part of the
final framework.
"""
import os
import csv
import sys


import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

import lodo_fusion as lf
import train_eval_bisfd_pooled_split as bisfd

CSV_PATH = "<not-included-in-release>"
DOMAINS = ["lasiesta", "shanghaitech", "cdnet", "streetscene", "sbi"]
SEEDS = [0, 1, 2]
K = 32
N_INNER_FOLDS = 5
TARGET_FPR = 0.10
EPS = 1e-4
ALPHAS = [0.0, 0.05, 0.10, 0.20]
DELTA = 1.0
MLP_LR = 0.01
MLP_EPOCHS = 60
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

FEATS_A3 = ["compdrift_max", "compdrift_mean", "compdrift_cvar05", "compdrift_cvar10",
            "framepair_max", "framepair_mean", "framepair_cvar05", "framepair_cvar10",
            "dinov2_max", "dinov2_mean",
            "inter_U_cvar05", "inter_U_cvar10",
            "inter_CCF_cvar05", "inter_CCF_cvar10",
            "inter_CCD_cvar05", "inter_CCD_cvar10",
            "inter_CFD_cvar05", "inter_CFD_cvar10",
            "inter_CCFD_cvar05", "inter_CCFD_cvar10"]

# 8-dim [C,F,D,U,CF,CD,FD,CFD] evidence vector, reusing existing columns
EVIDENCE_COLS = ["compdrift_mean", "framepair_mean", "dinov2_mean",
                 "inter_U_cvar05", "inter_CCF_cvar05", "inter_CCD_cvar05",
                 "inter_CFD_cvar05", "inter_CCFD_cvar05"]


def load_pool():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["frame"] = int(float(r["frame"]))
    return rows


def to_logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def percentile_rank(x):
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x))
    return ranks / max(len(x) - 1, 1)


def causal_rolling_mean(scores, rows, window):
    by_case = {}
    for i, r in enumerate(rows):
        by_case.setdefault(r["case"], []).append(i)
    for c in by_case:
        by_case[c].sort(key=lambda i: int(rows[i]["frame"]))
    out = np.zeros(len(scores))
    for c, idx in by_case.items():
        idx = np.array(idx)
        vals = scores[idx]
        n = len(idx)
        for i in range(n):
            lo = max(0, i - window + 1)
            out[idx[i]] = np.mean(vals[lo:i + 1])
    return out


def recall_at_fpr(y_true, y_score, target_fpr=TARGET_FPR):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def partial_auc(y_true, y_score, max_fpr):
    return float(roc_auc_score(y_true, y_score, max_fpr=max_fpr))


def build_evidence_matrix(rows, scaler_lo=None, scaler_hi=None):
    """Returns (N,8) matrix in [-1,1]. If scaler_lo/hi given, uses them
    (train-only fit applied to val/test); else fits from these rows (use
    ONLY on the fitting rows)."""
    raw = np.array([[bisfd.cw.safe_float(r.get(c, 0.0)) for c in EVIDENCE_COLS] for r in rows], dtype=np.float32)
    if scaler_lo is None:
        scaler_lo = np.percentile(raw, 1, axis=0)
        scaler_hi = np.percentile(raw, 99, axis=0)
    span = np.clip(scaler_hi - scaler_lo, 1e-8, None)
    z = np.clip((raw - scaler_lo) / span, 0, 1) * 2 - 1
    return z.astype(np.float32), scaler_lo, scaler_hi


class MatchedMLPResidual(nn.Module):
    def __init__(self, in_dim=8, hidden=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, z):
        return torch.tanh(self.net(z).squeeze(-1))


def fit_calibration(s_train, y_train):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression()
    lr.fit(s_train.reshape(-1, 1), y_train)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def train_residual(z_train, anchor_logit_train, y_train, alpha, seed):
    torch.manual_seed(seed)
    model = MatchedMLPResidual().to(DEVICE)
    scale = nn.Parameter(torch.tensor(1.0, device=DEVICE))
    opt = torch.optim.Adam(list(model.parameters()) + [scale], lr=MLP_LR)
    bce = nn.BCEWithLogitsLoss()
    Zt = torch.from_numpy(z_train).to(DEVICE)
    Lt = torch.from_numpy(anchor_logit_train).to(DEVICE)
    Yt = torch.from_numpy(y_train.astype(np.float32)).to(DEVICE)
    n = Zt.shape[0]
    batch = 2048
    for epoch in range(MLP_EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            q = torch.clamp(scale * model(Zt[idx]), -DELTA, DELTA)
            logit = Lt[idx] + alpha * q
            loss = bce(logit, Yt[idx]) + 0.01 * (q ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model, scale


def predict_residual(model, scale, z, anchor_logit, alpha):
    model.eval()
    with torch.no_grad():
        Zt = torch.from_numpy(z).to(DEVICE)
        q = torch.clamp(scale * model(Zt), -DELTA, DELTA).cpu().numpy()
    logit = anchor_logit + alpha * q
    return 1 / (1 + np.exp(-logit))


def cross_fit_a3_anchor(train_rows, seed):
    """5-fold group cross-fit: every train row gets an A3 anchor score from
    an LGBM that never saw its group. Returns smoothed OOF anchor score."""
    import random
    groups = sorted(set(bisfd.group_key(r["case"]) for r in train_rows))
    rng = random.Random(seed)
    rng.shuffle(groups)
    fold_of_group = {g: i % N_INNER_FOLDS for i, g in enumerate(groups)}
    row_fold = np.array([fold_of_group[bisfd.group_key(r["case"])] for r in train_rows])

    oof_smooth = np.zeros(len(train_rows), dtype=np.float32)
    for fold_i in range(N_INNER_FOLDS):
        val_mask = row_fold == fold_i
        val_rows = [r for r, m in zip(train_rows, val_mask) if m]
        fit_rows = [r for r, m in zip(train_rows, val_mask) if not m]
        if not val_rows or not fit_rows:
            continue
        a3_v = lf.lgbm_train_predict(fit_rows, val_rows, FEATS_A3, seed=seed)
        smooth_v = causal_rolling_mean(a3_v, val_rows, K)
        oof_smooth[np.where(val_mask)[0]] = smooth_v
    return oof_smooth


def run_once(rows, seed):
    results = {}
    for held_out in DOMAINS:
        train_rows = [r for r in rows if r["dataset"] != held_out]
        test_rows = [r for r in rows if r["dataset"] == held_out]
        y_test = bisfd.cw.labels(test_rows).astype(int)
        y_train = bisfd.cw.labels(train_rows).astype(int)

        # official A3 anchor: fit on all 4 source domains, score held-out domain
        a3_test = lf.lgbm_train_predict(train_rows, test_rows, FEATS_A3, seed=seed)
        smooth_test_anchor = causal_rolling_mean(a3_test, test_rows, K)

        print(f"  [seed={seed}] {held_out}: cross-fitting A3 anchor (train rows)...", flush=True)
        smooth_train_anchor = cross_fit_a3_anchor(train_rows, seed)

        # BUGFIX (2026-08-22): smooth_{train,test}_anchor are raw LGBMRanker
        # (lambdarank) scores -- NOT probabilities in [0,1]. to_logit()
        # assumed [0,1] and silently clipped/destroyed the ranking under a
        # naive logit transform, which is why alpha=0 (exact-fallback) did
        # NOT reproduce the anchor's own AUC in the first run. Fix: fit a
        # proper monotonic logistic calibration on the TRAIN (OOF) anchor
        # score only, then use its own linear pre-sigmoid output as the
        # logit directly -- this guarantees alpha=0 is an EXACT, bitwise
        # fallback to a monotonic transform of the anchor (same AUC).
        cal_a, cal_b = fit_calibration(smooth_train_anchor, y_train)
        l_anchor_train = (cal_a * smooth_train_anchor + cal_b).astype(np.float32)
        l_anchor_test = (cal_a * smooth_test_anchor + cal_b).astype(np.float32)

        z_train, lo, hi = build_evidence_matrix(train_rows)
        z_test, _, _ = build_evidence_matrix(test_rows, lo, hi)

        # inner val split (last 20% of train GROUPS chronologically-agnostic,
        # simple random group split) to select alpha -- never touches test_rows
        groups = sorted(set(bisfd.group_key(r["case"]) for r in train_rows))
        import random
        rng = random.Random(seed)
        rng.shuffle(groups)
        n_val_g = max(1, len(groups) // 5)
        val_groups = set(groups[:n_val_g])
        inner_val_mask = np.array([bisfd.group_key(r["case"]) in val_groups for r in train_rows])
        inner_tr_mask = ~inner_val_mask

        best_alpha, best_auc = 0.0, -1
        for alpha in ALPHAS:
            m, s = train_residual(z_train[inner_tr_mask], l_anchor_train[inner_tr_mask],
                                   y_train[inner_tr_mask], alpha, seed)
            pred_val = predict_residual(m, s, z_train[inner_val_mask], l_anchor_train[inner_val_mask], alpha)
            y_val = y_train[inner_val_mask]
            if len(set(y_val.tolist())) < 2:
                continue
            auc_val = roc_auc_score(y_val, pred_val)
            if auc_val > best_auc:
                best_auc, best_alpha = auc_val, alpha
        print(f"  [seed={seed}] {held_out}: selected alpha={best_alpha} (inner-val AUC={best_auc:.4f})", flush=True)

        # refit residual on FULL train (all inner folds) at the selected alpha
        model, scale = train_residual(z_train, l_anchor_train, y_train, best_alpha, seed)
        final_test = predict_residual(model, scale, z_test, l_anchor_test, best_alpha)

        metrics = {}
        for name, s in [("anchor", smooth_test_anchor), ("b2", final_test)]:
            metrics[name] = {
                "auc": roc_auc_score(y_test, s),
                "recall": recall_at_fpr(y_test, s),
                "pauc": partial_auc(y_test, s, 0.1),
            }
        results[held_out] = metrics
        print(f"  [seed={seed}] {held_out}: anchor(AUC={metrics['anchor']['auc']:.4f} "
              f"R@.1={metrics['anchor']['recall']:.4f} pAUC={metrics['anchor']['pauc']:.4f}) | "
              f"B2(AUC={metrics['b2']['auc']:.4f} R@.1={metrics['b2']['recall']:.4f} "
              f"pAUC={metrics['b2']['pauc']:.4f}) alpha={best_alpha}", flush=True)
    return results


def main():
    print(f"K={K} N_INNER_FOLDS={N_INNER_FOLDS} ALPHAS={ALPHAS} (B2 matched-MLP bounded residual "
          f"over A3+K32 anchor, full 5-fold OOF cross-fit)", flush=True)
    rows = load_pool()
    rows = bisfd.add_signed(rows)

    per_seed = []
    for seed in SEEDS:
        print(f"\n########## seed={seed} ##########", flush=True)
        per_seed.append(run_once(rows, seed))

    print("\n" + "=" * 90)
    print("=== 3-seed domain summary ===", flush=True)
    domain_avg = {d: {"anchor": {}, "b2": {}} for d in DOMAINS}
    for d in DOMAINS:
        for metric in ["auc", "recall", "pauc"]:
            for variant in ["anchor", "b2"]:
                vals = [res[d][variant][metric] for res in per_seed]
                domain_avg[d][variant][metric] = np.mean(vals)
        b, t = domain_avg[d]["anchor"], domain_avg[d]["b2"]
        print(f"  {d}: AUC anchor={b['auc']:.4f} b2={t['auc']:.4f} (d={t['auc']-b['auc']:+.4f}) | "
              f"R@.1 anchor={b['recall']:.4f} b2={t['recall']:.4f} (d={t['recall']-b['recall']:+.4f}) | "
              f"pAUC anchor={b['pauc']:.4f} b2={t['pauc']:.4f} (d={t['pauc']-b['pauc']:+.4f})", flush=True)

    fair_domains = [d for d in DOMAINS if d != "sbi"]
    seed_macro_anchor_auc = [np.mean([res[d]["anchor"]["auc"] for d in fair_domains]) for res in per_seed]
    seed_macro_b2_auc = [np.mean([res[d]["b2"]["auc"] for d in fair_domains]) for res in per_seed]
    seed_worst_anchor_auc = [min(res[d]["anchor"]["auc"] for d in fair_domains) for res in per_seed]
    seed_worst_b2_auc = [min(res[d]["b2"]["auc"] for d in fair_domains) for res in per_seed]
    seed_macro_anchor_recall = [np.mean([res[d]["anchor"]["recall"] for d in fair_domains]) for res in per_seed]
    seed_macro_b2_recall = [np.mean([res[d]["b2"]["recall"] for d in fair_domains]) for res in per_seed]
    seed_macro_anchor_pauc = [np.mean([res[d]["anchor"]["pauc"] for d in fair_domains]) for res in per_seed]
    seed_macro_b2_pauc = [np.mean([res[d]["b2"]["pauc"] for d in fair_domains]) for res in per_seed]

    macro_anchor_auc, macro_b2_auc = np.mean(seed_macro_anchor_auc), np.mean(seed_macro_b2_auc)
    worst_anchor_auc, worst_b2_auc = np.mean(seed_worst_anchor_auc), np.mean(seed_worst_b2_auc)
    macro_anchor_recall, macro_b2_recall = np.mean(seed_macro_anchor_recall), np.mean(seed_macro_b2_recall)
    macro_anchor_pauc, macro_b2_pauc = np.mean(seed_macro_anchor_pauc), np.mean(seed_macro_b2_pauc)

    n_domains_up = sum(1 for d in fair_domains if domain_avg[d]["b2"]["auc"] > domain_avg[d]["anchor"]["auc"])
    direction_consistent = all(seed_macro_b2_auc[i] > seed_macro_anchor_auc[i] for i in range(len(SEEDS)))

    print(f"\n(fair {len(fair_domains)}-domain macro, sbi excluded per project convention)")
    print(f"macro AUC:    anchor={macro_anchor_auc:.4f} B2={macro_b2_auc:.4f} delta={macro_b2_auc-macro_anchor_auc:+.4f}")
    print(f"worst AUC:    anchor={worst_anchor_auc:.4f} B2={worst_b2_auc:.4f} delta={worst_b2_auc-worst_anchor_auc:+.4f}")
    print(f"macro Recall@.1FPR: anchor={macro_anchor_recall:.4f} B2={macro_b2_recall:.4f} delta={macro_b2_recall-macro_anchor_recall:+.4f}")
    print(f"macro pAUC(.1): anchor={macro_anchor_pauc:.4f} B2={macro_b2_pauc:.4f} delta={macro_b2_pauc-macro_anchor_pauc:+.4f}")
    print(f"domains AUC improved: {n_domains_up}/{len(fair_domains)}")
    print(f"direction consistent across all {len(SEEDS)} seeds: {direction_consistent}")

    c1 = (macro_b2_auc - macro_anchor_auc) >= 0.008
    c2 = worst_b2_auc >= worst_anchor_auc
    c3 = n_domains_up >= 4
    c4 = macro_b2_recall >= macro_anchor_recall
    c5 = macro_b2_pauc >= macro_anchor_pauc
    c6 = direction_consistent
    verdict = "ADOPT" if (c1 and c2 and c3 and c4 and c5 and c6) else "REJECT"
    print(f"\ncriteria: dMacro>=0.008={c1} worst_not_down={c2} >=4/5domains={c3} "
          f"recall_not_down={c4} pAUC_not_down={c5} direction_consistent={c6}")
    print(f"FINAL VERDICT: {verdict}")
    print("\nALL_DONE", flush=True)


if __name__ == "__main__":
    main()
