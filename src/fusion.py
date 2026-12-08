"""Decision fusion used by every protocol (LODO, pooled, in-domain).

1. Source-CDF calibration: each branch score is replaced by its percentile in
   a frozen, source-only out-of-fold reference distribution of the same
   branch (no target scores are ever added to the reference).
2. Equal-weight average of the five calibrated scores.
3. Case-wise causal asymmetric EMA (final framework):
       p_1 = u_1
       p_t = p_{t-1} + a_t (u_t - p_{t-1}),  a_t = 1.0 if u_t > p_{t-1} else 0.01
   reset at the first frame of every video.

`window=` reproduces the controls reported in the paper: window=1 is the
unsmoothed fused score, window=32 the 32-frame causal moving average.
"""
from collections import defaultdict

import numpy as np

import metrics

BRANCHES = ["lgbm", "compression", "cnn", "patch", "tempfreq"]
RISE, DECAY = 1.0, 0.01


def build_source_cdf_reference(branch_scores_oof):
    """branch_scores_oof: dict[branch] -> 1D array of source-only OOF scores."""
    return {b: np.asarray(v) for b, v in branch_scores_oof.items()}


def asymmetric_ema(fused, rows, rise=RISE, decay=DECAY):
    """Causal asymmetric EMA applied independently to every video case, in
    frame order. rows[i] must carry 'dataset', 'case' and 'frame'."""
    fused = np.asarray(fused, dtype=float)
    by_case = defaultdict(list)
    for i, r in enumerate(rows):
        by_case[(r["dataset"], r["case"])].append(i)
    out = np.empty(len(fused))
    for ix in by_case.values():
        ix = sorted(ix, key=lambda i: int(rows[i]["frame"]))
        s = fused[ix[0]]
        for i in ix:
            x = fused[i]
            s += (rise if x > s else decay) * (x - s)
            out[i] = s
    return out


def fuse(branch_scores_eval, source_cdf_reference, rows_eval, window=None):
    """Returns (final_scores, calibrated_branch_scores).

    window=None -> asymmetric EMA (final framework, default)
    window=1    -> no temporal smoothing
    window=k    -> k-frame causal moving average (control)
    """
    calibrated = {
        b: metrics.source_cdf_transform(source_cdf_reference[b], branch_scores_eval[b])
        for b in BRANCHES if b in branch_scores_eval
    }
    fused = np.mean(np.stack(list(calibrated.values()), axis=0), axis=0)
    if window is None:
        return asymmetric_ema(fused, rows_eval), calibrated
    return metrics.causal_rolling_mean(fused, rows_eval, window), calibrated
