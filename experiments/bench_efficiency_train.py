#!/usr/bin/env python
"""Instrumented single LODO fold (same code path as run_lodo_adapt.run_cell,
split into timed stages) to report per-stage wall time, optimization steps,
and peak GPU / host memory for the efficiency table.

Usage: CUDA_VISIBLE_DEVICES=1 python3 bench_efficiency_train.py --held-out sbi --seed 0
"""
import argparse
import json
import resource
import sys
import time

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402,F401  (puts src/core and src/branches on sys.path)

import numpy as np
import torch

import paths
import data
import splits
import fusion
import metrics
import lgbm_branch
import cnn_branch
import patch_branch
import tempfreq_branch
import forensic_map_encoder_model_a as fmea
import patch_mil_model as pmm
import temporal_frequency_model as tfm
import train_eval_bisfd_pooled_split as bisfd
from run_lodo_adapt import CNN_HPARAMS, PATCH_HPARAMS, TEMPFREQ_HPARAMS, ADAPT_FRAC, _case_subset, build_reference

STAGES = {}


class Stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        STAGES[self.name] = {"sec": time.time() - self.t0, "peak_gpu_gib": gpu,
                             "host_maxrss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
        print(f"[stage] {self.name}: {STAGES[self.name]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--held-out", default="sbi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/bench_efficiency_train.json")
    args = ap.parse_args()
    seed, held_out = args.seed, args.held_out

    rows = data.load_rows()
    lookup = tempfreq_branch.build_rgb_prev_lookup(rows)
    n_frames_total = len(rows)

    with Stage("feature_prep_maps_all_603_videos"):
        cnn_cd_all = cnn_branch.build_all_case_maps(rows)
        patch_cd_all = patch_branch.build_all_case_maps(rows)
        tf_cd_all = tempfreq_branch.build_all_case_maps(rows)

    with Stage("reference_build"):
        reference = build_reference(held_out, rows, cnn_cd_all, patch_cd_all, tf_cd_all, seed=seed)

    fold = splits.lodo_adapt_splits(rows, seed=seed, adapt_frac=ADAPT_FRAC, verbose=False)[held_out]
    source_rows, adapt_rows, test_rows = fold["source"], fold["adapt"], fold["test"]
    torch.manual_seed(seed)
    steps = {}

    # ---------------- zero-shot source training ----------------
    with Stage("train_lgbm_x2"):
        lgbm_r, lgbm_k = lgbm_branch.fit_zero_shot(source_rows, data.BASE_FEATS, seed)
        comp_r, comp_k = lgbm_branch.fit_zero_shot(source_rows, data.COMP_FEATS, seed)
    with Stage("train_cnn"):
        cnn_train = _case_subset(cnn_cd_all, source_rows)
        Xc, Yc, _, _, _ = fmea.make_windows(cnn_train, stride=fmea.STRIDE_TRAIN)
        steps["cnn"] = {"epochs": fmea.EPOCHS, "batch": fmea.BATCH_SIZE, "steps_per_epoch": int(np.ceil(len(Xc) / fmea.BATCH_SIZE))}
        cnn_m = fmea.train_model_a(Xc, Yc)
        del Xc
    with Stage("train_patch"):
        patch_train = _case_subset(patch_cd_all, source_rows)
        Xp, Yp, _, _ = pmm.make_windows(patch_train, stride=pmm.STRIDE_TRAIN)
        steps["patch"] = {"epochs": pmm.EPOCHS, "batch": pmm.BATCH_SIZE, "steps_per_epoch": int(np.ceil(len(Xp) / pmm.BATCH_SIZE))}
        patch_m = pmm.train_patch_mil(Xp, Yp)
        del Xp
    tf_train = _case_subset(tf_cd_all, source_rows)
    act_mean, act_std = tempfreq_branch.rgb_prev_stats(source_rows, lookup)
    activity = (lookup, act_mean, act_std)
    with Stage("train_tempfreq_ext"):
        Xt, Yt, ct, ft = tfm.make_windows(tf_train, stride=tfm.STRIDE_TRAIN)
        Xt = tempfreq_branch._augment_activity(Xt, ct, ft, *activity)
        steps["tempfreq"] = {"epochs": tfm.EPOCHS, "batch": tfm.BATCH_SIZE, "steps_per_epoch": int(np.ceil(len(Xt) / tfm.BATCH_SIZE))}
        tf_m = tfm.train_freq_model(Xt, Yt)

    # ---------------- target adaptation ----------------
    with Stage("adapt_all_branches"):
        ft_lgbm = lgbm_branch.fit_finetuned(lgbm_r, lgbm_k, adapt_rows, data.BASE_FEATS, seed)
        ft_comp = lgbm_branch.fit_finetuned(comp_r, comp_k, adapt_rows, data.COMP_FEATS, seed)
        Xa, Ya, _, _, _ = fmea.make_windows(_case_subset(cnn_cd_all, adapt_rows), stride=fmea.STRIDE_TRAIN)
        cnn_m = cnn_branch.finetune(cnn_m, Xa, Ya, seed, CNN_HPARAMS["epochs"], CNN_HPARAMS["lr"])
        Xap, Yap, _, _ = pmm.make_windows(_case_subset(patch_cd_all, adapt_rows), stride=pmm.STRIDE_TRAIN)
        patch_m = patch_branch.finetune(patch_m, Xap, Yap, seed, PATCH_HPARAMS["epochs"], PATCH_HPARAMS["lr"])
        Xat, Yat, cat_, fat = tfm.make_windows(_case_subset(tf_cd_all, adapt_rows), stride=tfm.STRIDE_TRAIN)
        Xat = tempfreq_branch._augment_activity(Xat, cat_, fat, *activity)
        tf_m = tempfreq_branch.finetune(tf_m, Xat, Yat, seed, TEMPFREQ_HPARAMS["epochs"], TEMPFREQ_HPARAMS["lr"])
    steps["n_adapt_frames"] = len(adapt_rows)

    # ---------------- evaluation (GPU) ----------------
    with Stage("eval_test_set_gpu"):
        s = {"lgbm": lgbm_branch.predict(ft_lgbm, test_rows, data.BASE_FEATS, lgbm_k),
             "compression": lgbm_branch.predict(ft_comp, test_rows, data.COMP_FEATS, comp_k)}
        s["cnn"], y = cnn_branch.dense_scores_by_row(cnn_m, _case_subset(cnn_cd_all, test_rows), test_rows)
        s["patch"], _ = patch_branch.dense_scores_by_row(patch_m, _case_subset(patch_cd_all, test_rows), test_rows)
        s["tempfreq"], _ = tempfreq_branch.dense_scores_by_row(tf_m, _case_subset(tf_cd_all, test_rows), test_rows, activity=activity)
        sm, _ = fusion.fuse(s, reference, test_rows)
    auc = metrics.full_metrics(y, sm)["auc"]

    out = {"held_out": held_out, "seed": seed, "auc_activity_ext": auc, "n_frames_all": n_frames_total,
           "n_source": len(source_rows), "n_adapt": len(adapt_rows), "n_test": len(test_rows),
           "stages": STAGES, "steps": steps,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
