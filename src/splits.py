"""Group-safe splitters for both protocols in this release. Both reuse
bisfd._raw_hash_value(dataset, group, seed) -- the project's deterministic,
order/count-independent hash -- so a case's assignment never depends on how
many groups any OTHER domain has (see train_eval_bisfd_pooled_split.
stable_fold's docstring).

  pooled_70_15_15   : the canonical, already-published split_manifest (same
                       held-out groups as every other headline model in this
                       project -- B2, DCR-Net, the 5-way base checkpoint).
  lodo_adapt        : leave-one-domain-out + a labeled adapt-set carved out
                       of the held-out domain's own groups.
  indomain_701020   : per-domain 70/10/20 control (does DA help/harm with no
                       real distribution shift?).
"""
from collections import defaultdict

import data
import paths  # noqa: F401
import train_eval_bisfd_pooled_split as bisfd
from pooled_split_b2 import apply_split, assert_no_leakage
import split_manifest

HASH_MAX = 2.0 ** 64


def pooled_70_15_15(main_rows, seed):
    """Returns (train_rows, val_rows, test_rows) from the canonical,
    already-published manifest -- unchanged from B2/DCR-Net/the 5-way base
    checkpoint, so this release's pooled-protocol numbers sit on the exact
    same held-out groups as those existing results."""
    assign, split_summary = split_manifest.assign_for_seed(seed)
    train_rows, val_rows, test_rows = apply_split(main_rows, assign)
    assert_no_leakage(train_rows, val_rows, test_rows)
    return train_rows, val_rows, test_rows, split_summary


def _hash_frac(dataset, group, seed):
    return bisfd._raw_hash_value(dataset, group, seed) / HASH_MAX


def _groups_by_domain(rows):
    out = defaultdict(set)
    for r in rows:
        out[r["dataset"]].add(r["_group"])
    return out


def _assign_buckets(groups, dataset, seed, bucket_fracs, bucket_names):
    groups = sorted(groups)
    assigned = {}
    for g in groups:
        frac = _hash_frac(dataset, g, seed)
        for name, hi in zip(bucket_names, bucket_fracs):
            if frac < hi:
                assigned[g] = name
                break
        else:
            assigned[g] = bucket_names[-1]

    by_bucket = defaultdict(list)
    for g, name in assigned.items():
        by_bucket[name].append(g)

    lo = 0.0
    for name, hi in zip(bucket_names, bucket_fracs):
        if not by_bucket[name] and len(groups) >= len(bucket_names):
            target_center = (lo + hi) / 2.0
            donor_bucket = max(by_bucket.items(), key=lambda kv: len(kv[1]))[0]
            best_g = min(by_bucket[donor_bucket],
                         key=lambda g: abs(_hash_frac(dataset, g, seed) - target_center))
            by_bucket[donor_bucket].remove(best_g)
            by_bucket[name].append(best_g)
        lo = hi
    return by_bucket


def _rows_for_groups(rows_by_group, groups):
    out = []
    for g in groups:
        out.extend(rows_by_group[g])
    return out


def _index_by_group(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["_group"]].append(r)
    return out


def lodo_adapt_splits(rows, seed, adapt_frac=0.2, verbose=True):
    """5 folds, target domain rotates through data.DOMAINS. dict
    held_out -> {"source": [...], "adapt": [...], "test": [...]}."""
    by_group = _index_by_group(rows)
    groups_by_domain = _groups_by_domain(rows)

    folds = {}
    for held_out in data.DOMAINS:
        source_rows = [r for r in rows if r["dataset"] != held_out]
        target_groups = groups_by_domain[held_out]
        buckets = _assign_buckets(target_groups, held_out, seed,
                                   bucket_fracs=(adapt_frac, 1.0),
                                   bucket_names=("adapt", "test"))
        adapt_rows = _rows_for_groups(by_group, buckets["adapt"])
        test_rows = _rows_for_groups(by_group, buckets["test"])
        assert set(buckets["adapt"]).isdisjoint(buckets["test"])
        folds[held_out] = {"source": source_rows, "adapt": adapt_rows, "test": test_rows}
        if verbose:
            print(f"  [lodo_adapt seed={seed}] held_out={held_out}: source_rows={len(source_rows)} "
                  f"adapt_groups={len(buckets['adapt'])} ({len(adapt_rows)} rows) "
                  f"test_groups={len(buckets['test'])} ({len(test_rows)} rows)", flush=True)
    return folds


def indomain_701020_splits(rows, seed, fracs=(0.7, 0.1, 0.2), verbose=True):
    assert abs(sum(fracs) - 1.0) < 1e-9
    by_group = _index_by_group(rows)
    groups_by_domain = _groups_by_domain(rows)
    cum = (fracs[0], fracs[0] + fracs[1], 1.0)
    names = ("pretrain", "adapt", "test")

    out = {}
    for dom in data.DOMAINS:
        groups = groups_by_domain[dom]
        buckets = _assign_buckets(groups, dom, seed, bucket_fracs=cum, bucket_names=names)
        assert set(buckets["pretrain"]).isdisjoint(buckets["adapt"])
        assert set(buckets["pretrain"]).isdisjoint(buckets["test"])
        assert set(buckets["adapt"]).isdisjoint(buckets["test"])
        split = {name: _rows_for_groups(by_group, buckets[name]) for name in names}
        out[dom] = split
        if verbose:
            print(f"  [indomain seed={seed}] {dom}: " +
                  " ".join(f"{name}={len(buckets[name])}g/{len(split[name])}r" for name in names), flush=True)
    return out
