#!/usr/bin/env python
"""Verifies the "zero scene-group overlap" claim directly on the published
manifests (no code or data needed): for every seed and held-out domain,
D_T^A and D_T^E are disjoint, together cover the domain, and every scene group
of data/scenes.csv appears; in the pooled 70/15/15 manifest every scene group
is assigned to exactly one partition per seed.

Usage: python tools/check_split_overlap.py
"""
import csv
import json
import os
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
groups = defaultdict(set)
for r in csv.DictReader(open(os.path.join(ROOT, "scenes.csv"))):
    groups[r["dataset"]].add(r["scene_group"])

m = json.load(open(os.path.join(ROOT, "splits", "lodo_adapt_manifest.json")))
bad = 0
for seed, doms in m["seeds"].items():
    for dom, d in doms.items():
        a, t = set(d["adapt_groups"]), set(d["test_groups"])
        ok = not (a & t) and (a | t) == groups[dom]
        bad += not ok
        if not ok:
            print(f"FAIL lodo seed{seed} {dom}: overlap={len(a & t)} missing={len(groups[dom] - a - t)}")
print(f"LODO: {len(m['seeds'])} seeds x {len(doms)} domains checked, {bad} failures "
      f"(adapt/test disjoint, cover all {sum(len(g) for g in groups.values())} scene groups; "
      f"source = the other four domains, so source/target overlap is impossible)")

p = json.load(open(os.path.join(ROOT, "splits", "split_manifest_70_15_15.json")))
all_keys = {f"{ds}␟{g}" for ds, gs in groups.items() for g in gs}
for seed, s in p["manifest"].items():
    assigned = s["assign"]
    missing = all_keys - set(assigned)
    print(f"pooled seed{seed}: {len(assigned)} groups, each in exactly one partition "
          f"({dict(sorted(defaultdict(int, {v: list(assigned.values()).count(v) for v in set(assigned.values())}).items()))}), missing {len(missing)}")
