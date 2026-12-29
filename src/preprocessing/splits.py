"""Leakage-free train/val/test assignment at the *source* level.

RAGTruth has six responses (one per generator) for every source (same retrieved context).
Splitting at response level would put near-duplicate evidence in both validation and test,
so everything is assigned by source_id. The official train/test split is already
source-disjoint (checked in `make_splits`); validation is carved out of train only.
"""
from __future__ import annotations

import random
from collections import defaultdict


def make_splits(responses, sources, val_frac: float = 0.1, seed: int = 42) -> dict:
    official = defaultdict(set)
    for r in responses:
        official[r["source_id"]].add(r["split"])
    multi = [s for s, v in official.items() if len(v) > 1]
    if multi:
        raise ValueError(f"{len(multi)} sources occur in more than one official split (leakage)")
    assign, train_by_task = {}, defaultdict(list)
    for sid, v in official.items():
        sp = next(iter(v))
        if sp == "test":
            assign[sid] = "test"
        else:
            train_by_task[sources[sid]["task_type"]].append(sid)
    rng = random.Random(seed)
    for task in sorted(train_by_task):
        ids = sorted(train_by_task[task])
        rng.shuffle(ids)
        n_val = max(1, round(len(ids) * val_frac))
        for i, sid in enumerate(ids):
            assign[sid] = "val" if i < n_val else "train"
    return assign
