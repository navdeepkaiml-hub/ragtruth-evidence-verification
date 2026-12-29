"""Cluster bootstrap over source_id (six responses and all their sentences share one source, so
resampling sentences independently would understate uncertainty). Paired: both systems are
evaluated on the same resampled sources."""
from __future__ import annotations

import numpy as np


def cluster_bootstrap(cluster_ids, metric_fns: dict, B: int = 1000, seed: int = 42) -> dict:
    groups = {}
    for i, c in enumerate(cluster_ids):
        groups.setdefault(c, []).append(i)
    arrs = [np.asarray(v) for _, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(B) for k in metric_fns}
    for b in range(B):
        pick = rng.integers(0, len(arrs), len(arrs))
        idx = np.concatenate([arrs[i] for i in pick])
        for name, f in metric_fns.items():
            draws[name][b] = f(idx)
    return draws


def percentile_ci(x, level: float = 0.95):
    a = (1 - level) / 2 * 100
    return float(np.nanpercentile(x, a)), float(np.nanpercentile(x, 100 - a))
