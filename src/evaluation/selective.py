"""Confidence-based abstention (selective prediction).

confidence = |score - threshold|  (distance to the decision boundary).
delta is chosen on VALIDATION so that a target fraction of validation claims is kept; applying
the same delta to TEST gives a *realised* coverage that is always reported next to the metrics.
"""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import NAN, binary_metrics


def margin_confidence(score, tau):
    return np.abs(np.asarray(score, dtype=float) - tau)


def delta_for_coverage(conf_val, coverage: float) -> float:
    if coverage >= 1.0:
        return -np.inf
    return float(np.quantile(conf_val, 1.0 - coverage))


def selective_report(y, pred, conf, delta) -> dict:
    y, pred, conf = np.asarray(y, dtype=int), np.asarray(pred, dtype=int), np.asarray(conf)
    keep = conf >= delta
    m = binary_metrics(y[keep], pred[keep]) if keep.any() else {}
    pos, neg = y == 1, y == 0
    return {
        "coverage": float(keep.mean()), "n_kept": int(keep.sum()), "n_abstained": int((~keep).sum()),
        "selective_risk": (1.0 - m["accuracy"]) if m else NAN,       # error rate among answered claims
        "precision": m.get("precision", NAN), "recall": m.get("recall", NAN), "f1": m.get("f1", NAN),
        "pos_abstained_frac": float(1 - keep[pos].mean()) if pos.any() else NAN,
        "neg_abstained_frac": float(1 - keep[neg].mean()) if neg.any() else NAN,
    }


def risk_coverage_curve(y, pred, conf):
    order = np.argsort(-np.asarray(conf), kind="stable")           # most confident first
    err = (np.asarray(y)[order] != np.asarray(pred)[order]).astype(float)
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n


def aurc(risk) -> float:
    """Area under the risk-coverage curve (mean selective risk over all coverage levels; lower is better)."""
    return float(np.mean(risk))
