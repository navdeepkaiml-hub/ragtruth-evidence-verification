"""Metrics. Positive class = hallucinated/unsupported. Claim-level and response-level metrics
are computed by the same functions but on different units and are never mixed."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

NAN = float("nan")


def _div(a, b):
    return float(a) / float(b) if b else NAN


def confusion(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    return (int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 1)).sum()),
            int(((y == 1) & (pred == 0)).sum()), int(((y == 0) & (pred == 0)).sum()))


def binary_metrics(y, pred) -> dict:
    tp, fp, fn, tn = confusion(y, pred)
    f1_pos, f1_neg = _div(2 * tp, 2 * tp + fp + fn), _div(2 * tn, 2 * tn + fn + fp)
    macro = float(np.mean([f1_pos, f1_neg])) if not (np.isnan(f1_pos) or np.isnan(f1_neg)) else NAN
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
            "precision": _div(tp, tp + fp), "recall": _div(tp, tp + fn), "f1": f1_pos, "macro_f1": macro,
            "fpr": _div(fp, fp + tn), "fnr": _div(fn, fn + tp), "accuracy": _div(tp + tn, tp + fp + fn + tn),
            "base_rate": _div(tp + fn, tp + fp + fn + tn)}


def ranking_metrics(y, s) -> dict:
    y = np.asarray(y, dtype=int)
    if y.size == 0 or y.min() == y.max():
        return {"pr_auc": NAN, "roc_auc": NAN}
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}


def fpr_at_recall(y, s, targets=(0.8, 0.9, 0.95)) -> dict:
    """Smallest false-positive rate that reaches each target recall (read off the ROC curve)."""
    from sklearn.metrics import roc_curve

    y = np.asarray(y, dtype=int)
    if y.size == 0 or y.min() == y.max():
        return {str(t): NAN for t in targets}
    fpr, tpr, _ = roc_curve(y, s)
    return {str(t): float(fpr[min(int(np.searchsorted(tpr, t, side="left")), len(fpr) - 1)]) for t in targets}


def select_threshold_f1(y, s):
    """Threshold t maximising F1 of the positive class for the rule `score >= t` (validation data only)."""
    p, r, thr = precision_recall_curve(np.asarray(y, dtype=int), s)
    p, r = p[:-1], r[:-1]
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)
