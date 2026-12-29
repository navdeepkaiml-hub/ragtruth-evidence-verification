"""Paired cluster resampling with tie-preserving weighted AP and ROC-AUC."""
import hashlib

import numpy as np
from sklearn.metrics import precision_recall_curve

from .io_utils import require


def div(a, b):
    return float(a / b) if b else np.nan


def f1_threshold(y, score):
    require(len(np.unique(y)) == 2, "Validation F1 needs both labels")
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    return float(t[f.argmax()])


def ties(ids, seed):
    return np.array([hashlib.sha256(f"{seed}|{i}".encode()).hexdigest() for i in ids])


def budget_fit(s, keys, budget):
    s = np.asarray(s)
    k = int(np.floor(budget * len(s)))
    if k == 0:
        return dict(score=None, tie=None)
    i = np.lexsort((keys, -s))[k - 1]
    return dict(score=float(s[i]), tie=str(keys[i]))


def apply_budget(s, keys, policy):
    s = np.asarray(s)
    if policy["score"] is None:
        return np.zeros(len(s), bool)
    return (s > policy["score"]) | ((s == policy["score"]) & (keys <= policy["tie"]))


def counts(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    fn, tn = int(y.sum()) - tp, int((~y).sum()) - fp
    return dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=tn, flagged=tp+fp,
                flagged_share=div(tp+fp, len(y)), precision=div(tp, tp+fp),
                recall=div(tp, tp+fn), f1=div(2*tp, 2*tp+fp+fn),
                base_rate=div(tp+fn, len(y)), macro_f1=(div(2*tp, 2*tp+fp+fn)+div(2*tn, 2*tn+fp+fn))/2,
                fpr=div(fp, fp+tn), fnr=div(fn, tp+fn))


class Ranked:
    def __init__(self, y, score, pred=None):
        y, s = np.asarray(y, float), np.asarray(score, float)
        require(y.shape == s.shape and np.isfinite(s).all(), "Invalid ranking input")
        self.y = y
        self.order = np.argsort(-s, kind="stable")
        ordered = s[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(ordered)), len(s)-1] if len(s) else []
        self.pred = np.asarray(pred, bool) if pred is not None else None

    def values(self, w):
        sy = self.y[self.order]
        sw = w[self.order]
        tp = np.cumsum(sy*sw)[self.ends]
        fp = np.cumsum((1-sy)*sw)[self.ends]
        pos, neg = (tp[-1], fp[-1]) if len(tp) else (0, 0)
        ap = auc = np.nan
        if pos and neg:
            dp, dn = np.diff(tp, prepend=0), np.diff(fp, prepend=0)
            ap = np.dot(dp, tp/np.maximum(1, tp+fp))/pos
            auc = np.dot(dn, tp-.5*dp)/(pos*neg)
        out = dict(ap=ap, roc_auc=auc, prevalence=div(pos, pos+neg))
        if self.pred is not None:
            hit = (w*self.y*self.pred).sum()
            flagged = (w*self.pred).sum()
            out.update(f1=div(2*hit, pos+flagged), recall=div(hit, pos),
                       flagged_share=div(flagged, pos+neg), precision=div(hit, flagged))
        return out


def point(y, s):
    return Ranked(y, s).values(np.ones(len(y)))


def clustered(y, groups, systems, contrasts, cfg):
    """Each system is (scores, decisions or None). Contrasts are left minus right."""
    y = np.asarray(y)
    src, mapping = np.unique(np.asarray(groups), return_inverse=True)
    if not len(src):
        return []
    ranks = {name: Ranked(y, *args) for name, args in systems.items()}

    def evaluate(w):
        vals = {k: r.values(w) for k, r in ranks.items()}
        result = {(k, stat): x for k, row in vals.items() for stat, x in row.items()}
        for a, b in contrasts:
            for stat in vals[a].keys() & vals[b].keys():
                result[(a+" minus "+b, stat)] = vals[a][stat] - vals[b][stat]
        for k, row in vals.items():
            result[(k, "ap_lift_over_prevalence")] = row["ap"] - row["prevalence"]
        return result

    obs = evaluate(np.ones(len(y)))
    samples = {k: [] for k in obs}
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(cfg["bootstrap"]):
        w = np.bincount(rng.integers(len(src), size=len(src)), minlength=len(src))[mapping]
        for k, value in evaluate(w).items():
            if np.isfinite(value):
                samples[k].append(value)
    out = []
    for (k, stat), value in obs.items():
        v = samples[k, stat]
        lo, hi = np.quantile(v, [.025, .975]) if v and len(src) >= 2 else (np.nan, np.nan)
        out.append(dict(comparison=k, metric=stat, estimate=value, ci_low=lo, ci_high=hi,
                        valid_draws=len(v), draws=cfg["bootstrap"], n=len(y), sources=len(src)))
    return out


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def quantile_bins(val, target):
    cuts = np.unique(np.quantile(val, [.25, .5, .75]))
    return cuts.tolist(), np.searchsorted(cuts, target, side="left")



def operating_intervals(y, groups, flags, contrasts, cfg):
    """Bootstrap frozen binary actions via source-level sufficient statistics."""
    y = np.asarray(y, dtype=bool)
    sources, g = np.unique(groups, return_inverse=True)
    n = len(sources)
    rng = np.random.default_rng(cfg["seed"])
    draws = np.vstack([np.ones(n), *[np.bincount(rng.integers(n, size=n), minlength=n)
                                      for _ in range(cfg["bootstrap"])]])
    totals = draws @ np.bincount(g, minlength=n)
    positive = draws @ np.bincount(g, weights=y, minlength=n)
    estimates = {}
    for name, f in flags.items():
        flagged = draws @ np.bincount(g, weights=f, minlength=n)
        tp = draws @ np.bincount(g, weights=y & f, minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            estimates[name] = dict(recall=tp/positive, precision=tp/flagged,
                                   flagged_share=flagged/totals, f1=2*tp/(positive+flagged))
    for a, b in contrasts:
        estimates[a+" minus "+b] = {k: v-estimates[b][k] for k, v in estimates[a].items()}
    rows = []
    for name, metrics in estimates.items():
        for metric, v in metrics.items():
            valid = v[1:][np.isfinite(v[1:])]
            interval = np.quantile(valid, [.025, .975]) if len(valid) and n > 1 else (np.nan, np.nan)
            rows.append(dict(comparison=name, metric=metric, estimate=v[0], ci_low=interval[0],
                             ci_high=interval[1], sources=n, n=len(y), draws=cfg["bootstrap"], valid_draws=len(valid)))
    return rows
