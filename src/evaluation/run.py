"""Evaluation of scored detectors. All thresholds/deltas/calibrators are fit on VALIDATION claims
and applied unchanged to TEST claims. Scores: higher = more likely hallucinated/unsupported."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation.bootstrap import cluster_bootstrap, percentile_ci
from src.evaluation.metrics import NAN, binary_metrics, ece, fpr_at_recall, ranking_metrics, select_threshold_f1
from src.evaluation.selective import (aurc, delta_for_coverage, margin_confidence,
                                      risk_coverage_curve, selective_report)

TYPE_GROUPS = {
    "conflict_only": lambda d: (d.has_conflict == 1) & (d.has_baseless == 0),
    "baseless_only": lambda d: (d.has_baseless == 1) & (d.has_conflict == 0),
    "conflict_and_baseless": lambda d: (d.has_conflict == 1) & (d.has_baseless == 1),
    "all_spans_implicit_true": lambda d: d.all_implicit_true == 1,     # correct but not in the context
    "has_non_implicit_span": lambda d: (d.y == 1) & (d.all_implicit_true == 0),
}  # groups overlap (a baseless_only claim can also be all_spans_implicit_true) - documented in the report


def _subgroups(df, col, tau, min_pos):
    rows = {}
    for v, g in df.groupby(col):
        m = binary_metrics(g.y.values, (g.score.values >= tau).astype(int))
        rows[str(v)] = {"n": int(len(g)), "n_pos": int(g.y.sum()), "interpretable": bool(g.y.sum() >= min_pos),
                        **{k: m[k] for k in ("precision", "recall", "f1", "fpr", "base_rate")},
                        **ranking_metrics(g.y.values, g.score.values)}
    return rows


def _by_type(test, tau, min_pos=100):
    neg = test[test.y == 0]
    rows = {"clean_negatives": {"n": int(len(neg)), "mean_score": float(neg.score.mean())}}
    for name, sel in TYPE_GROUPS.items():
        pos = test[sel(test).values & (test.y == 1).values]
        if len(pos) == 0:
            rows[name] = {"n_pos": 0}
            continue
        both = pd.concat([pos, neg])
        rows[name] = {"n_pos": int(len(pos)), "interpretable": bool(len(pos) >= min_pos), "recall_at_threshold": float((pos.score >= tau).mean()),
                      "mean_score": float(pos.score.mean()),
                      "roc_auc_vs_clean": float(roc_auc_score(both.y.values, both.score.values))}
    return rows


def _fns(y, s, tau):
    pred = (s >= tau).astype(int)
    return {
        "pr_auc": lambda i: average_precision_score(y[i], s[i]) if y[i].min() != y[i].max() else NAN,
        "roc_auc": lambda i: roc_auc_score(y[i], s[i]) if y[i].min() != y[i].max() else NAN,
        "f1": lambda i: binary_metrics(y[i], pred[i])["f1"],
        "precision": lambda i: binary_metrics(y[i], pred[i])["precision"],
        "recall": lambda i: binary_metrics(y[i], pred[i])["recall"],
    }


def _paired(y, sa, sb, ta, tb, clusters, B, seed, level, name_a, name_b):
    fa, fb = _fns(y, sa, ta), _fns(y, sb, tb)
    fns = {**{f"A_{k}": v for k, v in fa.items()}, **{f"B_{k}": v for k, v in fb.items()}}
    d = cluster_bootstrap(clusters, fns, B, seed)
    out = {}
    for k in fa:
        diff = d[f"A_{k}"] - d[f"B_{k}"]
        lo, hi = percentile_ci(diff, level)
        out[k] = {"A": name_a, "B": name_b,
                  "A_ci": percentile_ci(d[f"A_{k}"], level), "B_ci": percentile_ci(d[f"B_{k}"], level),
                  "diff_mean": float(np.nanmean(diff)), "diff_ci": (lo, hi), "ci_excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def evaluate_methods(claims: pd.DataFrame, responses: pd.DataFrame, scores: dict, cfg: dict,
                     pairs=(("nli_unsupported", "similarity"),), B=None) -> dict:
    """claims: val+test claims; responses: response table with y_resp; scores: name -> Series(claim_id -> score)."""
    B = cfg["bootstrap"]["B"] if B is None else B
    seed, level = cfg["bootstrap"]["seed"], cfg["bootstrap"]["ci"]
    min_pos = cfg["subgroups"]["min_positives"]
    res = {"methods": {}, "paired": {}, "config": cfg}
    val_all, test_all = claims[claims.split == "val"], claims[claims.split == "test"]
    prep = {}
    for m, s in scores.items():
        val, test = val_all.assign(score=s.loc[val_all.claim_id].values), test_all.assign(score=s.loc[test_all.claim_id].values)
        tau, f1v = select_threshold_f1(val.y.values, val.score.values)
        pred = (test.score.values >= tau).astype(int)
        r = {"threshold": tau, "val_f1_at_threshold": f1v, "n_val_claims": len(val), "n_test_claims": len(test)}
        r["claim_level"] = {**binary_metrics(test.y.values, pred), **ranking_metrics(test.y.values, test.score.values),
                            "fpr_at_recall": fpr_at_recall(test.y.values, test.score.values)}
        r["by_task"] = _subgroups(test, "task_type", tau, min_pos)
        r["by_generator"] = _subgroups(test, "model", tau, min_pos)
        r["by_label_type"] = _by_type(test, tau, min_pos)
        # response level: score = max claim score; its own threshold, again from validation
        resp_ids = responses.set_index("response_id")
        rv = val.groupby("response_id").score.max().to_frame().join(resp_ids[["y_resp", "source_id"]])
        rt = test.groupby("response_id").score.max().to_frame().join(resp_ids[["y_resp", "source_id", "task_type"]])
        tau_r, f1_rv = select_threshold_f1(rv.y_resp.values, rv.score.values)
        pr = (rt.score.values >= tau_r).astype(int)
        r["response_level"] = {"threshold": tau_r, "val_f1_at_threshold": f1_rv,
                               **binary_metrics(rt.y_resp.values, pr), **ranking_metrics(rt.y_resp.values, rt.score.values),
                               "fpr_at_recall": fpr_at_recall(rt.y_resp.values, rt.score.values)}
        # abstention on claims
        conf_v, conf_t = margin_confidence(val.score.values, tau), margin_confidence(test.score.values, tau)
        ab = {}
        for c in cfg["abstention"]["coverage_targets"]:
            d = delta_for_coverage(conf_v, c)
            ab[str(c)] = {"delta": None if np.isinf(d) else d, **selective_report(test.y.values, pred, conf_t, d)}
        cov, risk = risk_coverage_curve(test.y.values, pred, conf_t)
        keep = np.unique(np.linspace(0, len(cov) - 1, min(200, len(cov))).astype(int))
        ab["aurc"] = aurc(risk)
        ab["error_rate_full_coverage"] = float(risk[-1])
        ab["curve"] = {"coverage": cov[keep].tolist(), "risk": risk[keep].tolist()}
        r["abstention"] = ab
        # calibration (isotonic fitted on validation) -> ECE / Brier on test
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(val.score.values, val.y.values)
        pt = iso.predict(test.score.values)
        r["calibration"] = {"ece_10bin": ece(test.y.values, pt), "brier": float(np.mean((pt - test.y.values) ** 2))}
        res["methods"][m] = r
        prep[m] = (test, rt, tau, tau_r)
    for a, b in pairs:
        if a not in prep or b not in prep:
            continue
        (ta_df, ra_df, tau_a, tau_ra), (tb_df, rb_df, tau_b, tau_rb) = prep[a], prep[b]
        res["paired"][f"{a}_vs_{b}"] = {
            "claim_level": _paired(ta_df.y.values, ta_df.score.values, tb_df.score.values, tau_a, tau_b,
                                   ta_df.source_id.values, B, seed, level, a, b),
            "response_level": _paired(ra_df.y_resp.values, ra_df.score.values, rb_df.loc[ra_df.index].score.values,
                                      tau_ra, tau_rb, ra_df.source_id.values, B, seed, level, a, b),
            "B": B}
    return res


def decisions_frame(test: pd.DataFrame, tau: float, delta: float) -> pd.DataFrame:
    conf = margin_confidence(test.score.values, tau)
    return pd.DataFrame({"claim_id": test.claim_id.values, "score": test.score.values,
                         "pred": (test.score.values >= tau).astype(int), "confidence": conf,
                         "abstain_at_delta": (conf < delta).astype(int), "y": test.y.values})
