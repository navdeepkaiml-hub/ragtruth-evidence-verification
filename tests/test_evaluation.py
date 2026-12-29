import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.bootstrap import cluster_bootstrap, percentile_ci
from src.evaluation.metrics import binary_metrics, ece, fpr_at_recall, ranking_metrics, select_threshold_f1
from src.evaluation.selective import (aurc, delta_for_coverage, margin_confidence,
                                      risk_coverage_curve, selective_report)
from src.verification.fakes import HashingEncoder, lexical_nli_probs
from src.verification.runner import run_nli, run_similarity


def test_binary_metrics_known_values():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["f1"] == 0.5 and m["macro_f1"] == 0.5 and m["fpr"] == 0.5 and m["fnr"] == 0.5


def test_threshold_selection_on_separable_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t, f1 = select_threshold_f1(y, s)
    assert f1 == 1.0 and 0.3 < t <= 0.7
    assert ranking_metrics(y, s) == {"pr_auc": 1.0, "roc_auc": 1.0}


def test_single_class_ranking_is_nan_not_crash():
    r = ranking_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(r["pr_auc"]) and np.isnan(r["roc_auc"])


def test_ece_perfectly_calibrated_is_small_and_overconfident_is_large():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert ece(y, p) < 0.02
    assert ece(y, np.where(p > 0.5, 1.0, 0.0)) > 0.1


def test_selective_prediction_coverage_and_risk():
    rng = np.random.default_rng(1)
    n = 5000
    y = rng.integers(0, 2, n)
    score = np.where(y == 1, rng.normal(0.7, 0.2, n), rng.normal(0.3, 0.2, n))
    tau = 0.5
    pred = (score >= tau).astype(int)
    conf = margin_confidence(score, tau)
    d = delta_for_coverage(conf, 0.5)
    rep = selective_report(y, pred, conf, d)
    assert abs(rep["coverage"] - 0.5) < 0.01
    full = selective_report(y, pred, conf, -np.inf)
    assert full["coverage"] == 1.0 and rep["selective_risk"] < full["selective_risk"]   # abstaining on the uncertain half lowers risk
    cov, risk = risk_coverage_curve(y, pred, conf)
    assert cov[-1] == 1.0 and risk[0] <= risk[-1] and 0 <= aurc(risk) <= 1


def test_cluster_bootstrap_is_deterministic_and_covers_estimate():
    rng = np.random.default_rng(2)
    clusters = np.repeat(np.arange(200), 5)
    vals = rng.normal(1.0, 1.0, 1000) + np.repeat(rng.normal(0, 0.5, 200), 5)
    f = {"mean": lambda idx: vals[idx].mean()}
    a, b = cluster_bootstrap(clusters, f, 200, 5)["mean"], cluster_bootstrap(clusters, f, 200, 5)["mean"]
    assert np.array_equal(a, b)
    lo, hi = percentile_ci(a)
    assert lo < vals.mean() < hi


def _toy():
    sources = {"s1": {"units": [{"text": "The cafe opens at 8 am every Monday."}, {"text": "It serves coffee and tea."},
                                {"text": "Parking is free on Sundays."}]}}
    claims = [{"claim_id": "r#0", "source_id": "s1", "text": "The cafe opens at 8 am on Monday."},
              {"claim_id": "r#1", "source_id": "s1", "text": "Quantum entanglement fuels the espresso machine."}]
    return sources, claims


def test_runner_similarity_and_nli_on_toy_example():
    sources, claims = _toy()
    sim = run_similarity(HashingEncoder(), sources, claims, k=2)
    assert sim[0]["topk_unit_idx"][0] == 0 and sim[0]["s_sim"] < sim[1]["s_sim"]
    assert len(sim[0]["topk_unit_idx"]) == 2
    nli = run_nli(lexical_nli_probs, sources, claims, sim, k=2)
    assert nli[0]["s_unsup"] < nli[1]["s_unsup"]
    assert len(nli[0]["per_unit"]) == 2 and abs(sum(nli[0]["per_unit"][0][1:]) - 1) < 1e-3
    nli_c = run_nli(lexical_nli_probs, sources, claims, sim, k=2, aggregation="concat")
    assert len(nli_c) == 2 and len(nli_c[0]["per_unit"]) == 1 and nli_c[0]["per_unit"][0][0] == -1


def test_fpr_at_recall_known_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.1, 0.05])   # to reach recall 1.0 one must accept the 0.6 and 0.3 negatives
    r = fpr_at_recall(y, s, (0.5, 0.75, 1.0))
    assert r["0.5"] == 0.0 and r["0.75"] == 0.0 and abs(r["1.0"] - 0.5) < 1e-9
    assert np.isnan(fpr_at_recall([0, 0], [0.1, 0.2])["0.8"])
