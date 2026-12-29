import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from common.data import align
from common.models import BLOCKS, folds
from common.stats import Ranked, apply_budget, budget_fit, clustered, f1_threshold, holm, point, ties

lex = importlib.import_module("01_lexical_baselines")
response = importlib.import_module("03_response_length_baselines")
label = importlib.import_module("05_label_type_analysis")


class Methods(unittest.TestCase):
    def test_weighted_ties_match_sklearn(self):
        y, s, w = np.array([1, 0, 0, 1, 1]), np.array([.9, .9, .2, .4, .8]), np.array([3, 2, 1, 0, 2])
        r = Ranked(y, s).values(w)
        self.assertAlmostEqual(r["ap"], average_precision_score(y, s, sample_weight=w))
        self.assertAlmostEqual(r["roc_auc"], roc_auc_score(y, s, sample_weight=w))

    def test_single_class(self):
        self.assertTrue(np.isnan(point([1, 1], [1, 0])["ap"]))
        with self.assertRaises(ValueError):
            f1_threshold([0, 0], [1, 2])

    def test_budget_ties_and_drift(self):
        s = np.ones(20)
        k = ties(list("abcdefghijklmnopqrst"), 42)
        cut = budget_fit(s, k, .1)
        chosen = apply_budget(s, k, cut)
        self.assertEqual(chosen.sum(), 2)
        np.testing.assert_array_equal(chosen[::-1], apply_budget(s[::-1], k[::-1], cut))
        self.assertEqual(apply_budget(s+1, k, cut).sum(), 20)
        self.assertFalse(apply_budget([1], k[:1], budget_fit([1], k[:1], .1)).any())

    def test_holm(self):
        np.testing.assert_allclose(holm([.03, .008, 1.]), [.06, .024, 1.])

    def test_cluster_pairing(self):
        y, s, g = [0, 1, 1, 0, 1, 0], [.1, .8, .9, .3, .2, .0], [1, 1, 2, 2, 3, 3]
        opts = {"a": (s, None), "b": (s, None)}
        rows = clustered(y, g, opts, [("a", "b")], dict(seed=42, bootstrap=25))
        r = next(r for r in rows if r["comparison"] == "a minus b" and r["metric"] == "ap")
        self.assertEqual((r["ci_low"], r["ci_high"], r["valid_draws"]), (0, 0, 25))

    def test_bootstrap_draws_whole_sources_with_multiplicity(self):
        y = np.array([0, 0, 0, 1, 1, 0])
        s = np.array([.9, .2, .3, .1, .8, .6])
        g = np.array([0, 0, 0, 1, 1, 2])
        rng = np.random.default_rng(42)
        values = []
        for _ in range(35):
            ix = np.concatenate([np.flatnonzero(g == j) for j in rng.integers(3, size=3)])
            if len(np.unique(y[ix])) == 2:
                values.append(average_precision_score(y[ix], s[ix]))
        rows = clustered(y, g, {"a": (s, None)}, [], dict(seed=42, bootstrap=35))
        r = next(r for r in rows if r["metric"] == "ap")
        np.testing.assert_allclose([r["ci_low"], r["ci_high"]], np.quantile(values, [.025, .975]))
        self.assertEqual(r["valid_draws"], len(values))

    def test_feature_allowlist_and_source_folds(self):
        for cols in BLOCKS.values():
            self.assertFalse(set(cols) & {"claim_id", "source_id", "response_id", "y", "text", "n_spans"})
        d = pd.DataFrame({"source_id": np.repeat(np.arange(10), 2), "y": [0, 1]*10})
        for tr, te in folds(d, {"folds": 5}):
            self.assertTrue(set(d.source_id.iloc[tr]).isdisjoint(d.source_id.iloc[te]))

    def test_join_rejects_missing_and_duplicate(self):
        with self.assertRaises(ValueError):
            align(pd.DataFrame(index=["a", "a"]), pd.Index(["a", "b"]), "fixture")
        with self.assertRaises(ValueError):
            align(pd.DataFrame(index=["a", "c"]), pd.Index(["a", "b"]), "fixture")

    def test_lexical_empty_special_and_topk(self):
        src = lex.Source([{"text": "Maya paid 300 euros"}, {"text": "winter lake"}])
        self.assertEqual(src.score("the", [0]), [0]*4)
        l1, l2, l3, l4 = src.score("Maya winter 450", [0])
        np.testing.assert_allclose([l1, l2, l3, l4], [1/3, 2/3, 1/3, .5])

    def test_rounded_ties_retrieval_order(self):
        v = label.derived([[9, .1, .4, .5], [3, .3, .2, .5]])
        np.testing.assert_allclose(v[:3], [.1, .1, -.2])
        self.assertEqual(v[3], "entailed")

    def test_stable_noisy_or(self):
        self.assertAlmostEqual(response.noisy_or([.5, .25]), .625)
        self.assertEqual(response.noisy_or([1., 0]), 1.)
        self.assertAlmostEqual(response.noisy_or([1e-16]*2), 2e-16, places=29)

