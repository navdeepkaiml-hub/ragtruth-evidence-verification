"""Lexical coverage without inference. Reuse original units and retrieval membership."""
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common.data import Dataset
from common.evaluate import evaluate, figure
from common.io_utils import METHODS, STAGES, main, write
from common.stats import quantile_bins

WORD = re.compile(r"[A-Za-z0-9]{3,}")
NAMES = ["L1_all", "L2_minilm", "L3_bm25", "L4_number_capital"]


def tokens(text, special=False):
    return [t.lower() for t in WORD.findall(text) if t.lower() not in ENGLISH_STOP_WORDS
            and (not special or t[0].isupper() or any(c.isdigit() for c in t))]


class Source:
    def __init__(self, units):
        words = [tokens(u["text"]) for u in units]
        self.docs = [set(w) for w in words]
        self.all = set().union(*self.docs)
        lengths = np.array([len(w) for w in words])
        n = len(words)
        norm = 1.5 * (.25 + .75*lengths/max(lengths.mean(), 1e-12))
        df = Counter(t for doc in self.docs for t in doc)
        self.weights = defaultdict(lambda: np.zeros(n))
        for i, w in enumerate(words):
            for t, tf in Counter(w).items():
                idf = np.log1p((n-df[t]+.5)/(df[t]+.5))
                self.weights[t][i] = idf*tf*2.5/(tf+norm[i])

    def score(self, claim, top):
        query = set(tokens(claim))
        rank = np.zeros(len(self.docs))
        for term in sorted(query.intersection(self.weights)):
            rank += self.weights[term]
        bm25 = np.argsort(-rank, kind="stable")[:5]
        def risk(q, evidence):
            return 1-len(q & evidence)/len(q) if q else 0.
        return [risk(query, self.all), risk(query, set().union(*(self.docs[i] for i in top))),
                risk(query, set().union(*(self.docs[i] for i in bm25))), risk(set(tokens(claim, True)), self.all)]


def experiment(run):
    ds = Dataset(run.root)
    frames = []
    for split in ["val", "test"]:
        df = ds.scored(split)
        cache = {}
        rows = []
        for r in df.itertuples():
            if r.source_id not in cache:
                cache[r.source_id] = Source(ds.s.at[r.source_id, "units"])
            rows.append(cache[r.source_id].score(r.text, r.topk_unit_idx))
        df[NAMES] = rows
        df["length"] = df.text.str.split().str.len()
        frames.append(df)
    v, t = frames
    cuts, t["length_bin"] = quantile_bins(v.length, t.length)
    write(run.out/"length_cuts.json", cuts)
    thresholds = {field: ds.summary[name]["threshold"] for name, field in METHODS.items()}
    names = NAMES + list(thresholds)
    contrasts = [(m, n) for m in ["s_sim", "s_unsup"] for n in NAMES]
    evaluate(run, v, t, names, contrasts, thresholds, strata=["task_type", "length_bin"])
    figure(run, ["L1_all", "s_sim", "s_unsup"], "pr_roc_lexical.png")


if __name__ == "__main__":
    main(STAGES[1], experiment)

