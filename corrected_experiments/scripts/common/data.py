import numpy as np
import pandas as pd

from .io_utils import METHODS, lines, read, require


def indexed(path, key):
    df = pd.DataFrame(lines(path)).set_index(key, drop=False, verify_integrity=True)
    require(df.index.notna().all(), f"Missing {key} in {path}")
    return df


def align(frame, ids, name):
    require(frame.index.is_unique and ids.is_unique and
            len(ids.difference(frame.index)) == len(frame.index.difference(ids)) == 0,
            f"{name}: IDs or cardinality differ")
    return frame.loc[ids]


class Dataset:
    def __init__(self, root):
        self.root = root
        base = root / "data/processed"
        self.c = indexed(base / "claims.jsonl", "claim_id")
        self.r = indexed(base / "responses.jsonl", "response_id")
        self.s = indexed(base / "sources.jsonl", "source_id")
        for df, key in [(self.c, "y"), (self.r, "y_resp")]:
            require(df[key].isin([0, 1]).all(), f"Invalid {key}")
        require(set(self.s.split) == {"train", "val", "test"}, "Unexpected split names")
        for df in [self.r, self.c]:
            src = self.s.loc[df.source_id]
            for col in ["split", "task_type"]:
                require(np.array_equal(df[col], src[col]), f"Source mismatch: {col}")
        parent = self.r.loc[self.c.response_id]
        for col in ["split", "task_type", "model", "source_id"]:
            require(np.array_equal(self.c[col], parent[col]), f"Claim/response mismatch: {col}")
        counts = self.c.response_id.value_counts().reindex(self.r.index, fill_value=0)
        require(np.array_equal(counts, self.r.n_claims), "Response claim count mismatch")
        self.summary = read(root / "results/metrics/summary.json")["methods"]

    def scored(self, split):
        c = self.c.loc[self.c.split == split].copy()
        for name in ["similarity", "nli"]:
            path = self.root / "results/predictions" / f"{name}_{split}.jsonl"
            p = align(indexed(path, "claim_id"), c.index, name)
            require(np.array_equal(c.source_id, p.source_id), f"Source mismatch in {path}")
            c = c.join(p.drop(columns=["claim_id", "source_id"]))
        for k in METHODS.values():
            require(np.isfinite(c[k]).all(), f"Nonfinite {k}")
        for row in c.itertuples():
            ids = row.topk_unit_idx
            n = self.s.at[row.source_id, "n_units"]
            require(len(ids) == len(set(ids)) == min(5, n) and all(0 <= i < n for i in ids)
                    and ids == [u[0] for u in row.per_unit] and len(ids) > 0, "Retrieval mismatch")
            p = np.asarray(row.per_unit)[:, 1:]
            require(p.shape[1] == 3 and np.all((p >= 0) & (p <= 1))
                    and np.allclose(p.sum(axis=1), 1, atol=2e-5, rtol=0), "Invalid per-unit probabilities")
        return c

