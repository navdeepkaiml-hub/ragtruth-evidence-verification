#!/usr/bin/env python
"""Draw a seeded, stratified sample of false positives / false negatives for MANUAL error coding.
Output CSVs have empty `error_category` / `notes` columns to be filled by hand using
analysis/error_analysis/taxonomy.md. Nothing is auto-labelled."""
import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401
from src.utils.io import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--out-dir", default="analysis/error_analysis")
    ap.add_argument("--methods", nargs="+", default=["similarity", "nli_unsupported"])
    ap.add_argument("--n-per-cell", type=int, default=15, help="per method x error type x task")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    claims = pd.DataFrame(read_jsonl(f"{a.processed_dir}/claims.jsonl")).set_index("claim_id")
    sources = {s["source_id"]: s for s in read_jsonl(f"{a.processed_dir}/sources.jsonl")}
    sim = {p["claim_id"]: p for p in read_jsonl(f"{a.pred_dir}/similarity_test.jsonl")}
    nli = {p["claim_id"]: p for p in read_jsonl(f"{a.pred_dir}/nli_test.jsonl")}
    for m in a.methods:
        d = pd.read_json(f"{a.pred_dir}/decisions_{m}_test.jsonl", lines=True).set_index("claim_id")
        d = d.join(claims[["response_id", "source_id", "task_type", "model", "text", "label_types", "has_conflict",
                           "has_baseless", "all_implicit_true"]])
        d["error_type"] = None
        d.loc[(d.pred == 1) & (d.y == 0), "error_type"] = "FP"
        d.loc[(d.pred == 0) & (d.y == 1), "error_type"] = "FN"
        err = d[d.error_type.notna()]
        parts = [g.sample(min(len(g), a.n_per_cell), random_state=a.seed) for _, g in err.groupby(["error_type", "task_type"])]
        out = pd.concat(parts).reset_index()
        def top_unit(r):
            units = sources[r.source_id]["units"]
            idx = sim[r.claim_id]["topk_unit_idx"]
            return units[idx[0]]["text"] if idx else ""
        def best_ent_unit(r):
            rows = nli.get(r.claim_id, {}).get("per_unit", [])
            if not rows:
                return ""
            u = max(rows, key=lambda x: x[3])[0]
            return sources[r.source_id]["units"][u]["text"] if u >= 0 else "(concatenated top-k)"
        out["top1_similarity_evidence"] = out.apply(top_unit, axis=1)
        out["best_entailment_evidence"] = out.apply(best_ent_unit, axis=1)
        out["error_category"] = ""
        out["notes"] = ""
        path = f"{a.out_dir}/error_sample_{m}.csv"
        out.to_csv(path, index=False)
        print(m, "->", path, len(out), "rows;", err.error_type.value_counts().to_dict(), "errors in full test set")


if __name__ == "__main__":
    main()
