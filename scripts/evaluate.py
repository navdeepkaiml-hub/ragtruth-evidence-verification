#!/usr/bin/env python
"""Evaluate saved predictions: thresholds/abstention/calibration from VALIDATION, metrics on TEST,
cluster-bootstrap CIs over source_id. Writes results/metrics/*.json, results/tables/*.csv|md and decisions."""
import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401
from src.evaluation.run import decisions_frame, evaluate_methods
from src.evaluation.selective import delta_for_coverage, margin_confidence
from src.utils.io import load_yaml, read_json, read_jsonl, write_json
from src.utils.log import get_logger

METHODS = {"similarity": ("similarity", "s_sim"), "nli_unsupported": ("nli", "s_unsup"), "nli_contradiction": ("nli", "s_con")}


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--exp-config", default="configs/experiment_config.yaml")
    ap.add_argument("--nli-tag", default="nli")
    ap.add_argument("--B", type=int, default=None, help="bootstrap replicates (default from config)")
    ap.add_argument("--allow-fake", action="store_true", help="permit predictions produced by the fake test backend")
    a = ap.parse_args()
    cfg = load_yaml(a.exp_config)
    for d in ("metrics", "tables", "logs", "figures"):
        Path(a.out_dir, d).mkdir(parents=True, exist_ok=True)
    log = get_logger("evaluate", log_file=f"{a.out_dir}/logs/evaluate.log")
    metas = [read_json(f"{a.pred_dir}/{s}_{sp}.meta.json") for s in ("similarity", a.nli_tag) for sp in ("val", "test")]
    fake = any(m["backend"] == "fake" for m in metas)
    if fake and not a.allow_fake:
        raise SystemExit("predictions were made with the FAKE test backend; refusing to evaluate (use --allow-fake for smoke tests)")
    claims = pd.DataFrame(read_jsonl(f"{a.processed_dir}/claims.jsonl"))
    claims = claims[claims.split.isin(["val", "test"])]
    responses = pd.DataFrame(read_jsonl(f"{a.processed_dir}/responses.jsonl"))
    scores = {}
    for name, (stem, col) in METHODS.items():
        tag = a.nli_tag if stem == "nli" else stem
        df = pd.concat([pd.DataFrame(read_jsonl(f"{a.pred_dir}/{tag}_{sp}.jsonl")) for sp in ("val", "test")])
        scores[name] = df.set_index("claim_id")[col]
    have = set.intersection(*[set(s.index) for s in scores.values()])
    claims = claims[claims.claim_id.isin(have)]
    log.info("evaluating %d claims (%s), fake_backend=%s", len(claims), claims.split.value_counts().to_dict(), fake)
    res = evaluate_methods(claims, responses, scores, cfg, B=a.B)
    res["provenance"] = {"fake_backend": fake, "prediction_meta": metas}
    out = a.out_dir
    write_json(f"{out}/metrics/summary.json", res)

    rows, abl_rows, resp_rows = [], [], []
    paired = res["paired"].get("nli_unsupported_vs_similarity", {})
    for m, r in res["methods"].items():
        c = r["claim_level"]
        rows.append({"method": m, "threshold": r["threshold"], **{k: c[k] for k in ("precision", "recall", "f1", "macro_f1", "fpr", "fnr", "pr_auc", "roc_auc", "base_rate", "tp", "fp", "fn", "tn")},
                     **{f"fpr@recall{k}": v for k, v in c["fpr_at_recall"].items()}})
        resp_rows.append({"method": m, "threshold": r["response_level"]["threshold"], **{k: r["response_level"][k] for k in ("precision", "recall", "f1", "macro_f1", "fpr", "fnr", "pr_auc", "roc_auc", "base_rate")},
                          **{f"fpr@recall{k}": v for k, v in r["response_level"]["fpr_at_recall"].items()}})
        for cov, v in r["abstention"].items():
            if cov in ("aurc", "error_rate_full_coverage", "curve"):
                continue
            abl_rows.append({"method": m, "target_coverage": float(cov), **{k: v[k] for k in ("coverage", "selective_risk", "precision", "recall", "f1", "pos_abstained_frac", "neg_abstained_frac")}})
    t = pd.DataFrame(rows)
    t.to_csv(f"{out}/tables/claim_level.csv", index=False)
    pd.DataFrame(resp_rows).to_csv(f"{out}/tables/response_level.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(f"{out}/tables/abstention.csv", index=False)
    for key, fname in (("by_task", "by_task"), ("by_generator", "by_generator"), ("by_label_type", "by_label_type")):
        flat = [{"method": m, "group": g, **v} for m, r in res["methods"].items() for g, v in r[key].items()]
        pd.DataFrame(flat).to_csv(f"{out}/tables/{fname}.csv", index=False)
    pr = [{"level": lvl, "metric": k, **{kk: str(vv) for kk, vv in v.items()}} for lvl, d in paired.items() if isinstance(d, dict) for k, v in d.items()]
    pd.DataFrame(pr).to_csv(f"{out}/tables/paired_differences.csv", index=False)
    with open(f"{out}/tables/claim_level.md", "w", encoding="utf-8") as f:
        f.write(_md(t) + "\n")
    # per-claim decisions on test (so every number is traceable to saved predictions)
    for m, r in res["methods"].items():
        s = scores[m]
        test = claims[claims.split == "test"]
        test = test.assign(score=s.loc[test.claim_id].values)
        val = claims[claims.split == "val"]
        val = val.assign(score=s.loc[val.claim_id].values)
        delta = delta_for_coverage(margin_confidence(val.score.values, r["threshold"]), 0.8)
        decisions_frame(test, r["threshold"], delta).to_json(f"{a.pred_dir}/decisions_{m}_test.jsonl", orient="records", lines=True)
    log.info("saved metrics and tables under %s/", out)


if __name__ == "__main__":
    main()
