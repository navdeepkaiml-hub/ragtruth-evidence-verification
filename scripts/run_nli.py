#!/usr/bin/env python
"""Experiment B - BART-large-MNLI evidence verification on the SAME top-k evidence as Experiment A.
Requires results/predictions/similarity_<split>.jsonl (run run_similarity.py first)."""
import argparse
import time

import _common  # noqa: F401
from src.utils.env import environment_info, hf_revision
from src.utils.io import load_yaml, read_jsonl, write_json, write_jsonl
from src.utils.log import get_logger
from src.utils.seed import set_seed
from src.verification.runner import run_nli


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--model-config", default="configs/model_config.yaml")
    ap.add_argument("--exp-config", default="configs/experiment_config.yaml")
    ap.add_argument("--backend", choices=["hf", "fake"], default="hf")
    ap.add_argument("--aggregation", choices=["max", "concat"], default=None)
    ap.add_argument("--tag", default="nli", help="output file stem, e.g. nli_concat for an ablation")
    ap.add_argument("--limit-sources", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    mc, ec = load_yaml(a.model_config)["nli"], load_yaml(a.exp_config)
    agg = a.aggregation or ec["nli"]["aggregation"]
    log = get_logger("nli", log_file="results/logs/run_nli.log")
    set_seed(ec["seed"])
    sources = {s["source_id"]: s for s in read_jsonl(f"{a.processed_dir}/sources.jsonl")}
    if a.backend == "fake":
        from src.verification.fakes import lexical_nli_probs
        probs_fn, rev, dev = lexical_nli_probs, None, "cpu"
    else:
        from src.verification.nli import load_nli, make_probs_fn
        model, tok, dev = load_nli(mc["name"], a.device, mc.get("revision"))
        probs_fn, rev = make_probs_fn(model, tok, dev, mc["batch_size"], mc["max_length"], mc["fp16"]), hf_revision(mc["name"])
    for split in a.splits:
        sim = list(read_jsonl(f"{a.pred_dir}/similarity_{split}.jsonl"))
        ids = {p["claim_id"] for p in sim}
        claims = [c for c in read_jsonl(f"{a.processed_dir}/claims.jsonl") if c["claim_id"] in ids]
        t0 = time.time()
        preds = run_nli(probs_fn, sources, claims, sim, k=ec["evidence_selection"]["k"], aggregation=agg)
        dt = time.time() - t0
        write_jsonl(f"{a.pred_dir}/{a.tag}_{split}.jsonl", preds)
        write_json(f"{a.pred_dir}/{a.tag}_{split}.meta.json", {
            "backend": a.backend, "model": mc["name"] if a.backend == "hf" else "fake-lexical-nli", "hf_revision": rev,
            "aggregation": agg, "k": ec["evidence_selection"]["k"], "device": dev, "max_length": mc["max_length"],
            "n_claims": len(claims), "seconds": round(dt, 1), "env": environment_info()})
        log.info("nli %s: %d claims in %.1fs", split, len(claims), dt)


if __name__ == "__main__":
    main()
