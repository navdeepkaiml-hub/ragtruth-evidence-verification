#!/usr/bin/env python
"""Experiment A - MiniLM embedding similarity. Writes results/predictions/similarity_<split>.jsonl (+ .meta.json)."""
import argparse
import time

import _common  # noqa: F401
from src.utils.env import environment_info, hf_revision
from src.utils.io import load_yaml, read_jsonl, write_json, write_jsonl
from src.utils.log import get_logger
from src.utils.seed import set_seed
from src.verification.runner import run_similarity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results/predictions")
    ap.add_argument("--model-config", default="configs/model_config.yaml")
    ap.add_argument("--exp-config", default="configs/experiment_config.yaml")
    ap.add_argument("--backend", choices=["hf", "fake"], default="hf", help="'fake' = lexical test double (smoke tests only)")
    ap.add_argument("--limit-sources", type=int, default=None, help="debug: only the first N sources per split")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    mc, ec = load_yaml(a.model_config)["similarity"], load_yaml(a.exp_config)
    log = get_logger("similarity", log_file="results/logs/run_similarity.log")
    set_seed(ec["seed"])
    sources = {s["source_id"]: s for s in read_jsonl(f"{a.processed_dir}/sources.jsonl")}
    if a.backend == "fake":
        from src.verification.fakes import HashingEncoder
        enc, rev = HashingEncoder(), None
    else:
        from src.verification.similarity import load_encoder
        enc, rev = load_encoder(mc["name"], a.device, mc.get("revision")), hf_revision(mc["name"])
    for split in a.splits:
        claims = [c for c in read_jsonl(f"{a.processed_dir}/claims.jsonl") if c["split"] == split]
        if a.limit_sources:
            keep = sorted({c["source_id"] for c in claims})[:a.limit_sources]
            claims = [c for c in claims if c["source_id"] in set(keep)]
        t0 = time.time()
        preds = run_similarity(enc, sources, claims, k=ec["evidence_selection"]["k"], batch_size=mc["batch_size"], progress=True)
        dt = time.time() - t0
        write_jsonl(f"{a.out_dir}/similarity_{split}.jsonl", preds)
        write_json(f"{a.out_dir}/similarity_{split}.meta.json", {
            "backend": a.backend, "model": mc["name"] if a.backend == "hf" else "fake-hashing-encoder", "hf_revision": rev,
            "k": ec["evidence_selection"]["k"], "n_claims": len(claims), "seconds": round(dt, 1),
            "claims_per_second": round(len(claims) / dt, 1), "env": environment_info()})
        log.info("similarity %s: %d claims in %.1fs", split, len(claims), dt)


if __name__ == "__main__":
    main()
