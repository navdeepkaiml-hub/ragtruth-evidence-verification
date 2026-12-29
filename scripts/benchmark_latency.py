#!/usr/bin/env python
"""Latency / throughput / memory benchmark for both systems on the SAME hardware in the SAME process.
Reports: cold single-claim latency (evidence encoded per claim), warm single-claim latency (evidence
pre-encoded), batched throughput, parameter counts, peak GPU memory, and the hardware/software environment.
NLI numbers include the MiniLM retrieval step because that is how the NLI system is actually run here."""
import argparse
import random
import time

import numpy as np

import _common  # noqa: F401
from src.utils.env import environment_info
from src.utils.io import load_yaml, read_jsonl, write_json
from src.verification.runner import run_nli, run_similarity
from src.verification.similarity import topk_cosine

KW = dict(convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)), "std_ms": float(a.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--model-config", default="configs/model_config.yaml")
    ap.add_argument("--exp-config", default="configs/experiment_config.yaml")
    ap.add_argument("--backend", choices=["hf", "fake"], default="hf")
    ap.add_argument("--out", default="results/metrics/latency.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    mc, ec = load_yaml(a.model_config), load_yaml(a.exp_config)
    lc, k = ec["latency"], ec["evidence_selection"]["k"]
    try:
        import torch
    except ImportError:
        torch = None
    cuda = bool(torch is not None and torch.cuda.is_available())
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)

    sources = {s["source_id"]: s for s in read_jsonl(f"{a.processed_dir}/sources.jsonl")}
    test = [c for c in read_jsonl(f"{a.processed_dir}/claims.jsonl") if c["split"] == "test"]
    claims = random.Random(ec["seed"]).sample(test, lc["n_claims"])
    params = {}
    if a.backend == "fake":
        from src.verification.fakes import HashingEncoder, lexical_nli_probs
        enc, probs = HashingEncoder(), lexical_nli_probs
    else:
        from src.verification.nli import load_nli, make_probs_fn
        from src.verification.similarity import load_encoder
        enc = load_encoder(mc["similarity"]["name"], a.device, mc["similarity"].get("revision"))
        model, tok, dev = load_nli(mc["nli"]["name"], a.device, mc["nli"].get("revision"))
        probs = make_probs_fn(model, tok, dev, mc["nli"]["batch_size"], mc["nli"]["max_length"], mc["nli"]["fp16"], progress=False)
        params = {"minilm": sum(p.numel() for p in enc[0].auto_model.parameters()),
                  "bart_large_mnli": sum(p.numel() for p in model.parameters())}

    unit_cache = {}
    for sid in {c["source_id"] for c in claims}:
        unit_cache[sid] = enc.encode([u["text"] for u in sources[sid]["units"]], **KW)

    def sim_cold(c):
        U = enc.encode([u["text"] for u in sources[c["source_id"]]["units"]], **KW)
        return topk_cosine(enc.encode([c["text"]], **KW), U, k)

    def sim_warm(c):
        return topk_cosine(enc.encode([c["text"]], **KW), unit_cache[c["source_id"]], k)

    def nli_from(c, idx):
        units = sources[c["source_id"]]["units"]
        return probs([units[i]["text"] for i in idx[0]], [c["text"]] * len(idx[0]))

    def nli_cold(c):
        idx, _ = sim_cold(c)
        return nli_from(c, idx)

    def nli_warm(c):
        idx, _ = sim_warm(c)
        return nli_from(c, idx)

    paths = {"similarity_cold_single_claim": sim_cold, "similarity_warm_single_claim": sim_warm,
             "nli_cold_single_claim_incl_retrieval": nli_cold, "nli_warm_single_claim_incl_retrieval": nli_warm}
    out = {"backend": a.backend, "n_claims": len(claims), "repeats": lc["repeats"], "warmup": lc["warmup"], "k": k,
           "params": params, "latency": {}, "throughput": {}, "peak_gpu_mem_mb": {}, "env": environment_info()}
    for name, fn in paths.items():
        for c in claims[:lc["warmup"]]:
            fn(c)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        ms = []
        for _ in range(lc["repeats"]):
            for c in claims:
                sync(); t = time.perf_counter(); fn(c); sync()
                ms.append((time.perf_counter() - t) * 1000)
        out["latency"][name] = stats(ms)
        if cuda:
            out["peak_gpu_mem_mb"][name] = torch.cuda.max_memory_allocated() / 2 ** 20

    flat = [{**c, "split": "test"} for c in claims]
    for name, fn in {"similarity_batched": lambda: run_similarity(enc, sources, flat, k=k, batch_size=mc["similarity"]["batch_size"]),
                     "similarity_plus_nli_batched": lambda: run_nli(probs, sources, flat, run_similarity(enc, sources, flat, k=k, batch_size=mc["similarity"]["batch_size"]), k=k)}.items():
        fn()                                                   # warm-up pass
        rates = []
        for _ in range(lc["repeats"]):
            sync(); t = time.perf_counter(); fn(); sync()
            rates.append(len(flat) / (time.perf_counter() - t))
        out["throughput"][name] = {"claims_per_second_mean": float(np.mean(rates)), "std": float(np.std(rates))}
    write_json(a.out, out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
