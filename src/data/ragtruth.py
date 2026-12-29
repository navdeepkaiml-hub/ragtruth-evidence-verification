"""Loading and validating the official RAGTruth files.

Official repo: https://github.com/ParticleMedia/RAGTruth  (MIT licence)
Files: dataset/response.jsonl (one row per LLM response) and dataset/source_info.jsonl
(one row per prompt/source; six responses - one per generator - share a source_id).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.utils.io import read_jsonl

REQUIRED_RESPONSE_KEYS = {"id", "source_id", "model", "temperature", "labels", "split", "quality", "response"}
REQUIRED_SOURCE_KEYS = {"source_id", "task_type", "source", "source_info", "prompt"}


def load_ragtruth(raw_dir):
    raw_dir = Path(raw_dir)
    ds = raw_dir / "dataset" if (raw_dir / "dataset").exists() else raw_dir
    responses = list(read_jsonl(ds / "response.jsonl"))
    sources = {s["source_id"]: s for s in read_jsonl(ds / "source_info.jsonl")}
    return responses, sources


def validate(responses, sources) -> dict:
    """Integrity checks. Raises nothing; returns a report that is stored in the manifest."""
    rep = {"n_responses": len(responses), "n_sources": len(sources)}
    ids = [r["id"] for r in responses]
    rep["duplicate_response_ids"] = len(ids) - len(set(ids))
    rep["responses_without_source"] = sum(r["source_id"] not in sources for r in responses)
    rep["responses_missing_keys"] = sum(not REQUIRED_RESPONSE_KEYS <= set(r) for r in responses)
    rep["sources_missing_keys"] = sum(not REQUIRED_SOURCE_KEYS <= set(s) for s in sources.values())
    rep["empty_responses"] = sum(not r["response"].strip() for r in responses)
    oob = mismatch = overlaps = 0
    for r in responses:
        spans = sorted((l["start"], l["end"]) for l in r["labels"])
        overlaps += sum(1 for a, b in zip(spans, spans[1:]) if b[0] < a[1])
        for l in r["labels"]:
            if not (0 <= l["start"] <= l["end"] <= len(r["response"])):
                oob += 1
            elif r["response"][l["start"]:l["end"]] != l["text"]:
                mismatch += 1
    rep["span_out_of_bounds"] = oob
    rep["span_text_mismatch"] = mismatch
    rep["overlapping_span_pairs_within_response"] = overlaps
    per_source = Counter(Counter(r["source_id"] for r in responses).values())
    rep["responses_per_source_histogram"] = dict(sorted(per_source.items()))
    seen = Counter((r["source_id"], r["response"]) for r in responses)
    rep["identical_response_text_within_source"] = sum(v - 1 for v in seen.values() if v > 1)
    return rep
