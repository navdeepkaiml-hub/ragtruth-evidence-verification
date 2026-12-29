#!/usr/bin/env python
"""Build claim-level and response-level evaluation data from the official RAGTruth files.

Outputs (data/processed/): sources.jsonl, responses.jsonl, claims.jsonl, manifest.json
Usage:  python scripts/prepare_data.py [--config configs/dataset_config.yaml] [--raw-dir PATH]
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.claim_extraction.sentence_claims import split_sentences  # noqa: E402
from src.data.ragtruth import load_ragtruth, validate  # noqa: E402
from src.preprocessing.evidence import build_evidence_units  # noqa: E402
from src.preprocessing.labeling import label_sentences  # noqa: E402
from src.preprocessing.splits import make_splits  # noqa: E402
from src.utils.env import environment_info  # noqa: E402
from src.utils.io import load_yaml, sha256_file, write_json, write_jsonl  # noqa: E402
from src.utils.log import get_logger  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset_config.yaml")
    ap.add_argument("--raw-dir", default=None, help="override raw_dir from the config")
    ap.add_argument("--out-dir", default=None, help="override processed_dir from the config")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    raw_dir = Path(args.raw_dir or cfg["raw_dir"])
    out = Path(args.out_dir or cfg["processed_dir"])
    log = get_logger("prepare", log_file="results/logs/prepare_data.log")
    set_seed(cfg["split"]["seed"])
    t0 = time.time()

    responses, sources = load_ragtruth(raw_dir)
    report = validate(responses, sources)
    log.info("validation report: %s", report)
    if report["responses_without_source"] or report["duplicate_response_ids"]:
        raise SystemExit("integrity check failed - see log")

    assign = make_splits(responses, sources, cfg["split"]["val_frac"], cfg["split"]["seed"])
    ev = cfg["evidence"]
    excl = set(cfg["filtering"].get("exclude_quality") or [])

    src_rows, unit_counts = [], []
    for sid, s in sources.items():
        units = build_evidence_units(s["task_type"], s["source_info"], ev["summary_window"],
                                     ev["review_window"], ev["max_units_per_source"])
        unit_counts.append((s["task_type"], len(units)))
        src_rows.append({
            "source_id": sid, "task_type": s["task_type"], "split": assign[sid],
            "question": s["source_info"].get("question") if s["task_type"] == "QA" else None,
            "n_units": len(units), "units": units,
        })

    resp_rows, claim_rows, unaligned = [], [], 0
    for r in responses:
        if r["quality"] in excl:
            continue
        sid = r["source_id"]
        task = sources[sid]["task_type"]
        sents = split_sentences(r["response"])
        unaligned += sum(not s["aligned"] for s in sents)
        lab = label_sentences(sents, r["labels"], cfg["claims"]["min_overlap_chars"])
        rid = str(r["id"])
        for i, c in enumerate(lab):
            claim_rows.append({
                "claim_id": f"{rid}#{i}", "response_id": rid, "source_id": sid, "task_type": task,
                "model": r["model"], "split": assign[sid], "sent_idx": i, **c,
            })
        spans = r["labels"]
        resp_rows.append({
            "response_id": rid, "source_id": sid, "task_type": task, "model": r["model"],
            "temperature": r["temperature"], "split": assign[sid], "quality": r["quality"],
            "response_len": len(r["response"]), "n_claims": len(lab), "n_spans": len(spans),
            "y_resp": int(len(spans) > 0),
            "y_resp_nonimplicit": int(any(not sp.get("implicit_true") for sp in spans)),
            "has_conflict": int(any(sp["label_type"].lower().endswith("conflict") for sp in spans)),
            "has_baseless": int(any("baseless" in sp["label_type"].lower() for sp in spans)),
        })

    n_src = write_jsonl(out / "sources.jsonl", src_rows)
    n_resp = write_jsonl(out / "responses.jsonl", resp_rows)
    n_clm = write_jsonl(out / "claims.jsonl", claim_rows)

    ds_dir = raw_dir / "dataset" if (raw_dir / "dataset").exists() else raw_dir
    per_split = Counter((r["split"], r["task_type"]) for r in resp_rows)
    uc = {}
    for t in sorted({t for t, _ in unit_counts}):
        v = sorted(n for tt, n in unit_counts if tt == t)
        uc[t] = {"min": v[0], "median": v[len(v) // 2], "max": v[-1], "n_sources": len(v)}
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg,
        "raw_sha256": {f: sha256_file(ds_dir / f) for f in ("response.jsonl", "source_info.jsonl")},
        "validation": report,
        "counts": {"sources": n_src, "responses": n_resp, "claims": n_clm,
                   "unaligned_sentence_fallbacks": unaligned},
        "responses_per_split_task": {f"{k[0]}|{k[1]}": v for k, v in sorted(per_split.items())},
        "evidence_units_per_source": uc,
        "env": environment_info(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(out / "manifest.json", manifest)
    log.info("done: %d sources, %d responses, %d claims in %.1fs (unaligned fallbacks: %d)",
             n_src, n_resp, n_clm, time.time() - t0, unaligned)


if __name__ == "__main__":
    main()
