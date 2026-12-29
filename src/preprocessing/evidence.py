"""Turn each RAGTruth source into a list of text 'evidence units'.

* QA        : each of the 3 retrieved passages is one unit.
* Summary   : sliding windows of `summary_window` consecutive sentences of the article.
* Data2txt  : the structured business record is verbalised into short factual units
              (header, categories, rating, opening hours, attributes, review windows).
Both detectors see exactly the same units (see src/verification/runner.py).
"""
from __future__ import annotations

import re

from src.claim_extraction.sentence_claims import split_sentences

_PASSAGE_RE = re.compile(r"(?:^|\n\n)\s*passage\s+\d+\s*:\s*", re.I)


def _windows(sents: list[str], window: int, stride: int = 1) -> list[str]:
    if not sents:
        return []
    if len(sents) <= window:
        return [" ".join(sents)]
    return [" ".join(sents[i:i + window]) for i in range(0, len(sents) - window + 1, stride)]


def _fmt(v) -> str:
    if v is True:
        return "yes"
    if v is False:
        return "no"
    return str(v)


def _flatten(obj, prefix: str = "") -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            pairs += _flatten(v, f"{prefix}{k}.")
    elif obj is not None:
        pairs.append((prefix[:-1], _fmt(obj)))
    return pairs


def _qa_units(si: dict) -> list[dict]:
    parts = [p.strip() for p in _PASSAGE_RE.split(si["passages"]) if p.strip()]
    return [{"text": p, "kind": "passage"} for p in parts]


def _summary_units(article: str, window: int) -> list[dict]:
    sents = [s["text"] for s in split_sentences(article)]
    return [{"text": w, "kind": "window"} for w in _windows(sents, window)]


def _d2t_units(si: dict, review_window: int, attr_chunk: int = 10) -> list[dict]:
    units = [{"text": f"Name: {si.get('name')}. Address: {si.get('address')}, {si.get('city')}, {si.get('state')}.",
              "kind": "header"}]
    if si.get("categories"):
        units.append({"text": f"Categories: {si['categories']}.", "kind": "categories"})
    if si.get("business_stars") is not None:
        units.append({"text": f"Business rating: {si['business_stars']} stars.", "kind": "rating"})
    hours = si.get("hours") or {}
    if hours:
        units.append({"text": "Opening hours: " + "; ".join(f"{d} {h}" for d, h in hours.items()) + ".",
                      "kind": "hours"})
    attrs = _flatten(si.get("attributes") or {})
    for i in range(0, len(attrs), attr_chunk):
        chunk = attrs[i:i + attr_chunk]
        units.append({"text": "Attributes: " + "; ".join(f"{k}: {v}" for k, v in chunk) + ".",
                      "kind": "attributes"})
    for rv in si.get("review_info") or []:
        sents = [s["text"] for s in split_sentences(rv.get("review_text") or "")]
        for w in _windows(sents, review_window):
            units.append({"text": f"Review ({rv.get('review_stars')} stars): {w}", "kind": "review"})
    return units


def build_evidence_units(task_type: str, source_info, summary_window: int = 3,
                         review_window: int = 2, max_units: int = 200) -> list[dict]:
    if task_type == "QA":
        units = _qa_units(source_info)
    elif task_type == "Summary":
        units = _summary_units(source_info, summary_window)
    elif task_type == "Data2txt":
        units = _d2t_units(source_info, review_window)
    else:
        raise ValueError(f"unknown task_type {task_type!r}")
    units = units[:max_units]
    for i, u in enumerate(units):
        u["unit_idx"] = i
    return units
