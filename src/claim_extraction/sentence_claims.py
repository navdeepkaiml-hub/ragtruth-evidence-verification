"""Sentence-level 'claims'.

RAGTruth annotates character spans, not atomic facts. We therefore use *sentences* as the
unit of verification: every sentence label is derived exactly from span overlap (no LLM,
no paid API). Limitation: one sentence can bundle several facts (see paper/limitations.md).

Segmentation: pysbd (rule-based, no model download). Offsets are recovered by aligning each
segment back to the original string, so span overlap is exact; if alignment ever fails the
whole text becomes a single unit and the event is counted (`aligned=False`).
"""
from __future__ import annotations

import re

import pysbd

_SEG = None
# a bare list marker such as "1." / "2)" / "-" / "*" is merged into the following sentence
_BARE_MARKER = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|[-*\u2022\u2013])\s*$")


def _segmenter():
    global _SEG
    if _SEG is None:
        _SEG = pysbd.Segmenter(language="en", clean=False)
    return _SEG


def split_sentences(text: str) -> list[dict]:
    """Return [{'text','start','end','aligned'}] with offsets into `text` (end exclusive)."""
    if not text or not text.strip():
        return []
    pieces = [p for p in _segmenter().segment(text) if p.strip()]
    spans, cursor = [], 0
    for p in pieces:
        core = p.strip()
        i = text.find(core, cursor)
        if i < 0:
            start = len(text) - len(text.lstrip())
            end = len(text.rstrip())
            return [{"text": text[start:end], "start": start, "end": end, "aligned": False}]
        spans.append([i, i + len(core)])
        cursor = i + len(core)
    merged = []
    for k, (s, e) in enumerate(spans):
        if _BARE_MARKER.match(text[s:e]) and k + 1 < len(spans):
            spans[k + 1][0] = s
        else:
            merged.append((s, e))
    return [{"text": text[s:e], "start": s, "end": e, "aligned": True} for s, e in merged]
