"""Derive sentence-level labels from RAGTruth character spans.

Label types in the released data: 'Evident Conflict', 'Subtle Conflict' (contradicted by the
context) and 'Evident Baseless Info', 'Subtle Baseless Info' (not supported by the context).
`implicit_true` marks spans that are *correct* but not mentioned in the context, and
`due_to_null` marks spans caused by null values in the source (see RAGTruth README).
We keep all of this so unsupported != false is never silently collapsed.
"""
from __future__ import annotations

CONFLICT = {"evident conflict", "subtle conflict"}
BASELESS = {"evident baseless info", "subtle baseless info"}


def label_sentences(sentences: list[dict], spans: list[dict], min_overlap: int = 1) -> list[dict]:
    out = []
    for s in sentences:
        ov = []
        for sp in spans:
            o = min(s["end"], sp["end"]) - max(s["start"], sp["start"])
            if o >= min_overlap:
                ov.append((sp, o))
        types = sorted({sp["label_type"].strip().lower() for sp, _ in ov})
        implicit = [bool(sp.get("implicit_true")) for sp, _ in ov]
        out.append({
            **s,
            "y": int(len(ov) > 0),
            "n_spans": len(ov),
            "label_types": types,
            "has_conflict": int(any(t in CONFLICT for t in types)),
            "has_baseless": int(any(t in BASELESS for t in types)),
            "has_implicit_true": int(any(implicit)),
            "all_implicit_true": int(len(implicit) > 0 and all(implicit)),
            "has_due_to_null": int(any(bool(sp.get("due_to_null")) for sp, _ in ov)),
            "max_overlap_chars": max([o for _, o in ov], default=0),
        })
    return out
