"""Deterministic test doubles used ONLY for pipeline smoke tests / unit tests.
They are lexical-overlap scorers, NOT the study systems (MiniLM / BART-MNLI). Prediction files
produced with them are tagged backend='fake' and must never be reported as results."""
from __future__ import annotations

import hashlib
import re

import numpy as np

_TOK = re.compile(r"\w+")


class HashingEncoder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
               show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in _TOK.findall(t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return out / n


def lexical_nli_probs(premises, hypotheses) -> np.ndarray:
    out = np.zeros((len(premises), 3), dtype=np.float32)
    for i, (p, h) in enumerate(zip(premises, hypotheses)):
        pt, ht = set(_TOK.findall(p.lower())), _TOK.findall(h.lower())
        e = sum(w in pt for w in ht) / max(1, len(ht))
        c = 0.1 * (1.0 - e)
        out[i] = [c, 1.0 - e - c, e]
    return out
