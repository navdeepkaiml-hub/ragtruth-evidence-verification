"""Experiment A: embedding-similarity verifier (sentence-transformers/all-MiniLM-L6-v2).

A claim is scored by 1 - max cosine similarity to the evidence units of its source
(higher = less supported = more likely hallucinated). The encoder only needs an
`.encode(texts, batch_size=, convert_to_numpy=, normalize_embeddings=, show_progress_bar=)`
method, so tests can inject a fake encoder.
"""
from __future__ import annotations

import numpy as np


def load_encoder(name: str, device=None, revision=None):
    from sentence_transformers import SentenceTransformer

    kw = {"revision": revision} if revision else {}
    return SentenceTransformer(name, device=device, **kw)


def topk_cosine(claim_emb: np.ndarray, unit_emb: np.ndarray, k: int):
    """Embeddings must be L2-normalised, so the dot product is the cosine similarity."""
    sims = claim_emb @ unit_emb.T
    k = min(k, sims.shape[1])
    idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(sims, idx, axis=1)
