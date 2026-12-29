"""Shared run loops. Both systems verify the SAME claims against the SAME evidence units:
MiniLM picks the top-k units per claim; similarity scores them by cosine, NLI by entailment."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.verification.similarity import topk_cosine


def run_similarity(encoder, sources: dict, claims: list[dict], k: int = 5, batch_size: int = 128,
                   progress: bool = False) -> list[dict]:
    """sources: source_id -> {'units': [{'text':..}, ...]}; claims: dicts with claim_id, source_id, text."""
    unit_texts, offsets = [], {}
    for sid in sorted({c["source_id"] for c in claims}):
        us = [u["text"] for u in sources[sid]["units"]]
        offsets[sid] = (len(unit_texts), len(unit_texts) + len(us))
        unit_texts += us
    kw = dict(batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=progress)
    U = encoder.encode(unit_texts, **kw)
    C = encoder.encode([c["text"] for c in claims], **kw)
    by_src = defaultdict(list)
    for i, c in enumerate(claims):
        by_src[c["source_id"]].append(i)
    out = [None] * len(claims)
    for sid, idxs in by_src.items():
        a, b = offsets[sid]
        if b == a:                                          # no evidence at all -> maximally unsupported
            for ci in idxs:
                out[ci] = {"claim_id": claims[ci]["claim_id"], "source_id": sid, "max_cos": 0.0,
                           "s_sim": 1.0, "topk_unit_idx": [], "topk_cos": []}
            continue
        idx, top = topk_cosine(C[idxs], U[a:b], k)
        for j, ci in enumerate(idxs):
            out[ci] = {"claim_id": claims[ci]["claim_id"], "source_id": sid,
                       "max_cos": float(top[j, 0]), "s_sim": float(1.0 - top[j, 0]),
                       "topk_unit_idx": idx[j].tolist(), "topk_cos": [round(float(x), 6) for x in top[j]]}
    return out


def run_nli(probs_fn, sources: dict, claims: list[dict], sim_preds: list[dict], k: int = 5,
            aggregation: str = "max") -> list[dict]:
    sim_by_id = {p["claim_id"]: p for p in sim_preds}
    prem, hyp, owner = [], [], []
    for ci, c in enumerate(claims):
        units = sources[c["source_id"]]["units"]
        idxs = sim_by_id[c["claim_id"]]["topk_unit_idx"][:k]
        if aggregation == "max":
            for u in idxs:
                prem.append(units[u]["text"]); hyp.append(c["text"]); owner.append((ci, u))
        elif aggregation == "concat":
            if idxs:
                prem.append(" ".join(units[u]["text"] for u in sorted(idxs)))
                hyp.append(c["text"]); owner.append((ci, -1))
        else:
            raise ValueError(aggregation)
    probs = probs_fn(prem, hyp) if prem else np.zeros((0, 3))
    per_claim = defaultdict(list)
    for (ci, u), p in zip(owner, probs):
        per_claim[ci].append((u, float(p[0]), float(p[1]), float(p[2])))
    out = []
    for ci, c in enumerate(claims):
        rows = per_claim.get(ci, [])
        if not rows:                                        # no evidence -> treated as unsupported
            out.append({"claim_id": c["claim_id"], "source_id": c["source_id"], "p_ent_max": 0.0,
                        "p_con_max": 0.0, "p_neu_at_best": 1.0, "s_unsup": 1.0, "s_con": 0.0, "per_unit": []})
            continue
        best = max(rows, key=lambda r: r[3])
        p_con = max(r[1] for r in rows)
        out.append({"claim_id": c["claim_id"], "source_id": c["source_id"],
                    "p_ent_max": best[3], "p_con_max": p_con, "p_neu_at_best": best[2],
                    "s_unsup": 1.0 - best[3], "s_con": p_con,
                    "per_unit": [[r[0], round(r[1], 5), round(r[2], 5), round(r[3], 5)] for r in rows]})
    return out
