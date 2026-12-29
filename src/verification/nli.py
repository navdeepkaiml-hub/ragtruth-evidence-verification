"""Experiment B: NLI verifier (facebook/bart-large-mnli).

`make_probs_fn` returns f(premises, hypotheses) -> array (n, 3) with columns
[contradiction, neutral, entailment]. The column order is read from the model config
(`id2label`), never hard-coded. premise = evidence unit, hypothesis = response sentence.
"""
from __future__ import annotations

import numpy as np


def load_nli(name: str, device=None, revision=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(name, **kw)
    model = AutoModelForSequenceClassification.from_pretrained(name, **kw).to(device).eval()
    return model, tok, device


def make_probs_fn(model, tok, device: str, batch_size: int = 32, max_length: int = 512,
                  fp16: bool = True, progress: bool = True):
    import torch

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    order = [next(i for i, l in id2label.items() if l.startswith(p)) for p in ("contra", "neutral", "entail")]

    def probs_fn(premises, hypotheses) -> np.ndarray:
        n = len(premises)
        out = np.zeros((n, 3), dtype=np.float32)
        lens = np.array([len(p) + len(h) for p, h in zip(premises, hypotheses)])
        by_len = np.argsort(lens, kind="stable")          # similar lengths -> little padding
        starts = range(0, n, batch_size)
        if progress:
            from tqdm import tqdm

            starts = tqdm(starts, desc="NLI", total=(n + batch_size - 1) // batch_size)
        use_amp = fp16 and str(device).startswith("cuda")
        with torch.inference_mode():
            for s in starts:
                b = by_len[s:s + batch_size]
                args = ([premises[i] for i in b], [hypotheses[i] for i in b])
                try:
                    enc = tok(*args, truncation="only_first", max_length=max_length,
                              padding=True, return_tensors="pt")
                except ValueError:                        # hypothesis alone longer than max_length
                    enc = tok(*args, truncation="longest_first", max_length=max_length,
                              padding=True, return_tensors="pt")
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(**enc).logits
                out[b] = torch.softmax(logits.float(), dim=-1).cpu().numpy()[:, order]
        return out

    return probs_fn
