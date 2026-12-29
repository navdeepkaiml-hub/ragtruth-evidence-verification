"""Full precision, resumable per-source matrices. Columns: contradiction, neutral, entailment."""
import gc
from pathlib import Path

import numpy as np

from core import Split, atomic, check, csv, environment, read, save, sha, signature


def source_path(p, split, sid):
    check(str(sid).isalnum(), f"Unexpected source ID: {sid}")
    return p.pred/split/f"{sid}.npz"


def validate(path, data, sid):
    with np.load(path, allow_pickle=False) as a:
        expected = [q["claim_id"] for q in data.groups[sid]]
        units = [u["unit_idx"] for u in data.units(sid)]
        check(str(a["split"]) == data.name and str(a["source_id"]) == sid and
              a["claim_id"].tolist() == expected and a["unit_idx"].tolist() == units and
              a["classes"].tolist() == ["contradiction", "neutral", "entailment"], f"Shard IDs differ: {sid}")
        v = a["prob"]
        check(v.dtype == np.float32 and v.shape == (len(expected), len(units), 3) and
              np.isfinite(v).all() and np.all((0 <= v) & (v <= 1)) and
              np.max(abs(v.sum(axis=2)-1)) <= 1e-5, f"Invalid probability matrix: {sid}")
        return v


def gpu_scorer(p):
    import torch
    from src.verification.nli import load_nli, make_probs_fn
    check(torch.cuda.is_available(), "4A requires CUDA for the original fp16 autocast settings")
    cfg = p.cfg
    m, tok, device = load_nli(cfg["nli_model"], "cuda", cfg["nli_revision"])
    observed = getattr(m.config, "_commit_hash", None)
    check(observed in (None, cfg["nli_revision"]), "Loaded NLI revision mismatch")
    def predict(prem, hyp, batch):
        return make_probs_fn(m, tok, device, batch_size=batch, max_length=512, fp16=True,
                             progress=False)(prem, hyp)
    return predict, dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, hf=cfg["nli_revision"], resolved_config_revision=observed,
                         dtype="autocast_fp16_softmax_fp32", tf32=torch.backends.cuda.matmul.allow_tf32)


def score_source(qs, units, predict, initial, is_oom, release):
    flat = np.empty((len(qs)*len(units), 3), np.float32)
    pos, batch = 0, initial
    reductions = []
    while pos < len(flat):
        end = min(len(flat), pos+batch*16)
        pairs = [divmod(i, len(units)) for i in range(pos, end)]
        try:
            result = predict([units[u]["text"] for _, u in pairs], [qs[q]["text"] for q, _ in pairs], batch)
            check(result.shape == (len(pairs), 3) and result.dtype == np.float32, "Unexpected model output")
            flat[pos:end] = result
            pos = end
            continue
        except Exception as exc:
            if not is_oom(exc) or batch == 1:
                raise
        reductions.append(batch)
        batch = max(1, batch//2)
        release()
    return flat.reshape(len(qs), len(units), 3), batch, reductions


def overlap(data, sid, v):
    errors, maxima = [], []
    for i, q in enumerate(data.groups[sid]):
        orig = data.nli[q["claim_id"]]
        old = np.asarray(orig["per_unit"], dtype=float)
        local = v[i, old[:, 0].astype(int)].astype(float)
        errors.extend(abs(local-old[:, 1:]).ravel())
        maxima.extend([abs(local[:, 2].max()-orig["p_ent_max"]), abs(local[:, 0].max()-orig["s_con"])])
    return np.asarray(errors), np.asarray(maxima)


def run(p, split, injected=None):
    data = Split(p, split)
    key = f"04a_{split}"
    if p.valid(key):
        return
    if injected is None:
        import torch
        predict, meta = gpu_scorer(p)
        def release():
            gc.collect()
            torch.cuda.empty_cache()
        is_oom = lambda exc: isinstance(exc, torch.OutOfMemoryError)
    else:
        predict, meta = injected
        is_oom, release = lambda exc: isinstance(exc, MemoryError), gc.collect
    binding = signature([p.code, meta, environment()])
    errors, maxima, files, provenance = [], [], [], []
    batch = p.cfg["nli_batch"]
    for sid in data.shards():
        path = source_path(p, split, sid)
        marker = p.cp/key/"sources"/f"{sid}.json"
        prior = read(marker) if marker.exists() else {}
        if prior and prior["binding"] != binding:
            raise ValueError(f"Runtime/model signature differs for {sid}; resume on matching stack or archive this split's prior shards and markers before a fresh run.")
        if not (path.is_file() and prior.get("sha256") == sha(path)):
            qs, units = data.groups[sid], data.units(sid)
            v, batch, reductions = score_source(qs, units, predict, batch, is_oom, release)
            with atomic(path, "wb") as f:
                np.savez_compressed(f, split=split, source_id=sid, unit_idx=[u["unit_idx"] for u in units],
                        claim_id=[q["claim_id"] for q in qs], classes=["contradiction","neutral","entailment"], prob=v)
            validate(path, data, sid)
            save(marker, dict(binding=binding, sha256=sha(path), batch=batch, oom_reduced_from=reductions,
                              model_environment=meta))
        v = validate(path, data, sid)
        e, m = overlap(data, sid, v)
        errors.append(e)
        maxima.append(m)
        provenance.append(dict(source_id=sid, claims=v.shape[0], units=v.shape[1], pairs=v.shape[0]*v.shape[1],
                               **read(marker)))
        files.extend([path, marker])
    diagnostic = {}
    for keyname, arrays in [("rounded_components", errors), ("full_precision_maxima", maxima)]:
        a = np.concatenate(arrays)
        diagnostic[keyname] = dict(n=len(a), mean=float(a.mean()), p95=float(np.quantile(a,.95)),
                                    p99=float(np.quantile(a,.99)), max=float(a.max()))
    dest = p.retr/f"04a_{split}_overlap.json"
    save(dest, diagnostic)
    inventory = p.retr/f"04a_{split}_sources.json"
    save(inventory, provenance)
    check(all(v["max"] <= p.cfg["max_overlap_error"] and v["mean"] <= p.cfg["mean_overlap_error"]
              for v in diagnostic.values()), f"Overlap acceptance failed; inspect {dest}")
    p.freeze()
    p.record(key, files+[dest, inventory])

