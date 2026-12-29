"""One isolated process for one measured repetition. Public entry point: run.py bench."""
import argparse
import contextlib
import os
import resource
import time
import traceback
from collections import defaultdict

import numpy as np
import psutil

from core import Project, check, environment, read, save


class Models:
    def __init__(self, p, cfg):
        import torch
        from src.verification.nli import load_nli, make_probs_fn
        from src.verification.similarity import load_encoder
        self.torch,self.device,self.cfg=torch,cfg["device"],cfg
        torch.manual_seed(p.cfg["seed"])
        torch.set_num_threads(cfg["cpu_threads"])
        if self.device=="cuda":
            check(torch.cuda.is_available(),"CUDA unavailable")
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        self.encoder=self.nli=None
        self.params={}
        if cfg["system"] in ("minilm","pipeline"):
            self.encoder=load_encoder(p.cfg["encoder_model"],self.device,p.cfg["encoder_revision"]).eval()
            self.params["minilm"]=sum(w.numel() for w in self.encoder.parameters())
        if cfg["system"] in ("bart","pipeline"):
            model,tok,dev=load_nli(p.cfg["nli_model"],self.device,p.cfg["nli_revision"])
            self.params["bart"]=sum(w.numel() for w in model.parameters())
            self.nli=make_probs_fn(model,tok,dev,cfg["batch"],512,cfg["precision"]=="fp16",False)

    def sync(self):
        if self.device=="cuda": self.torch.cuda.synchronize()

    def encode(self, texts):
        amp=self.torch.autocast("cuda",dtype=self.torch.float16) if self.cfg["precision"]=="fp16" else contextlib.nullcontext()
        with amp:
            return self.encoder.encode(texts,batch_size=self.cfg["batch"],convert_to_numpy=True,
                normalize_embeddings=True,show_progress_bar=False).astype(np.float32,copy=False)

    def verify(self, premises, claims):
        return self.nli(premises,claims)

    def memory(self, reset=False):
        if self.device!="cuda":
            return dict(allocated=None,reserved=None,peak_allocated=None,peak_reserved=None)
        cu=self.torch.cuda
        if reset: cu.reset_peak_memory_stats()
        return dict(allocated=cu.memory_allocated(),reserved=cu.memory_reserved(),
                    peak_allocated=cu.max_memory_allocated(),peak_reserved=cu.max_memory_reserved())


def groups(work,regime):
    if regime=="cold":
        return [[q] for q in work["claims"]]
    if regime=="source":
        grouped=defaultdict(list)
        for q in work["claims"]: grouped[q["source_id"]].append(q)
        return list(grouped.values())
    check(regime=="offline","Unknown benchmark regime")
    return [work["claims"]]


def evaluate_group(engine, work, qs, system):
    stages={}
    def measure(name, fn):
        engine.sync()
        start=time.perf_counter()
        value=fn()
        engine.sync()
        stages[name]=time.perf_counter()-start
        return value
    engine.sync()
    start=time.perf_counter()
    ids=sorted({q["source_id"] for q in qs})
    if system in ("minilm","pipeline"):
        def encode_units():
            offsets={}
            texts=[]
            for sid in ids:
                start_idx=len(texts)
                texts.extend(work["sources"][sid])
                offsets[sid]=(start_idx,len(texts))
            return engine.encode(texts),offsets
        units,offsets=measure("evidence_encoding",encode_units)
        def retrieve():
            vec=engine.encode([q["text"] for q in qs])
            selected=[None]*len(qs)
            sims=np.empty(len(qs))
            by_source=defaultdict(list)
            for i,q in enumerate(qs): by_source[q["source_id"]].append(i)
            for sid,ix in by_source.items():
                a,b=offsets[sid]
                scores=vec[ix] @ units[a:b].T
                indices=np.argsort(-scores,axis=1,kind="stable")[:,:5]
                for j,i in enumerate(ix):
                    selected[i]=indices[j].tolist()
                    sims[i]=1-float(scores[j,indices[j,0]])
            return selected,sims
        indices,scores=measure("claim_encoding_and_retrieval",retrieve)
    else:
        indices=[q["top"] for q in qs]
    pairs=0
    if system in ("bart","pipeline"):
        def nli_stage():
            premises,hypotheses,ends=[],[],[]
            for q,ix in zip(qs,indices):
                units=work["sources"][q["source_id"]]
                premises.extend(units[j] for j in ix)
                hypotheses.extend([q["text"]]*len(ix))
                ends.append(len(premises))
            prob=engine.verify(premises,hypotheses)
            starts=[0,*ends[:-1]]
            return 1-np.maximum.reduceat(prob[:,2],starts),len(premises)
        scores,pairs=measure("nli_verification",nli_stage)
    engine.sync()
    elapsed=time.perf_counter()-start
    check(len(scores)==len(qs) and np.isfinite(scores).all(),"Incomplete worker output")
    same=sum(a==q["top"] for a,q in zip(indices,qs))
    return dict(seconds=elapsed,stages_s=stages,claims=len(qs),nli_pairs=pairs,
                retrieval_order_matches=same,score_sum=float(np.sum(scores,dtype=np.float64)))


def measure_rep(p, work, cfg, factory=Models):
    rss=lambda:psutil.Process().memory_info().rss
    initial=rss()
    start=time.perf_counter()
    engine=factory(p,cfg)
    engine.sync()
    load=time.perf_counter()-start
    resident=engine.memory()
    modelrss=rss()
    batches=groups(work,cfg["regime"])
    # Warm the actual regime once. No evidence or claim embeddings survive a call.
    evaluate_group(engine,work,batches[0],cfg["system"])
    if cfg["device"]=="cuda":
        engine.torch.cuda.empty_cache()
    engine.sync()
    engine.memory(reset=True)
    raw=[evaluate_group(engine,work,q,cfg["system"]) for q in batches]
    peak=engine.memory()
    times=np.array([r["seconds"] for r in raw])
    total=float(times.sum())
    pairs=sum(r["nli_pairs"] for r in raw)
    claims=sum(r["claims"] for r in raw)
    gpu_peak=peak["peak_allocated"]
    nli_seconds=sum(r["stages_s"].get("nli_verification",0.0) for r in raw)
    return dict(status="ok",config=cfg,pid=os.getpid(),environment=environment(),load_seconds=load,
        model_parameters=engine.params,resident_gpu_allocated=resident["allocated"],resident_gpu_reserved=resident["reserved"],
        peak_gpu_allocated=gpu_peak,peak_gpu_reserved=peak["peak_reserved"],
        incremental_gpu_allocated=(gpu_peak-resident["allocated"]) if gpu_peak is not None else None,
        rss_before_load=initial,rss_after_load=modelrss,rss_after_work=rss(),
        process_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        timed_seconds=total,claims=claims,nli_pairs=pairs,claims_per_s=claims/total,
        nli_pairs_per_s=pairs/total if pairs else None,nli_stage_pairs_per_s=pairs/nli_seconds if pairs else None,
        retrieval_order_matches=sum(r["retrieval_order_matches"] for r in raw),
        latency_unit=cfg["regime"],mean_ms=1000*float(times.mean()),median_ms=1000*float(np.median(times)),
        p95_ms=1000*float(np.quantile(times,.95)),iqr_ms=1000*float(np.quantile(times,.75)-np.quantile(times,.25)),
        stage_seconds={k:sum(r["stages_s"].get(k,0) for r in raw) for k in
                       ["evidence_encoding","claim_encoding_and_retrieval","nli_verification"]},units=raw)


def cli():
    ap=argparse.ArgumentParser()
    ap.add_argument("job")
    args=ap.parse_args()
    job=read(args.job)
    p=Project()
    p.original_imports()
    try:
        result=measure_rep(p,read(job["workload"]),job["config"])
    except Exception as exc:
        import torch
        status="oom" if isinstance(exc,(torch.OutOfMemoryError,MemoryError)) or "out of memory" in str(exc).lower() else "error"
        result=dict(status=status,error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    save(job["output"],result)


if __name__=="__main__": cli()

