"""Workload selection, isolated worker supervision, restart receipts and matched-session summaries."""
import itertools
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core import Split, check, csv, environment, read, save, sha, signature, stratified


SYSTEMS=("minilm","bart","pipeline")
REGIMES=("cold","source","offline")


def workload(p,device):
    d=Split(p,"test")
    tasks=defaultdict(list)
    for sid in d.shards(): tasks[d.sources[sid]["task_type"]].append(sid)
    ids=stratified(tasks,p.cfg[device.replace("cuda","gpu")+"_sources"],p.cfg["seed"])
    qs=[]
    for sid in ids:
        for q in d.groups[sid]:
            qs.append(dict(claim_id=q["claim_id"],source_id=sid,text=q["text"],top=d.sim[q["claim_id"]]["topk_unit_idx"]))
    return dict(split="test",seed=p.cfg["seed"],sources={s:[u["text"] for u in d.units(s)] for s in ids},
                claims=qs,inventory=[dict(source_id=s,task=d.sources[s]["task_type"],claims=len(d.groups[s]),
                                         evidence_units=len(d.units(s))) for s in ids])


def hardware(device):
    info=dict(device=device,cpu_threads=2,machine=platform.machine(),processor=platform.processor())
    if device=="cuda":
        cmd=["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"]
        info["gpu"]=subprocess.check_output(cmd,text=True).strip()
        # The supervisor releases the probe's CUDA context before any measured worker starts.
        probe = ("import json,torch; assert torch.cuda.is_available(), 'Select a GPU runtime'; "
                 "print(json.dumps(dict(cuda=torch.version.cuda, compute_capability=torch.cuda.get_device_capability(),"
                 " cudnn=torch.backends.cudnn.version())))")
        info.update(json.loads(subprocess.check_output([sys.executable,"-c",probe],text=True)))
    else:
        info["cpu_model"]=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                                if x.startswith("model name")),platform.machine())
    return info


def prefetch(p):
    from huggingface_hub import snapshot_download
    from pathlib import Path
    for name in ["encoder","nli"]:
        rev=p.cfg[name+"_revision"]
        path=snapshot_download(p.cfg[name+"_model"],revision=rev,
              ignore_patterns=["onnx/*","openvino/*","*.h5","flax_model.msgpack","rust_model.ot","*.tflite"])
        check(Path(path).name==rev,"Cached revision mismatch")


def config_grid(p,device,grid):
    precision=["fp32","fp16"] if device=="cuda" else ["fp32"]
    batches=(p.cfg["batches"] if grid=="full" else [32]) if device=="cuda" else [p.cfg["cpu_batch"]]
    return [dict(device=device,precision=prec,batch=b,system=s,regime=r,cpu_threads=2)
            for prec,b,r,s in itertools.product(precision,batches,REGIMES,SYSTEMS)]


def bench(p, device, grid, retry=False, boot=None, runner=None, hw=None):
    work=workload(p,device)
    path=p.bench/f"workload_{device}.json"
    if path.exists(): check(read(path)==work,"Benchmark workload changed")
    else: save(path,work)
    workhash=sha(path)
    machine=hw if hw is not None else hardware(device)
    boot=boot or Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    cohort=signature([workhash,machine,environment()["packages"],sys.version_info[:2],p.code])[:20]
    session=signature(boot)[:20]
    directory=p.bench/"runs"/cohort/session
    meta=directory/"session.json"
    save(meta,dict(session=session,cohort=cohort,hardware=machine,environment=environment(),workload_sha256=workhash,
                   code=p.code,boot_id=boot))
    cells=config_grid(p,device,grid)
    # Fixed randomized order shared across comparable sessions; round-robin repetitions.
    rng=np.random.default_rng(p.cfg["seed"])
    ledger=[]
    for rep in range(p.cfg["reps"]):
        for i in rng.permutation(len(cells)):
            cfg=cells[i]
            cell=f"{cfg['regime']}_{cfg['system']}_{cfg['precision']}_b{cfg['batch']}"
            dest=directory/cell/f"rep_{rep+1}.json"
            key=f"07/{cohort}/{session}/{cell}/{rep+1}"
            if p.valid(key,workhash):
                if not retry or read(dest)["status"]=="ok":
                    ledger.append(dest)
                    continue
            if dest.is_file():
                previous=read(dest)
                attempt=dest.parent/"attempts"/f"rep_{rep+1}_{sha(dest)}.json"
                if not attempt.exists():
                    save(attempt,previous)
            job=p.cp/key/"job.json"
            tmp=job.parent/"worker_result.json"
            tmp.unlink(missing_ok=True)
            save(job,dict(config=cfg,workload=str(path),output=str(tmp)))
            # A worker crash or runtime kill leaves a durable explicit started row.
            save(dest,dict(status="interrupted_or_running",config=cfg,rep=rep+1,session=session,cohort=cohort))
            try:
                if runner is None:
                    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1",
                             OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                             TOKENIZERS_PARALLELISM="false")
                    if device=="cpu":env["CUDA_VISIBLE_DEVICES"]="-1"
                    log=job.parent/"worker.log"
                    with log.open("w") as f:
                        proc=subprocess.run([sys.executable,str(p.home/"scripts/bench_worker.py"),str(job)],
                                            stdout=f,stderr=subprocess.STDOUT,env=env)
                    result=read(tmp) if tmp.exists() and proc.returncode==0 else dict(
                        status="worker_exit",exit_code=proc.returncode,message=f"See {log.relative_to(p.home)}")
                else:
                    result=runner(work,cfg)
            except KeyboardInterrupt:
                save(dest,dict(status="interrupted",config=cfg,session=session,cohort=cohort,rep=rep+1))
                raise
            result.update(config=cfg,session=session,cohort=cohort,rep=rep+1,workload_sha256=workhash)
            save(dest,result)
            tmp.unlink(missing_ok=True)
            p.record(key,[dest],workhash)
            ledger.append(dest)
            if result["status"]!="ok":print(cell,rep+1,result["status"],flush=True)
    p.freeze()
    p.record(f"07_pass/{cohort}/{session}/{grid}",[path,meta,*ledger],workhash)


def summary(p):
    rows, sessions, comparison=[],[],[]
    for meta in sorted((p.bench/"runs").glob("*/*/session.json")):
        m=read(meta)
        device=m["hardware"]["device"]
        for cfg in config_grid(p,device,"full"):
            cell=f"{cfg['regime']}_{cfg['system']}_{cfg['precision']}_b{cfg['batch']}"
            results=[]
            for rep in range(1,p.cfg["reps"]+1):
                dest=meta.parent/cell/f"rep_{rep}.json"
                key=f"07/{m['cohort']}/{m['session']}/{cell}/{rep}"
                row=read(dest) if dest.exists() else dict(status="missing")
                if row["status"]=="ok" and not p.valid(key,m["workload_sha256"]):row=dict(status="invalid_receipt")
                rows.append(dict(**cfg,cohort=m["cohort"],session=m["session"],rep=rep,status=row["status"],
                                 error=row.get("message")))
                if row["status"]=="ok":results.append(row)
            valid=len(results)==p.cfg["reps"]
            s=dict(**cfg,cohort=m["cohort"],session=m["session"],complete=valid,successful_reps=len(results))
            if valid:
                times=np.array([u["seconds"] for r in results for u in r["units"]])*1000
                total=sum(r["timed_seconds"] for r in results)
                s.update(mean_ms=times.mean(),median_ms=np.median(times),p95_ms=np.quantile(times,.95),
                         iqr_ms=np.quantile(times,.75)-np.quantile(times,.25),timed_units=len(times),
                         claims_per_s=sum(r["claims"] for r in results)/total,
                         nli_pairs_per_s=sum(r["nli_pairs"] for r in results)/total if cfg["system"]!="minilm" else None,
                         mean_load_s=np.mean([r["load_seconds"] for r in results]),
                         parameters=sum(results[0]["model_parameters"].values()),
                         retrieval_order_match_fraction=sum(r["retrieval_order_matches"] for r in results)/
                             sum(r["claims"] for r in results))
                for field in ["resident_gpu_allocated","peak_gpu_allocated","peak_gpu_reserved","incremental_gpu_allocated",
                              "process_high_water_bytes","rss_after_load"]:
                    vals=[r[field] for r in results if r[field] is not None]
                    s[field]=max(vals) if vals else None
                for stage in results[0]["stage_seconds"]:
                    s[stage+"_mean_s"]=np.mean([r["stage_seconds"][stage] for r in results])
                nli_time=sum(r["stage_seconds"]["nli_verification"] for r in results)
                s["nli_stage_pairs_per_s"]=sum(r["nli_pairs"] for r in results)/nli_time if nli_time else None
            sessions.append(s)
    check(rows,"There are no benchmark sessions to summarize")
    df=pd.DataFrame(sessions)
    group=["cohort","device","precision","batch","regime"]
    for key,sub in df.groupby(group):
        eligible=[sid for sid,g in sub.groupby("session") if len(g)==3 and g.complete.all()]
        final=len(eligible)>=p.cfg["sessions"]
        for sysname in SYSTEMS:
            measure=sub[(sub.system==sysname) & sub.session.isin(eligible)]
            out=dict(zip(group,key),system=sysname,matched_sessions=len(eligible),final_eligible=final)
            if len(measure):
                for metric in ["claims_per_s","median_ms","p95_ms","mean_load_s"]:
                    out[metric+"_session_median"]=measure[metric].median()
                    out[metric+"_session_min"]=measure[metric].min()
                    out[metric+"_session_max"]=measure[metric].max()
            comparison.append(out)
    files=[]
    for name,data in [("repetition_status.csv",rows),("session_metrics.csv",sessions),("matched_sessions.csv",comparison)]:
        path=p.bench/name
        csv(path,data)
        files.append(path)
    p.freeze()
    p.record("07_summary",files,summary_binding(p))



def summary_binding(p):
    """Changing any raw session, workload or worker result invalidates an old summary."""
    files = [*p.bench.glob("workload_*.json"), *(p.bench/"runs").glob("*/*/session.json"),
             *(p.bench/"runs").glob("*/*/*/rep_*.json")]
    return signature({str(path.relative_to(p.bench)):sha(path) for path in sorted(files)})
