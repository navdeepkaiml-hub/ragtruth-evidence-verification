"""Offline synthetic scoring, policy, resume and child-process integration tests."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/"scripts"))
from core import Project, Split, csv, read, save, sha
import benchmark
import exhaustive
import retrieval
import verify
from bench_worker import measure_rep

def jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))

def fake(prem,hyp,batch):
    out=[]
    for s,q in zip(prem,hyp):
        a,b=int(s.split()[-1]),int(q.split()[-1])
        v=np.array([1+(a+b)%5,1+(3*a+b)%7,1+(a+2*b)%11],float)
        out.append(v/v.sum())
    return np.array(out,np.float32)

class FakeEngine:
    def __init__(self,p,cfg):
        self.params={k:24 for k in (["minilm","bart"] if cfg["system"]=="pipeline" else [cfg["system"]])}
    def sync(self): pass
    def encode(self,texts):
        return np.array([[1.,int(t.split()[-1])%7] for t in texts],np.float32)
    def verify(self,prem,hyp):return fake(prem,hyp,2)
    def memory(self,reset=False):return dict(allocated=None,reserved=None,peak_allocated=None,peak_reserved=None)

def fixture(root):
    p2=root/"corrected_experiments"
    h=p2/"phase3"
    shutil.copytree(HOME/"scripts",h/"scripts",ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HOME/"configs",h/"configs")
    shutil.copy(HOME/"PROTOCOL.md",h)
    shutil.copytree(HOME.parent/"scripts",p2/"scripts",ignore=shutil.ignore_patterns("__pycache__"))
    cfg=read(h/"configs/phase3.json")
    cfg.update(annotation_claims=9,cpu_sources=3,bootstrap=12,reps=2,sessions=3)
    save(h/"configs/phase3.json",cfg)
    sources,claims=[],[]
    rootpred=root/"results/predictions"
    for sp in ["val","test"]:
        sim,nli=[],[]
        for i in range(9):
            sid=sp+str(i)
            task=["QA","Summary","Data2txt"][i%3]
            n=[3,7,8][i%3]
            units=[dict(unit_idx=j,text=f"garden reference {j}") for j in range(n)]
            sources.append(dict(source_id=sid,units=units,n_units=n,task_type=task,split=sp))
            for j in range(4):
                text=f"garden story {j+i}"
                cid=f"{sid}#{j}"
                y=int(j%2==1)
                claims.append(dict(source_id=sid,claim_id=cid,task_type=task,split=sp,text=text,y=y,
                    has_conflict=int(y and i%3!=0),has_baseless=int(y and i%3!=1),all_implicit_true=int(y and i==1)))
                top=list(reversed(range(min(5,n))))
                pr=fake([units[k]["text"] for k in top],[text]*len(top),32)
                sim.append(dict(source_id=sid,claim_id=cid,topk_unit_idx=top))
                e=float(pr[:,2].max())
                nli.append(dict(source_id=sid,claim_id=cid,s_unsup=1-e,p_ent_max=e,s_con=float(pr[:,0].max()),
                         per_unit=[[u,*[round(float(z),5) for z in v]] for u,v in zip(top,pr)]))
        for m,k,rows in [("similarity","encoder",sim),("nli","nli",nli)]:
            jsonl(rootpred/f"{m}_{sp}.jsonl",rows)
            save(rootpred/f"{m}_{sp}.meta.json",dict(model=cfg[k+"_model"],hf_revision=cfg[k+"_revision"],k=5,seconds=2))
        if sp=="val":
            ref1,ref5=[],[]
            for key,field in [("s_unsup","s_unsup"),("s_con","s_con"),("con_at_best",None),("con_at_top1",None)]:
                scores=np.array([q[field] if field else (q["per_unit"][0][1] if key=="con_at_top1" else max(q["per_unit"],key=lambda u:u[3])[1]) for q in nli])
                pr,re,t=precision_recall_curve([q["y"] for q in claims],scores)
                cutoff=t[np.argmax(2*pr[:-1]*re[:-1]/np.maximum(1e-15,pr[:-1]+re[:-1]))]
                if field:ref1.append(dict(split=sp,method=key,policy="original_f1",score=cutoff,tie=None))
                ties=[hashlib.sha256(("42|"+q["claim_id"]).encode()).hexdigest() for q in nli]
                for b in [.1,.2]:
                    ix=sorted(range(len(scores)),key=lambda i:(-scores[i],ties[i]))[int(len(scores)*b)-1]
                    row=dict(split=sp,method=key,score=scores[ix],tie=ties[ix])
                    if field:ref1.append(dict(row,policy=f"budget_{b:.2f}"))
                    else:ref5.append(dict(row,policy="validation_transferred",budget=b))
            csv(p2/"results/01_lexical/operating_points.csv",ref1)
            csv(p2/"results/05_label_type/operating_points.csv",ref5)
    for name,rows in [("claims",claims),("sources",sources),("responses",[])]:
        jsonl(root/f"data/processed/{name}.jsonl",rows)
    for name,d,files in [("original",root,[*rootpred.glob("*"),*(root/"data/processed").glob("*")]),
                         ("phase2",p2,list((p2/"results").rglob("*.csv")))]:
        (h/f"configs/{name}.sha256").write_text("".join(f"{sha(f)}  {f.relative_to(d)}\n" for f in files))
    p=Project(h)
    p.original_imports()
    return p

def main():
    with tempfile.TemporaryDirectory() as tmp:
        p=fixture(Path(tmp))
        for sp in ["val","test"]:
            exhaustive.run(p,sp,(fake,{"fixture":True}))
            stamp=p.stamp("04a_"+sp)
            initial=stamp.read_bytes()
            exhaustive.run(p,sp,(lambda *a: (_ for _ in ()).throw(AssertionError("unexpected inference")),{}))
            assert stamp.read_bytes()==initial
        retrieval.analyze(p)
        retrieval.silver(p)
        retrieval.manual(p)
        for stage in ["4a","4b","4c","4d"]:verify.audit(p,stage)
        def run(work,cfg):return measure_rep(p,work,cfg,FakeEngine)
        for boot in ["synthetic1","synthetic2","synthetic3"]:
            benchmark.bench(p,"cpu","primary",runner=run,hw={"device":"cpu"},boot=boot)
        benchmark.summary(p)
        verify.audit(p,"7")
        comp=pd.read_csv(p.bench/"matched_sessions.csv")
        assert comp.final_eligible.all() and (comp.matched_sessions==3).all()
        def never(*args):raise AssertionError("repeated a saved measurement")
        benchmark.bench(p,"cpu","primary",runner=never,hw={"device":"cpu"},boot="synthetic1")
        benchmark.bench(p,"cpu","primary",runner=lambda *a:dict(status="oom",message="synthetic"),
                        hw={"device":"cpu","different":"fixture"},boot="synthetic4")
        benchmark.summary(p)
        assert "oom" in set(pd.read_csv(p.bench/"repetition_status.csv").status)
        assert not pd.read_csv(p.bench/"matched_sessions.csv").final_eligible.all()
        with tempfile.TemporaryDirectory() as isolation:
            iso=fixture(Path(isolation))
            worker=iso.home/"scripts/bench_worker.py"
            old='result=measure_rep(p,read(job["workload"]),job["config"])'
            assert old in worker.read_text()
            worker.write_text(worker.read_text().replace(old,'from smoke import FakeEngine\n        result=measure_rep(p,read(job["workload"]),job["config"],FakeEngine)'))
            prev=os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"]=str(HOME/"tests")
            try:
                iso=Project(iso.home)
                benchmark.bench(iso,"cpu","primary",boot="fixture-vm",hw={"device":"cpu"})
                recs=[read(f) for f in iso.bench.glob("runs/*/*/*/rep_*.json")]
                assert len(recs)==18 and all(r["status"]=="ok" for r in recs)
                assert len({r["pid"] for r in recs})==18
                subprocess.run([sys.executable,str(iso.home/"scripts/run.py"),"preflight"],check=True)
            finally:
                if prev is None:os.environ.pop("PYTHONPATH",None)
                else:os.environ["PYTHONPATH"]=prev
        (p.root/"data/processed/claims.jsonl").write_text("tampered fixture")
        try:p.freeze()
        except ValueError:pass
        else:raise AssertionError("Changed frozen input accepted")
        print("PASS: end-to-end retrieval; restart; three simulated sessions; 18 isolated child processes; failure coverage.")
if __name__=="__main__":main()
