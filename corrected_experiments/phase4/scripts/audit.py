"""Read-only reconstruction from processed examples, original predictions and dense NumPy shards."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import precision_recall_curve

OUT=Path(__file__).resolve().parents[1]
T=OUT/"tables"
def setup():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=OUT.parents[1])
    return p.parse_args().root.resolve()
def read(p):return json.loads(p.read_text())
def lines(p):
    with p.open() as f:
        for l in f:
            if l.strip(): yield json.loads(l)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check(b,msg):
    if not b:raise ValueError(str(msg))
def indexed(records,key):
    d={}
    for r in records:
        k=r[key];check(k not in d,("duplicate",k));d[k]=r
    return d
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12,equal_nan=True)
def words(s):return {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}",s) if w.lower() not in ENGLISH_STOP_WORDS}
def csv(name,rows):pd.DataFrame(rows).to_csv(T/name,index=False,float_format="%.17g")
def frame(p):return pd.read_csv(p,dtype={"source_id":str,"claim_id":str},float_precision="round_trip")
def ties(ids):return np.array([hashlib.sha256(("42|"+str(i)).encode()).hexdigest() for i in ids])
def actions(s,ids,v):
    x=np.asarray(s);return x>=v["score"] if v["tie"] is None else ((x>v["score"])|((x==v["score"])&(ties(ids)<=v["tie"])))
def integrity(root,p3):
    checks={}
    for manifest,base in [(p3/"configs/original.sha256",root),(p3/"configs/phase2.sha256",p3.parent),(p3/"RELEASE.sha256",p3),(p3/"phase3_retrieval_benchmark.zip.sha256",p3)]:
        entries=[s.split(None,1) for s in manifest.read_text().splitlines() if s]
        for h,name in entries:check(sha(base/name.strip())==h,name)
        checks[manifest.name]=len(entries)
    cache={};receipts=0
    for f in (p3/"checkpoints").rglob("complete.json"):
        rec=read(f)
        for n,h in rec["sha256"].items():
            if n not in cache:cache[n]=sha(p3/n)
            check(cache[n]==h,n)
        receipts+=1
    return dict(manifests=checks,phase3_receipts=receipts,distinct_receipted_files=len(cache))
def reconstruct(root,p3,sp,claims,sources):
    pred=root/"results/predictions"
    datasets=[indexed(lines(pred/f"{method}_{sp}.jsonl"),"claim_id") for method in ["nli","similarity"]]
    nli,sim=datasets
    selected={k:v for k,v in claims.items() if v["split"]==sp}
    ids=set(selected)
    check(ids==set(nli)==set(sim),sp)
    shards={f.stem:f for f in (p3/"predictions_new"/sp).glob("*.npz")}
    check(set(shards)=={q["source_id"] for q in selected.values()},"source membership")
    output=[];silver=[];seen=set();errs=[];maxerrs=[];total=0
    for sid,path in sorted(shards.items()):
        src=sources[sid];units=src["units"];doc=[words(u["text"]) for u in units]
        check(src["split"]==sp and [v["unit_idx"] for v in units]==list(range(len(units))),sid)
        with np.load(path,allow_pickle=False) as z:
            prob=z["prob"];qids=z["claim_id"].tolist()
            check(z["source_id"].item()==sid and z["split"].item()==sp and z["classes"].tolist()==["contradiction","neutral","entailment"] and z["unit_idx"].tolist()==list(range(len(units))),sid)
            check(prob.dtype==np.float32 and prob.shape==(len(qids),len(units),3) and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1 and abs(prob.sum(-1)-1).max()<=1e-5,sid)
        for cid,v in zip(qids,prob.astype(float)):
            q=selected[cid];old=nli[cid];sm=sim[cid];ix=np.array(sm["topk_unit_idx"]);raw=np.array(old["per_unit"])
            check(cid not in seen and old["source_id"]==sm["source_id"]==q["source_id"]==sid and len(set(ix))==len(ix)==min(5,len(units)) and np.array_equal(raw[:,0],ix),cid)
            seen.add(cid);total+=len(v)
            ent=v[:,2];mx=ent.max();top=v[ix];hit=np.flatnonzero(top[:,2]==mx);rank=1+hit[0] if len(hit) else np.nan
            k=len(ix);u=len(v);rr=1/rank if len(hit) else 0
            errs.extend(np.abs(top-raw[:,1:]).ravel())
            maxerrs.extend([abs(top[:,0].max()-old["s_con"]),abs(top[:,2].max()-old["p_ent_max"])])
            rec={key:q[key] for key in ["claim_id","source_id","task_type","y","has_conflict","has_baseless","all_implicit_true"]}
            rec.update(n_units=u,top_count=k,best_unit_idx=ent.argmax(),best_ties=(ent==mx).sum(),first_observed_rank=rank,
                hit1=rank<=1,hit3=rank<=3,hit5=rank<=5,rr5=rr,rr_lower=rr or 1/u,rr_upper=rr or 1/(k+1),entailment_gap=mx-top[:,2].max(),
                orig_unsup=old["s_unsup"],all_unsup=1-mx,fresh_top_unsup=1-top[:,2].max(),orig_con=old["s_con"],all_con=v[:,0].max(),fresh_top_con=top[:,0].max(),
                orig_con_at_best=raw[raw[:,3].argmax(),1],top_con_at_best=top[top[:,2].argmax(),0],all_con_at_best=v[ent.argmax(),0],orig_con_at_top1=raw[0,1],fresh_con_at_top1=top[0,0])
            close(1-old["p_ent_max"],old["s_unsup"]);output.append(rec)
            query=words(q["text"]);gold={j for j,ds in enumerate(doc) if query and 2*len(ds&query)>=len(query)}
            silver.append(dict(claim_id=cid,task=q["task_type"],empty=not query,n_silver=len(gold),silver_unit_ids=" ".join(map(str,sorted(gold))),**{f"hits{i}":len(gold&set(ix[:i])) for i in (1,3,5)}))
    check(seen==ids,sp)
    ret=p3/"results/04_retrieval"
    d=pd.DataFrame(output).set_index("claim_id").sort_index()
    saved=frame(ret/f"claim_scores_{sp}.csv").set_index("claim_id").sort_index()
    check(d.index.equals(saved.index) and set(d)==set(saved),"saved score membership")
    for c in d:
        if c in ("task_type","source_id"):check(np.array_equal(d[c],saved[c]),c)
        else:close(d[c].astype(float),saved[c].astype(float))
    sv=pd.DataFrame(silver).set_index("claim_id").sort_index()
    obs=pd.read_csv(ret/f"silver_claims_{sp}.csv",keep_default_na=False,dtype={"claim_id":str,"silver_unit_ids":str}).set_index("claim_id").sort_index()
    for c in sv:check(np.array_equal(sv[c],obs[c]),c)
    summary=[]
    for task,g in [("all",sv),*sv.groupby("task")]:
        pos=g[g.n_silver>0]
        for k in (1,3,5):
            summary.append(dict(split=sp,task=task,k=k,n=len(g),eligible=len(pos),empty_query=g["empty"].sum(),nonempty_no_silver=((~g["empty"])&(g.n_silver==0)).sum(),macro_recall=(pos[f"hits{k}"]/pos.n_silver).mean(),micro_recall=pos[f"hits{k}"].sum()/pos.n_silver.sum()))
    overlaps={}
    for key,errors in [("rounded_components",errs),("full_precision_maxima",maxerrs)]:
        a=np.array(errors);stats=dict(n=len(a),mean=a.mean(),max=a.max(),p95=np.quantile(a,.95),p99=np.quantile(a,.99))
        for m,x in stats.items():close(x,read(ret/f"04a_{sp}_overlap.json")[key][m])
        check(stats["mean"]<=.001 and stats["max"]<=.02,key);overlaps[key]=stats
    return d,summary,dict(claims=len(d),pairs=total,sources=len(shards),overlap=overlaps)
def main():
    root=setup();p3=root/"corrected_experiments/phase3";ret=p3/"results/04_retrieval"
    T.mkdir(parents=True,exist_ok=True);(OUT/"logs").mkdir(exist_ok=True)
    log=integrity(root,p3)
    src=indexed(lines(root/"data/processed/sources.jsonl"),"source_id")
    claims=indexed(lines(root/"data/processed/claims.jsonl"),"claim_id")
    by={k:{v["source_id"] for v in claims.values() if v["split"]==k} for k in ["train","val","test"]}
    check(all(not by[a]&by[b] for a,b in [("train","val"),("train","test"),("val","test")]),"source leakage")
    silver=[];rules=read(ret/"validation_policies.json")
    for sp in ("val","test"):
        d,s,log[sp]=reconstruct(root,p3,sp,claims,src);silver.extend(s)
        if sp=="val":
            for name,pol in rules.items():
                pr,rc,th=precision_recall_curve(d.y,d[name])
                opt=th[np.argmax(2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-15))]
                close(opt,pol["f1"]["score"])
                keys=ties(d.index);order=np.lexsort((keys,-d[name].to_numpy()))
                for b in ["0.1","0.2"]:
                    i=order[int(len(d)*float(b))-1];close(d[name].iloc[i],pol[b]["score"]);check(keys[i]==pol[b]["tie"],name)
        else:csv("audited_claim_scores.csv",d.reset_index())
    sv=pd.DataFrame(silver);saved=frame(ret/"silver_summary.csv")
    for row in sv.itertuples():
        m=saved[(saved.split==row.split)&(saved.task==row.task)&(saved.k==row.k)].iloc[0]
        for c in sv.columns[3:]:close(m[c],getattr(row,c))
    csv("silver_recall.csv",sv);log["verified_validation_policies"]=len(rules)*3
    for stage in ("4a","4b","4c","4d"):
        log["saved_audit_"+stage]=read(p3/"logs"/f"independent_{stage}.json")["status"]
    a=ret/"annotation";key=frame(a/"private_key.csv");annotation=frame(a/"claims.csv");units=frame(a/"units.csv")
    check(len(key)==len(annotation)==100 and key.review_id.is_unique and key.source_id.is_unique and annotation.judgment.isna().all() and units.relevance.isna().all(),"annotation sheets")
    for row in key.itertuples():
        q=claims[row.claim_id];check(q["source_id"]==row.source_id and q["y"]==0 and q["split"]=="test" and sorted(units[units.review_id==row.review_id].unit_id)==list(range(len(src[row.source_id]["units"]))),"annotation membership")
    log["annotation_blank_claims"]=len(key)
    (OUT/"logs/integrity.json").write_text(json.dumps(log,indent=2))
    print(json.dumps(log,indent=2))
if __name__=="__main__":main()
