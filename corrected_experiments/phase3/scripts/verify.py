"""Independent checks on arrays, metrics, workload coverage and worker records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from core import Split, check, read, save, sha, signature


def verify_receipt(p,key):
    marker=p.stamp(key)
    check(marker.is_file(),f"Stage is pending: {key}")
    rec=read(marker)
    check(rec["stage"]==key and rec["code"]==p.code and rec["sha256"],f"Invalid receipt: {key}")
    for name,h in rec["sha256"].items():
        f=p.home/name
        check(f.is_file() and sha(f)==h,f"Output digest mismatch: {f}")
    return len(rec["sha256"])


def check_dense(p,sp,table=None):
    from collections import Counter
    d=Split(p,sp)
    pairs=overlap=0
    errors=[]
    max_errors=[]
    if table is not None:
        check(set(table.index)==set(d.nli) and table.index.is_unique,"4B claim membership mismatch")
    for sid in d.shards():
        with np.load(p.pred/sp/f"{sid}.npz",allow_pickle=False) as a:
            prob=a["prob"]
            claims=a["claim_id"].tolist()
            units=a["unit_idx"].tolist()
            expected=[q["claim_id"] for q in d.groups[sid]]
            check(claims==expected and units==[u["unit_idx"] for u in d.units(sid)] and
                a["source_id"].item()==sid and a["split"].item()==sp and
                a["classes"].tolist()==["contradiction","neutral","entailment"] and
                prob.dtype==np.float32 and prob.shape==(len(claims),len(units),3),f"Bad dense keys: {sid}")
            check(np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1 and
                  abs(prob.sum(axis=-1)-1).max()<=1e-5,"Bad probability triple")
            pairs+=len(claims)*len(units)
            for j,cid in enumerate(claims):
                orig=np.asarray(d.nli[cid]["per_unit"])
                ranked=orig[:,0].astype(int)
                old=orig[:,1:]
                fresh=prob[j,ranked,:].astype(float)
                errors.append(abs(old-fresh).ravel())
                max_errors.extend([abs(max(fresh[:,2])-d.nli[cid]["p_ent_max"]),
                                   abs(max(fresh[:,0])-d.nli[cid]["s_con"])])
                overlap+=len(ranked)
                if table is not None:
                    row=table.loc[cid]
                    e=prob[j,:,2].astype(float)
                    oracle=set(np.flatnonzero(e==max(e)))
                    target=[k for k,u in enumerate(ranked,1) if u in oracle]
                    actual=[row.all_unsup,row.fresh_top_unsup,row.entailment_gap,row.rr5,row.all_con,
                            row.top_con_at_best,row.all_con_at_best,row.orig_unsup,row.orig_con]
                    expected_metrics=[1-max(e),1-max(e[ranked]),max(e)-max(e[ranked]),1/min(target) if target else 0,
                        max(prob[j,:,0]),fresh[fresh[:,2].argmax(),0],prob[j,e.argmax(),0],
                        d.nli[cid]["s_unsup"],d.nli[cid]["s_con"]]
                    check(np.allclose(actual,expected_metrics,rtol=0,atol=1e-12),f"Independent score mismatch: {cid}")
    err=np.concatenate(errors)
    stored=read(p.retr/f"04a_{sp}_overlap.json")["rounded_components"]
    check(np.allclose([err.max(),err.mean()],[stored["max"],stored["mean"]],rtol=0,atol=1e-12),"Overlap audit mismatch")
    check(err.max()<=p.cfg["max_overlap_error"] and err.mean()<=p.cfg["mean_overlap_error"],"Drift gate failed")
    mx=np.asarray(max_errors)
    ref=read(p.retr/f"04a_{sp}_overlap.json")["full_precision_maxima"]
    check(np.allclose([mx.max(),mx.mean()],[ref["max"],ref["mean"]],rtol=0,atol=1e-12)
          and mx.max()<=p.cfg["max_overlap_error"] and mx.mean()<=p.cfg["mean_overlap_error"],"Maximum drift mismatch")
    return dict(claims=len(d.nli),pairs=pairs,overlapping_pairs=overlap,sources=len(d.groups))


def verify_validation_boundaries(p, val):
    # Independently enumerate positive F1 maxima in ascending threshold order.
    import hashlib
    rules=read(p.retr/"validation_policies.json")
    keys=[hashlib.sha256(f"{p.cfg['seed']}|{cid}".encode()).hexdigest() for cid in val.index]
    for method,policies in rules.items():
        bins=val.groupby(method).y.agg(["sum","size"]).sort_index(ascending=False)
        tp=bins["sum"].cumsum().astype(int)
        den=bins["size"].cumsum()+int(val.y.sum())
        f1=2*tp/den
        # Compare achieved F1 to the optimum, allowing round-off in PR-curve arithmetic.
        cutoff=policies["f1"]["score"]
        flags=val[method]>=cutoff
        achieved=2*int((flags & val.y.astype(bool)).sum())/(flags.sum()+val.y.sum())
        check(abs(achieved-max(f1))<1e-12,"Validation F1 rule differs")
        order=sorted(range(len(val)),key=lambda j:(-val[method].iat[j],keys[j]))
        for budget in p.cfg["budgets"]:
            last=int(len(val)*budget)-1
            rule=policies[str(budget)]
            if last<0:
                check(rule["score"] is None,"Empty budget boundary differs")
            else:
                j=order[last]
                check(abs(rule["score"]-val[method].iat[j])<1e-12 and rule["tie"]==keys[j],
                      f"Validation budget rule differs for {method}")


def validate_tables(p,sp,d):
    rules=read(p.retr/"validation_policies.json")
    groups={"all":d}
    groups.update({"task_"+str(t):s for t,s in d.groupby("task_type")})
    cf,bs=d.has_conflict.eq(1),d.has_baseless.eq(1)
    for n,mask in [("conflict_only",cf&~bs),("baseless_only",bs&~cf),("mixed",cf&bs),("all_implicit",d.all_implicit_true==1)]:
        groups["type_"+n]=d[(d.y==0)|((d.y==1)&mask)]
    count=0
    import hashlib
    for n,s in groups.items():
        base=p.retr/"tables"/f"04b_{sp}_{n}"
        tbl=pd.read_csv(str(base)+"_metrics.csv")
        ranks=pd.read_csv(str(base)+"_intervals.csv")
        y=s.y.to_numpy().astype(bool)
        keys=np.array([hashlib.sha256(f"{p.cfg['seed']}|{cid}".encode()).hexdigest() for cid in s.index])
        for method,policy in rules.items():
            score=s[method].to_numpy()
            for tag,rule in policy.items():
                cut=rule["score"]
                if tag=="f1": f=score>=cut
                elif cut is None: f=np.zeros(len(score),bool)
                else:f=(score>cut)|((score==cut)&(keys<=rule["tie"]))
                row=tbl[(tbl.method==method)&(tbl.policy==tag)].iloc[0]
                check([int((f&y).sum()),int((f&~y).sum()),int((~f&y).sum()),int((~f&~y).sum())]==
                      [row.tp,row.fp,row.fn,row.tn],"Confusion counts differ")
                count+=1
            if len(np.unique(y))==2:
                for metric,fn in [("ap",average_precision_score),("roc_auc",roc_auc_score)]:
                    estimate=ranks[(ranks.comparison==method)&(ranks.metric==metric)].iloc[0].estimate
                    check(abs(fn(y,score)-estimate)<1e-12,"Ranking metric differs")
    return count


def check_benchmark(p):
    from benchmark import summary_binding
    checked=0
    metas=sorted((p.bench/"runs").glob("*/*/session.json"))
    check(metas,"No benchmark records yet")
    for meta in metas:
        m=read(meta)
        device=m["hardware"]["device"]
        work=p.bench/f"workload_{device}.json"
        check(sha(work)==m["workload_sha256"] and signature(m["boot_id"])[:20]==m["session"],"Benchmark provenance mismatch")
        data=read(work)
        d=Split(p,"test")
        ids=set(data["sources"])
        wanted={q["claim_id"] for sid in ids for q in d.groups[sid]}
        check(len(wanted)==len(data["claims"]) and wanted=={q["claim_id"] for q in data["claims"]},"Missing workload claims")
        check(len(ids)==p.cfg["gpu_sources" if device=="cuda" else "cpu_sources"],"Workload size mismatch")
        for q in data["claims"]:
            check(q["top"]==d.sim[q["claim_id"]]["topk_unit_idx"],"Fixed evidence changed")
        paircount=sum(len(q["top"]) for q in data["claims"])
        for record in meta.parent.glob("*/rep_*.json"):
            r=read(record)
            if r["status"] in ("interrupted","interrupted_or_running"): continue
            verify_receipt(p,f"07/{m['cohort']}/{m['session']}/{record.parent.name}/{r['rep']}")
            if r["status"]!="ok": continue
            system=r["config"]["system"]
            expected_params={"minilm":{"minilm"},"bart":{"bart"},"pipeline":{"minilm","bart"}}[system]
            check(set(r["model_parameters"])==expected_params and r["claims"]==len(wanted)
                  and r["nli_pairs"]==(0 if system=="minilm" else paircount),"System workload mismatch")
            times=[u["seconds"] for u in r["units"]]
            check(np.isclose(sum(times),r["timed_seconds"]) and np.isclose(r["claims"]/sum(times),r["claims_per_s"])
                  and np.isclose(np.median(times)*1000,r["median_ms"]),"Invalid throughput or latency")
            checked+=1
    eligible=0
    if p.stamp("07_summary").exists():
        verify_receipt(p,"07_summary")
        check(p.valid("07_summary",summary_binding(p)),"Benchmark summary is stale; rerun bench-summary")
        tbl=pd.read_csv(p.bench/"matched_sessions.csv")
        for r in tbl.itertuples():
            selected=[m for m in metas if read(m)["cohort"]==r.cohort]
            valid_sessions=set()
            for m in selected:
                complete=True
                for system in ("minilm","bart","pipeline"):
                    cell=f"{r.regime}_{system}_{r.precision}_b{r.batch}"
                    for i in range(1,p.cfg["reps"]+1):
                        path=m.parent/cell/f"rep_{i}.json"
                        if not path.exists() or read(path)["status"]!="ok":complete=False;break
                if complete:valid_sessions.add(read(m)["boot_id"])
            check(len(valid_sessions)==r.matched_sessions and bool(r.final_eligible)==
                  (len(valid_sessions)>=p.cfg["sessions"]),"Invalid final claim eligibility")
        eligible=int(tbl.final_eligible.sum())
    return dict(successful_worker_records=checked,final_eligible_system_rows=eligible)


def audit(p,stage):
    result={"frozen_inputs":p.freeze(),"stage":stage}
    if stage in ("4a","4b"):
        for sp in ("val","test"):
            verify_receipt(p,"04a_"+sp)
            tbl=None
            if stage=="4b":
                verify_receipt(p,"04b")
                tbl=pd.read_csv(p.retr/f"claim_scores_{sp}.csv",float_precision="round_trip",dtype={"claim_id":str}).set_index("claim_id")
                if sp=="val": verify_validation_boundaries(p,tbl)
                result[sp+"_policy_rows"]=validate_tables(p,sp,tbl)
            result[sp]=check_dense(p,sp,tbl)
    elif stage=="4c":
        verify_receipt(p,"04c")
        for sp in ("val","test"):
            d=Split(p,sp)
            df=pd.read_csv(p.retr/f"silver_claims_{sp}.csv",dtype={"claim_id":str},keep_default_na=False)
            check(set(df.claim_id)==set(d.sim) and df.claim_id.is_unique,"Silver claim mapping differs")
            from importlib import import_module
            tokenize=import_module("01_lexical_baselines").tokens
            claims={q["claim_id"]:q for qs in d.groups.values() for q in qs}
            evidence={sid:[set(tokenize(u["text"])) for u in d.units(sid)] for sid in d.groups}
            for row in df.itertuples():
                silver=set(map(int,str(row.silver_unit_ids).split())) if row.silver_unit_ids!="" else set()
                q=claims[row.claim_id]
                words=set(tokenize(q["text"]))
                expected={i for i,doc in enumerate(evidence[q["source_id"]]) if words and
                          len(doc.intersection(words))/len(words)>=.5}
                check(silver==expected,"Silver unit membership differs")
                top=d.sim[row.claim_id]["topk_unit_idx"]
                check(row.n_silver==len(silver) and [len(silver.intersection(top[:k])) for k in (1,3,5)]==
                      [row.hits1,row.hits3,row.hits5],"Silver counts differ")
    elif stage=="4d":
        verify_receipt(p,"04d")
        folder=p.retr/"annotation"
        d=Split(p,"test")
        keys=pd.read_csv(folder/"private_key.csv",dtype=str)
        units=pd.read_csv(folder/"units.csv")
        claims=pd.read_csv(folder/"claims.csv")
        check(len(keys)==p.cfg["annotation_claims"] and keys.source_id.is_unique and keys.review_id.is_unique
              and set(keys.review_id)==set(claims.review_id),"Manual sheet IDs differ")
        check(units.relevance.isna().all() and claims.judgment.isna().all(),"Review the untouched sampling sheets")
        for k in keys.itertuples():
            check(any(q["claim_id"]==k.claim_id and q["y"]==0 for q in d.groups[k.source_id]),"Unsupported selection")
            sub=units[units.review_id==k.review_id]
            check(sorted(sub.unit_id)==list(range(len(d.units(k.source_id)))),"Incomplete annotation units")
    elif stage=="7": result["benchmark"]=check_benchmark(p)
    result["status"]="verified"
    p.freeze()
    dst=p.logs/f"independent_{stage}.json"
    save(dst,result)
    p.record("audit_"+stage,[dst])
    print(json.dumps(result,indent=2))

