"""CPU-only inventory. Never imports benchmark workers, loads weights or queries CUDA."""
import itertools
from collections import Counter
import numpy as np
from audit import OUT, T, setup, read, sha, frame, csv, check, close, lines

def main():
    root=setup();p=root/"corrected_experiments/phase3";b=p/"results/07_benchmark"
    rows=[];cells=[];metas=list((b/"runs").glob("*/*/session.json"));work=read(b/"workload_cuda.json")
    ids=set(work["sources"]);qs={q["claim_id"]:q for q in work["claims"]}
    should={q["claim_id"]:q for q in lines(root/"data/processed/claims.jsonl") if q["source_id"] in ids}
    check(set(should)==set(qs) and len(qs)==len(work["claims"]) and len(ids)==40 and all(q["split"]=="test" for q in should.values()),"benchmark sample")
    for row in lines(root/"results/predictions/similarity_test.jsonl"):
        if row["claim_id"] in qs:check(qs[row["claim_id"]]["top"]==row["topk_unit_idx"],"retrieval")
    for meta in metas:
        m=read(meta);boot=m["boot_id"];cohort=m["cohort"];ss=m["session"]
        for prec,batch,sys,reg in itertools.product(["fp32","fp16"],[1,8,32,128],["minilm","bart","pipeline"],["cold","source","offline"]):
            cell=f"{reg}_{sys}_{prec}_b{batch}";summary=Counter()
            for rep in range(1,6):
                path=meta.parent/cell/f"rep_{rep}.json";cp=p/"checkpoints/07"/cohort/ss/cell/str(rep)
                r=read(path) if path.exists() else {"status":"missing"}
                s=r["status"];summary[s]+=1
                item=dict(cohort=cohort,boot=boot,session=ss,cell=cell,precision=prec,batch=batch,system=sys,regime=reg,rep=rep,status=s,checkpoint=(cp/"complete.json").exists())
                if s=="ok":
                    ck=read(cp/"complete.json");check(ck["sha256"][str(path.relative_to(p))]==sha(path),"worker receipt")
                    check(r["workload_sha256"]==sha(b/"workload_cuda.json") and r["session"]==ss and r["config"]["system"]==sys,"mixed runs")
                    check(r["claims"]==len(qs) and r["nli_pairs"]==(0 if sys=="minilm" else sum(len(v["top"]) for v in qs.values())),"counts")
                    close(r["timed_seconds"],sum(v["seconds"] for v in r["units"]))
                    item.update(timed_s=r["timed_seconds"],load_s=r["load_seconds"],claims_s=r["claims_per_s"],median_ms=r["median_ms"],pid=r["pid"],
                                order_match=r["retrieval_order_matches"]/len(qs))
                rows.append(item)
            cells.append(dict(cohort=cohort,session=ss,cell=cell,successful=summary["ok"],missing=summary["missing"],interrupted=summary["interrupted_or_running"]+summary["interrupted"],terminal_failed=sum(summary[k] for k in summary if k not in ["ok","missing","interrupted","interrupted_or_running"]),eligible_within_session=summary["ok"]==5))
    import pandas as pd
    d=pd.DataFrame(rows);sv=frame(b/"repetition_status.csv")
    by=["session","regime","system","precision","batch","rep"]
    check(d.set_index(by).status.sort_index().equals(sv.set_index(by).status.sort_index()),"saved status differs")
    check(not frame(b/"matched_sessions.csv").final_eligible.any(),"unexpected eligible comparison")
    csv("benchmark_repetitions.csv",d);csv("benchmark_status.csv",cells)
    ok=d[d.status=="ok"].copy();ok["observed_seconds"]=ok.timed_s+ok.load_s
    per=ok.groupby("cell").observed_seconds.median()
    # Two unobserved cells borrow the same system/regime/batch where available, then the matched regime/system median.
    full=0;imputed=[]
    for cell,g in d.groupby("cell"):
        if cell in per:t=per[cell]
        else:
            r=g.iloc[0];tmp=ok[(ok.system==r.system)&(ok.regime==r.regime)]
            same=tmp[tmp.batch==r.batch];t=(same if len(same) else tmp).observed_seconds.median();imputed.append(cell)
        full+=5*t
    report=dict(sessions=len(metas),boots=len(set(d.boot)),cohorts=len(set(d.cohort)),expected_cells_per_session=72,expected_reps_per_session=360,
                 statuses=d.status.value_counts().to_dict(),complete_cells=sum(c["eligible_within_session"] for c in cells),required_sessions=3,
                 expected_three_session_reps=1080,completed_reps=len(ok),never_started_sessions=3-len(metas),
                 hours_load_plus_timed_one_full=full/3600,hours_if_original_boot_resumable=(3*full-ok.observed_seconds.sum())/3600,
                 hours_three_fresh=3*full/3600,imputed_cells=imputed,claims=len(qs),nli_pairs=sum(len(v["top"]) for v in qs.values()),
                 historical_attempts=len(list((b/"runs").glob("*/*/*/attempts/*.json"))),checkpoint_files=sum(f.is_file() for f in (p/"checkpoints/07").rglob("*")))
    import json
    (OUT/"logs/benchmark.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
