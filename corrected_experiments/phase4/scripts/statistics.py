"""Independent non-interpolated AP, tied ROC-AUC, fixed policies and paired source intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from audit import OUT,T,setup,frame,lines,read,check,close,csv,actions
def ranks(y,s):return dict(ap=average_precision_score(y,s),roc_auc=roc_auc_score(y,s))
def rates(y,f):
    y=np.asarray(y,bool);tp=(f&y).sum();fp=(f&~y).sum();fn=(~f&y).sum();tn=(~f&~y).sum()
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/y.sum(),f1=2*tp/(2*tp+fp+fn),fpr=fp/(tn+fp),flagged_share=f.mean(),flagged=f.sum())
def vectorized_div(a,b):return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b!=0)
def bootstrap(g,a,b,policies=None):
    ids,ix=np.unique(g.source_id,return_inverse=True);G=len(ids);rng=np.random.default_rng(42)
    weights=np.vstack([np.ones(G),*[np.bincount(rng.integers(G,size=G),minlength=G) for i in range(1000)]])
    y=np.array(g.y);out={}
    for m in (a,b):
        s=g[m].to_numpy();order=np.argsort(-s,kind="stable");last=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
        vals=[]
        for w in weights:
            pos=np.cumsum((w[ix]*y)[order])[last];neg=np.cumsum((w[ix]*(1-y))[order])[last]
            dp=np.diff(pos,prepend=0);dn=np.diff(neg,prepend=0)
            vals.append((np.sum(dp*pos/np.maximum(pos+neg,1))/pos[-1],np.sum(dn*(pos-dp/2))/(pos[-1]*neg[-1])) if pos[-1] and neg[-1] else (np.nan,np.nan))
        out[m]={("ranking",k):v for k,v in zip(["ap","roc_auc"],np.array(vals).T)}
        for tag,rule in (policies or {}).get(m,{}).items():
            f=actions(s,g.index,rule)
            agg=lambda v: weights@np.bincount(ix,weights=v,minlength=G)
            P,H,TP,N=agg(y),agg(f),agg(y*f),agg(np.ones(len(y)))
            for k,top,den in [("precision",TP,H),("recall",TP,P),("f1",2*TP,H+P),("fpr",H-TP,N-P),("flagged_share",H,N)]:
                out[m][tag,k]=vectorized_div(top,den)
    for name in (a,b,a+" minus "+b):
        for tag,k in out[a]:
            v=out[name][tag,k] if name in out else out[a][tag,k]-out[b][tag,k]
            finite=v[1:][np.isfinite(v[1:])]
            yield dict(comparison=name,policy=tag,metric=k,estimate=v[0],ci_low=np.quantile(finite,.025),ci_high=np.quantile(finite,.975),valid_draws=len(finite),sources=G)
def main():
    root=setup();p2=root/"corrected_experiments";r=p2/"phase3/results/04_retrieval"
    d=frame(T/"audited_claim_scores.csv").set_index("claim_id")
    rules=read(r/"validation_policies.json")
    cohorts={"all":d,**{"task_"+n:g for n,g in d.groupby("task_type")}}
    a,b=d.has_conflict==1,d.has_baseless==1
    for n,mask in [("conflict_only",a&~b),("baseless_only",b&~a),("mixed",a&b),("all_implicit",d.all_implicit_true==1)]:
        cohorts["type_"+n]=d[(d.y==0)|mask]
    intervals=[];point=[];op=[]
    for name,g in cohorts.items():
        saved=frame(r/"tables"/f"04b_test_{name}_intervals.csv").set_index(["comparison","policy","metric"])
        binary=frame(r/"tables"/f"04b_test_{name}_metrics.csv").set_index(["method","policy"])
        for m,pol in rules.items():
            rank=ranks(g.y,g[m]);point.append(dict(cohort=name,method=m,n=len(g),positives=g.y.sum(),sources=g.source_id.nunique(),**rank))
            for k,v in rank.items():close(v,saved.loc[(m,"ranking",k),"estimate"])
            for tag,rule in pol.items():
                metrics=rates(g.y,actions(g[m],g.index,rule))
                for k,v in metrics.items():close(v,binary.loc[(m,tag),k])
                op.append(dict(cohort=name,method=m,policy=tag,threshold=rule["score"],n=len(g),**metrics))
        for left,right in [("all_unsup","orig_unsup"),("all_unsup","fresh_top_unsup")]:
            for ci in bootstrap(g,left,right,rules):
                if ci["comparison"]==left and right=="fresh_top_unsup":continue
                old=saved.loc[(ci["comparison"],ci["policy"],ci["metric"])]
                close([ci[k] for k in ["estimate","ci_low","ci_high"]],old[["estimate","ci_low","ci_high"]].to_numpy(float))
                intervals.append(dict(cohort=name,**ci))
    p=pd.DataFrame(point)
    csv("retrieval_comparison.csv",p[p.cohort=="all"]);csv("task_results.csv",p[p.cohort.str.startswith("task_")]);csv("label_type_results.csv",p[p.cohort.str.startswith("type_")]);csv("operating_points.csv",op)
    Q=[];flips=[]
    strata={"all":d,**{"task_type="+k:v for k,v in d.groupby("task_type")},**{"y="+str(k):v for k,v in d.groupby("y")},**{"full_top5="+str(k):v for k,v in d.groupby(d.n_units<=5)}}
    reference=frame(r/"decision_changes.csv").query("split=='test'").set_index(["group","policy","comparison"])
    refq=frame(r/"retrieval_quality.csv").query("split=='test'").set_index("group")
    for n,g in strata.items():
        gap=g.entailment_gap
        q=dict(hit1=g.hit1.mean(),hit3=g.hit3.mean(),hit5=g.hit5.mean(),mrr_at5=g.rr5.mean(),mrr_lower=g.rr_lower.mean(),mrr_upper=g.rr_upper.mean(),gap_mean=gap.mean(),gap_above_01=(gap>.1).mean(),gap_above_05=(gap>.5).mean())
        for k,v in q.items():close(v,refq.loc[n,k])
        Q.append(dict(group=n,n=len(g),misses=(~g.hit5).sum(),gap_over_01=(gap>.1).sum(),gap_over_05=(gap>.5).sum(),**q))
        for tag in rules["all_unsup"]:
            for how,left,newrule in [("same_boundary","fresh_top_unsup","fresh_top_unsup"),("own_validation_policies","orig_unsup","all_unsup")]:
                before=actions(g[left],g.index,rules[left][tag]);after=actions(g.all_unsup,g.index,rules[newrule][tag]);diff=before!=after
                counts=dict(flips=diff.sum(),corrected=(diff&(after==g.y)).sum(),introduced=(diff&(after!=g.y)).sum(),with_missed_best=(diff&~g.hit5).sum(),new_flags=(after&~before).sum(),removed_flags=(before&~after).sum())
                for k,v in counts.items():close(v,reference.loc[(n,tag,how),k])
                flips.append(dict(group=n,policy=tag,comparison=how,n=len(g),**counts))
    csv("decision_changes.csv",flips);csv("retrieval_quality.csv",Q)
    baseline=[];budgets=[]
    for exp,unit,methods in [("01_lexical","claim",["s_sim","L1_all","L2_minilm","L3_bm25","L4_number_capital","s_con","s_unsup"]),("02_metadata","claim",["B1_logistic","B12345_boosting"]),("03_response_length","response",["length_logistic","length_plus_s_unsup","s_sim_max","s_con_max","s_unsup_max"])]:
        b=pd.DataFrame(lines(p2/"predictions_new"/exp/"scores_test.jsonl")).set_index(unit+"_id")
        if unit=="claim":
            check(set(b.index)==set(d.index),"baseline rows");check(np.array_equal(b.y,d.loc[b.index].y),"labels")
        for m in methods:
            baseline.append(dict(unit=unit,method=m,n=len(b),prevalence=b.y.mean(),**ranks(b.y,b[m])))
            for policy in [k for k in b if k.startswith(m+"__")]:
                budgets.append(dict(unit=unit,method=m,policy=policy.split("__")[1],**rates(b.y,b[policy].to_numpy(bool))))
        pairs={"01_lexical":[("s_sim","L1_all"),("s_unsup","L1_all")],"03_response_length":[("length_plus_s_unsup","length_logistic")]}.get(exp,[])
        for a,c in pairs:
            for ci in bootstrap(b,a,c):
                intervals.append(dict(cohort=exp,**ci))
    csv("baseline_comparison.csv",baseline);csv("baseline_policies.csv",budgets)
    ci=pd.DataFrame(intervals).drop_duplicates()
    csv("confidence_intervals.csv",ci)
    sel=ci[(ci.metric=="ap")&ci.comparison.str.contains(" minus ")&ci.cohort.isin(["all","01_lexical","03_response_length"])].copy()
    sel["criterion"]="pointwise paired 95% interval excludes zero"
    sel["excludes_zero"]=(sel.ci_low*sel.ci_high)>0
    csv("interval_decisions.csv",sel)
    csv("label_type_holm_saved.csv",frame(p2/"results/05_label_type/holm_contrasts.csv"))
    mainrows=[*baseline,*p[p.cohort=="all"].assign(unit="claim").to_dict("records")]
    csv("main_results.csv",mainrows)
if __name__=="__main__":main()
