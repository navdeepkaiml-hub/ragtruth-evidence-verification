"""Recompute the three original two-sided source-level score-swap tests from audited scores."""
import numpy as np
from scipy.stats import rankdata
from audit import setup,frame,OUT,T,close,csv
def auc(y,s):
    k=y.sum()
    return (rankdata(s,method="average")[y].sum()-k*(k+1)/2)/(k*(len(y)-k))
def main():
    p=setup()/"corrected_experiments"
    d=frame(T/"audited_claim_scores.csv")
    original=frame(p/"results/05_label_type/holm_contrasts.csv")
    result=[]
    for r in original.itertuples():
        pos=(d.has_conflict.eq(1)&d.has_baseless.eq(0)) if r.group=="conflict_only" else (d.has_baseless.eq(1)&d.has_conflict.eq(0))
        g=d[d.y.eq(0)|pos];y=g.y.to_numpy(bool);a=g["orig_con_at_best" if r.comparison.startswith("con_at_best") else "orig_con"].to_numpy();b=g.orig_unsup.to_numpy()
        delta=auc(y,a)-auc(y,b);close(delta,r.test_delta)
        src,ix=np.unique(g.source_id,return_inverse=True)
        rng=np.random.default_rng(42);extreme=0
        for _ in range(1999):
            mask=rng.integers(0,2,size=len(src),dtype=np.int8)[ix].astype(bool)
            v=auc(y,np.where(mask,a,b))-auc(y,np.where(mask,b,a))
            extreme+=int(abs(v)>=abs(delta)-1e-14)
        raw=(extreme+1)/2000;close(raw,r.p_raw)
        result.append(dict(group=r.group,comparison=r.comparison,delta_roc_auc=delta,swaps=1999,extreme=extreme,p_raw=raw,expected_sign=r.expected_sign))
    order=np.argsort([r["p_raw"] for r in result]);prior=0
    for i,j in enumerate(order):
        r=result[j];prior=max(prior,min(1,r["p_raw"]*(3-i)));r["p_holm"]=prior
        r["criterion_met"]=prior<.05 and r["expected_sign"]!=0 and np.sign(r["delta_roc_auc"])==r["expected_sign"] and np.sign(original.iloc[j].val_delta)==r["expected_sign"]
        close(prior,original.iloc[j].p_holm);assert bool(original.iloc[j].criterion_met)==r["criterion_met"]
    csv("label_tests_recomputed.csv",result)
if __name__=="__main__":main()
