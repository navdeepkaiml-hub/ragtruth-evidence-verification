"""Render ten figures from the independently audited claim data and archived baseline predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,roc_curve
from audit import OUT,T,setup,frame,lines,check
F=OUT/"figures";F.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left","axes.titleweight":"bold","figure.dpi":100})
colors=["#4d6577","#bf642c","#007885","#363b7b","#965572"]
def fig(title,x,y,size=(6.7,4.4)):
    f,ax=plt.subplots(figsize=size,layout="constrained");ax.set(title=title,xlabel=x,ylabel=y);ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True);return f,ax
def save(f,n):
    for typ in ("pdf","png"):f.savefig(F/(n+"."+typ),dpi=350,bbox_inches="tight")
    plt.close(f)
def main():
    root=setup();d=frame(T/"audited_claim_scores.csv").set_index("claim_id")
    for exp,cols in [("01_lexical",["s_sim","L1_all"]),("02_metadata",["B12345_boosting"])]:
        a=pd.DataFrame(lines(root/f"corrected_experiments/predictions_new/{exp}/scores_test.jsonl")).set_index("claim_id")
        check(set(a.index)==set(d.index),"unaligned curve data");d=d.join(a[cols])
    methods=dict(s_sim="MiniLM similarity",L1_all="Lexical coverage",orig_unsup="Top-5 NLI",all_unsup="Exhaustive NLI",B12345_boosting="Metadata boosting")
    from sklearn.metrics import average_precision_score
    f,ax=fig("Claim-level ranking on RAGTruth test","Average precision","",(6.7,3.7))
    vals=[average_precision_score(d.y,d[m]) for m in methods];bars=ax.barh(list(methods.values()),vals,color=colors)
    ax.bar_label(bars,fmt="%.3f",padding=4);ax.axvline(d.y.mean(),ls="--",color="#444",label="Prevalence 0.082");ax.set_xlim(0,.34);ax.legend(loc="lower right");save(f,"01_baselines")
    for mode in ("PR","ROC","risk"):
        x,y,t={"PR":("Recall","Precision","Precision–recall curves"),"ROC":("False-positive rate","True-positive rate","ROC curves"),"risk":("Share of claims retained","Positive share among retained claims","Selective risk and coverage")}[mode]
        f,ax=fig(t,x,y)
        for (m,label),c in zip(methods.items(),colors):
            if mode=="PR":
                p,r,_=precision_recall_curve(d.y,d[m]);ax.step(r[::-1],p[::-1],where="pre",c=c,lw=1.2,label=label)
            elif mode=="ROC":
                a,b,_=roc_curve(d.y,d[m]);ax.plot(a,b,c=c,lw=1.2,label=label)
            else:
                g=d.groupby(m,sort=True).y.agg(["sum","size"]).cumsum();ax.plot(g["size"]/len(d),g["sum"]/g["size"],c=c,lw=1.3,label=label)
        if mode=="ROC":ax.plot([0,1],[0,1],ls="--",c="#777",lw=.8)
        else:ax.axhline(d.y.mean(),ls="--",c="#777",lw=.8)
        ax.set_xlim(0,1);ax.set_ylim(bottom=0);ax.legend(fontsize=8,ncol=2);save(f,{"PR":"02_precision_recall","ROC":"03_roc","risk":"10_risk_coverage"}[mode])
    r=frame(T/"retrieval_comparison.csv").set_index("method");f,ax=fig("Evidence pool and NLI aggregation","Claim average precision","")
    names=["Unsupported","Maximum contradiction","Contradiction at best entailment"];y=np.arange(3)
    for offset,ms,c,label in [(-.17,["orig_unsup","orig_con","orig_con_at_best"],colors[0],"Archived top five"),(.17,["all_unsup","all_con","all_con_at_best"],colors[2],"All units")]:
        ax.barh(y+offset,r.loc[ms].ap,height=.32,color=c,label=label)
    ax.set_yticks(y,names);ax.legend();save(f,"04_evidence_pool")
    f,ax=fig("Tail of the entailment gap","Exhaustive minus top-five maximum entailment","Share of test claims above gap")
    for (name,g),c in zip([("All",d),*d.groupby("task_type")],colors):
        s=np.sort(g.entailment_gap);grid=np.linspace(0,1,1001);ax.plot(grid,1-np.searchsorted(s,grid,side="right")/len(s),label=name,c=c)
    ax.yaxis.set_major_formatter(mt.PercentFormatter(1));ax.legend();save(f,"05_entailment_gap")
    op=frame(T/"operating_points.csv");f,ax=fig("Validation-selected review policies","Policy and metric","Test share")
    labels=[];g=op[op.cohort=="all"].set_index(["method","policy"])
    for j,(m,c,label) in enumerate([("orig_unsup",colors[0],"Top five"),("all_unsup",colors[2],"Exhaustive")]):
        cols=["flagged_share","precision","recall"];vs=[g.loc[(m,k),v] for k in ["0.1","0.2"] for v in cols]
        ax.bar(np.arange(6)+(j-.5)*.35,vs,width=.35,color=c,label=label)
    ax.set_xticks(range(6),["10%\nFlagged","10%\nPrecision","10%\nRecall","20%\nFlagged","20%\nPrecision","20%\nRecall"]);ax.yaxis.set_major_formatter(mt.PercentFormatter(1));ax.legend();save(f,"06_review_budgets")
    for name,file,num in [("Positive label type","label_type_results","07_label_type"),("Task","task_results","08_task")]:
        g=frame(T/(file+".csv"));groups=g.cohort.unique();f,ax=fig(name+" and detection performance","Average precision","")
        for j,(m,c,label) in enumerate([("orig_unsup",colors[0],"Top five"),("all_unsup",colors[2],"Exhaustive")]):
            ax.barh(np.arange(len(groups))+(j-.5)*.36,g[g.method==m].set_index("cohort").loc[groups].ap,height=.36,color=c,label=label)
        ax.set_yticks(range(len(groups)),[v.split("_",1)[1].replace("_"," ") for v in groups]);ax.legend();save(f,num)
    g=frame(T/"confidence_intervals.csv");g=g[(g.comparison=="all_unsup minus orig_unsup")&(g.metric=="ap")]
    f,ax=fig("Exhaustive minus top-five average precision","Paired difference with 95% source-bootstrap interval","",(7.2,4.7))
    y=np.arange(len(g));ax.errorbar(g.estimate,y,xerr=[g.estimate-g.ci_low,g.ci_high-g.estimate],fmt="o",color=colors[2],capsize=3);ax.axvline(0,color="#555",ls="--");ax.set_yticks(y,[v.replace("type_","").replace("task_","").replace("_"," ") for v in g.cohort]);ax.invert_yaxis();save(f,"09_paired_intervals")
if __name__=="__main__":main()
