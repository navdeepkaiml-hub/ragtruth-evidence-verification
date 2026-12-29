"""Assemble reader-facing tables; retain provenance of previously recorded p-values."""
import pandas as pd
from audit import OUT,T,frame,csv,setup
def main():
    root=setup();p2=root/"corrected_experiments"
    d=frame(T/"operating_points.csv")
    base=frame(T/"baseline_policies.csv").query("unit=='claim'").copy()
    budget=base[base.policy.str.startswith("budget_")].copy();budget["policy"]=budget.policy.str[-4:].astype(float).map(str)
    budget["cohort"]="all";budget["n"]=18934
    cols=["cohort","method","policy","n","flagged","flagged_share","precision","recall","f1","tp","fp","fn","tn","fpr"]
    csv("review_budgets.csv",pd.concat([budget[cols],d[(d.cohort=="all")&(d.policy!="f1")][cols]],ignore_index=True))
    e=d[d.method.isin(["orig_unsup","all_unsup"])].copy()
    e["false_discovery_share"]=e.fp/(e.tp+e.fp);e["missed_positive_share"]=e.fn/(e.tp+e.fn)
    csv("error_summary.csv",e)
    old=frame(T/"interval_decisions.csv");old["evidence"]="recomputed paired source-bootstrap interval";old["decision"]=old.excludes_zero.map({True:"interval excludes zero",False:"interval includes zero"})
    holm=frame(T/"label_type_holm_saved.csv");holm["evidence"]="Phase 2 recorded values independently matched by scripts/label_tests.py";holm["decision"]=holm.criterion_met.map({True:"direction and Holm criterion met",False:"criterion unmet"})
    csv("statistical_decisions.csv",pd.concat([old,holm],ignore_index=True))
    raw=[]
    for unit in ["claim","response"]:
        for r in frame(root/f"results/tables/{unit}_level.csv").to_dict("records"):raw.append(dict(unit=unit,provenance="original recorded F1 thresholds and reports",**r))
    csv("original_results.csv",raw)
    rows=[
    ("Inspected test split","Original, Phase 2 and Phase 3 share the benchmark and earlier test findings informed follow-up questions.","Scope inferences to this internal replication; external evaluation remains open."),
    ("Source clustering","Claims within sources share text and generation conditions; source bootstrap conditions on fixed validation policies.","Report paired source intervals and denominators; inference does not include threshold-selection or training variability."),
    ("Label construction","Any overlap of an extracted sentence with an annotated span gives a positive claim.","A sentence may mix supported and unsupported facts; no token-level or complete atomic-fact conclusion."),
    ("Relevance standard","Global BART maximum is model-derived; lexical silver requires a content-token match. Human sheets are blank.","Report reference-specific hit and recall metrics, with eligible denominators."),
    ("Evidence completeness","All source-local units are present; source text need not contain sufficient facts or all outside world knowledge.","Quantify effects of expanding candidates under fixed source and verifier only."),
    ("Aggregation","Independent pair scores may miss joint evidence or reward irrelevant units; more candidates can increase spurious maxima.","Preserve both unsupported gains and the maximum-contradiction decline."),
    ("Metadata confounding","Task, generator and response properties predict labels without accessing evidence.","Treat as a shortcut diagnostic; causal origin unidentified."),
    ("Subgroup multiplicity","Phase 3 subtype and task intervals are pointwise; 36 mixed positives and 105 all-implicit positives.","No familywise exploratory subgroup claims; retain the Phase 2 Holm decisions."),
    ("Incomplete rankings","Archived MiniLM ranks stop after five. Multiple units can tie for maximum entailment.","Use MRR@5 and bounds, and separate structurally exhaustive QA."),
    ("Precision and differing workload","Archived rounded pair scores exhibit real numerical drift; transferred cutoffs flag different shares on test.","Supply fresh-top-five control, actual shares and shared-boundary comparisons."),
    ("Human error analysis","Two original 90-row diagnostic samples lack populated category and notes fields; Phase 3's 100 claims await review.","No qualitative category frequency, human relevance accuracy or agreement."),
    ("Cost","One T4 boot, zero cells with five successful repeats, no three-session comparisons.","Report descriptive instruments and incomplete counts only.")]
    csv("limitations.csv",pd.DataFrame(rows,columns=["limitation","evidence_or_mechanism","interpretation"]))
if __name__=="__main__":main()
