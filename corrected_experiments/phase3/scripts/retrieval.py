"""CPU evaluation of dense NLI matrices and archived MiniLM rankings."""
import importlib
from collections import defaultdict

import numpy as np
import pandas as pd

from core import Split, check, csv, read, save, sha, stratified
from exhaustive import source_path, validate

METHODS = ["orig_unsup", "fresh_top_unsup", "all_unsup", "orig_con", "fresh_top_con", "all_con",
           "orig_con_at_best", "top_con_at_best", "all_con_at_best", "orig_con_at_top1", "fresh_con_at_top1"]
PAIRS = [("all_unsup", "orig_unsup"), ("all_unsup", "fresh_top_unsup"),
         ("all_con", "orig_con"), ("all_con", "fresh_top_con"),
         ("all_con_at_best", "orig_con_at_best"), ("all_con_at_best", "top_con_at_best"),
         ("all_con_at_best", "all_unsup"), ("all_con_at_best", "fresh_con_at_top1")]


def claim_scores(data, q, matrix):
    cid = q["claim_id"]
    original = data.nli[cid]
    top = np.asarray(data.sim[cid]["topk_unit_idx"])
    ent = matrix[:, 2].astype(float)
    best = ent.max()
    matches = ent[top] == best
    hits = np.flatnonzero(matches)
    rank = int(hits[0])+1 if len(hits) else None
    truncated = 1/rank if rank else 0.
    tbest = top[np.argmax(ent[top])]
    old = np.asarray(original["per_unit"])
    return dict(claim_id=cid, source_id=q["source_id"], task_type=q["task_type"], y=q["y"],
                has_conflict=q["has_conflict"], has_baseless=q["has_baseless"], all_implicit_true=q["all_implicit_true"],
                n_units=len(ent), top_count=len(top), best_unit_idx=int(ent.argmax()), best_ties=int((ent==best).sum()),
                first_observed_rank=rank, hit1=bool(matches[:1].any()), hit3=bool(matches[:3].any()),
                hit5=bool(matches.any()), rr5=truncated, rr_lower=truncated if rank else 1/len(ent),
                rr_upper=truncated if rank else 1/(len(top)+1), entailment_gap=best-ent[top].max(),
                orig_unsup=original["s_unsup"], fresh_top_unsup=1-ent[top].max(), all_unsup=1-best,
                orig_con=original["s_con"], fresh_top_con=matrix[top,0].max(), all_con=matrix[:,0].max(),
                orig_con_at_best=old[old[:,3].argmax(),1], top_con_at_best=matrix[tbest,0],
                all_con_at_best=matrix[ent.argmax(),0], orig_con_at_top1=old[0,1], fresh_con_at_top1=matrix[top[0],0])


def frame(p, split):
    d = Split(p, split)
    rows = []
    for sid in d.shards():
        matrix = validate(source_path(p, split, sid), d, sid)
        rows.extend(claim_scores(d, q, matrix[i]) for i, q in enumerate(d.groups[sid]))
    return pd.DataFrame(rows).set_index("claim_id")


def policies(p, val):
    from common.stats import budget_fit, f1_threshold, ties
    cfg = p.cfg
    rules = {}
    frozen = pd.read_csv(p.phase2/"results/01_lexical/operating_points.csv", float_precision="round_trip")
    # The relevance-aware original comparator has budget boundaries in Experiment 5.
    label = pd.read_csv(p.phase2/"results/05_label_type/operating_points.csv", float_precision="round_trip")
    keys = ties(val.index, cfg["seed"])
    for name in METHODS:
        rules[name] = {"f1": dict(score=f1_threshold(val.y,val[name]),tie=None)}
        for b in cfg["budgets"]:
            rules[name][str(b)] = budget_fit(val[name],keys,b)
        if name in ("orig_con", "orig_unsup", "orig_con_at_best", "orig_con_at_top1"):
            col = {"orig_con":"s_con","orig_unsup":"s_unsup","orig_con_at_best":"con_at_best","orig_con_at_top1":"con_at_top1"}[name]
            for tag, rule in rules[name].items():
                if name in ("orig_con_at_best","orig_con_at_top1"):
                    if tag == "f1":
                        continue
                    v = label[(label.split=="val") & (label.policy=="validation_transferred") &
                              (label.method==col) & (label.budget==float(tag))].iloc[0]
                else:
                    pol = "original_f1" if tag=="f1" else f"budget_{float(tag):.2f}"
                    v = frozen[(frozen.split=="val") & (frozen.method==col) & (frozen.policy==pol)].iloc[0]
                check(abs(v.score-rule["score"]) < 1e-12 and (tag=="f1" or v.tie==rule["tie"]),
                      f"Frozen validation boundary differs: {name}/{tag}")
                rule["score"] = float(v.score)
    return rules


def actions(scores, keys, rule, tag):
    from common.stats import apply_budget
    return np.asarray(scores) >= rule["score"] if tag=="f1" else apply_budget(scores,keys,rule)


def cohorts(d):
    yield "all", d
    for task, group in d.groupby("task_type"):
        yield "task_"+task, group
    a,b = d.has_conflict.eq(1),d.has_baseless.eq(1)
    for n,mask in [("conflict_only",a&~b),("baseless_only",b&~a),("mixed",a&b),
                   ("all_implicit",d.all_implicit_true.eq(1))]:
        yield "type_"+n,d[d.y.eq(0) | (d.y.eq(1)&mask)]


def score_cohort(p, d, rules):
    from common.stats import clustered, counts, operating_intervals, ties
    cfg = p.cfg
    ids = ties(d.index,cfg["seed"])
    metrics, ci = [], []
    ranks = clustered(d.y,d.source_id,{m:(d[m],None) for m in METHODS},PAIRS,cfg)
    ci.extend(dict(policy="ranking",**r) for r in ranks if r["metric"] in ("ap","roc_auc"))
    for tag in rules[METHODS[0]]:
        flags = {m:actions(d[m],ids,rules[m][tag],tag) for m in METHODS}
        for m,f in flags.items():
            metrics.append(dict(method=m,policy=tag,positive_sources=d.loc[d.y.eq(1),"source_id"].nunique(),
                                **counts(d.y,f)))
        vals = operating_intervals(d.y,d.source_id,flags,PAIRS,cfg)
        ci.extend(dict(policy=tag,**r) for r in vals)
        # FPR is conditional on negatives. Keep all sources in the resampling universe.
        groups, inv = np.unique(d.source_id,return_inverse=True)
        rng = np.random.default_rng(cfg["seed"])
        draws = np.vstack([np.ones(len(groups)), *[np.bincount(rng.integers(len(groups),size=len(groups)),
                   minlength=len(groups)) for _ in range(cfg["bootstrap"])]])
        neg = d.y.eq(0).to_numpy()
        den = draws @ np.bincount(inv,weights=neg,minlength=len(groups))
        values = {}
        for m,f in flags.items():
            num = draws @ np.bincount(inv,weights=neg & f,minlength=len(groups))
            values[m] = np.divide(num,den,out=np.full(len(num),np.nan),where=den!=0)
        for m,n in PAIRS:
            values[m+" minus "+n] = values[m]-values[n]
        for m,arr in values.items():
            finite = arr[1:][np.isfinite(arr[1:])]
            lo,hi = np.quantile(finite,[.025,.975]) if len(finite) and len(groups)>1 else (np.nan,np.nan)
            ci.append(dict(policy=tag,comparison=m,metric="fpr",estimate=arr[0],ci_low=lo,ci_high=hi,
                           valid_draws=len(finite),draws=cfg["bootstrap"],n=len(d),sources=len(groups)))
    return metrics,ci


def analyze(p):
    from common.stats import ties
    for sp in ("val","test"):
        check(p.valid("04a_"+sp), f"Validated 4A {sp} completion required")
    binding = [sha(p.stamp("04a_"+sp)) for sp in ("val","test")]
    if p.valid("04b",binding): return
    val = frame(p,"val")
    rules = policies(p,val)
    rulepath = p.retr/"validation_policies.json"
    save(rulepath,rules)  # Persist before any test scoring in this stage.
    files = [rulepath]
    summaries,flips = [],[]
    for sp in ("val","test"):
        d = val if sp=="val" else frame(p,sp)
        output = p.retr/f"claim_scores_{sp}.csv"
        csv(output,d.reset_index())
        files.append(output)
        for group,sub in cohorts(d):
            stem = f"04b_{sp}_{group}"
            key = "04b_parts/"+stem
            tab,ints = (p.retr/"tables"/(stem+s) for s in ("_metrics.csv","_intervals.csv"))
            if not p.valid(key,binding):
                metrics,ci = score_cohort(p,sub,rules)
                csv(tab,metrics)
                csv(ints,ci)
                p.record(key,[tab,ints],binding)
            files.extend([tab,ints])
        strata = [("all",d)]
        for col in ["task_type","y"]:
            strata += [(f"{col}={v}",g) for v,g in d.groupby(col)]
        strata += [(f"full_top5={v}",g) for v,g in d.groupby(d.n_units <= 5)]
        for group,sub in strata:
            gap = sub.entailment_gap
            known = sub.first_observed_rank.notna() | sub.rr_lower.eq(sub.rr_upper)
            summaries.append(dict(split=sp,group=group,n=len(sub),sources=sub.source_id.nunique(),
                hit1=sub.hit1.mean(),hit3=sub.hit3.mean(),hit5=sub.hit5.mean(),mrr_at5=sub.rr5.mean(),
                known_rank_n=known.sum(),mrr_known_only=sub.loc[known,"rr_lower"].mean(),
                mrr_lower=sub.rr_lower.mean(),mrr_upper=sub.rr_upper.mean(),gap_mean=gap.mean(),
                gap_p50=gap.median(),gap_p95=gap.quantile(.95),gap_max=gap.max(),
                gap_above_01=(gap>.1).mean(),gap_above_05=(gap>.5).mean()))
            keys=ties(sub.index,p.cfg["seed"])
            for tag,rule in rules["fresh_top_unsup"].items():
                for mode,left,policy in [("same_boundary","fresh_top_unsup",rule),
                                         ("own_validation_policies","orig_unsup",rules["all_unsup"][tag])]:
                    before=actions(sub[left],keys,rules[left][tag],tag)
                    after=actions(sub.all_unsup,keys,policy,tag)
                    changed=before!=after
                    y=sub.y.to_numpy().astype(bool)
                    flips.append(dict(split=sp,group=group,policy=tag,comparison=mode,n=len(sub),
                        flips=changed.sum(),with_missed_best=(changed & ~sub.hit5).sum(),
                        corrected=(changed & (after==y)).sum(),introduced=(changed & (after!=y)).sum(),
                        new_flags=(~before & after).sum(),removed_flags=(before & ~after).sum()))
    for name,rows in [("retrieval_quality.csv",summaries),("decision_changes.csv",flips)]:
        out=p.retr/name
        csv(out,rows)
        files.append(out)
    p.freeze()
    p.record("04b",files,binding)


def silver(p):
    if p.valid("04c"): return
    tokens = importlib.import_module("01_lexical_baselines").tokens
    rows,summary,files = [],[],[]
    for sp in ("val","test"):
        d=Split(p,sp)
        rows=[]
        for sid in d.shards():
            docs=[set(tokens(u["text"])) for u in d.units(sid)]
            for q in d.groups[sid]:
                query=set(tokens(q["text"]))
                positive={i for i,doc in enumerate(docs) if query and 2*len(query & doc)>=len(query)}
                top=d.sim[q["claim_id"]]["topk_unit_idx"]
                rows.append(dict(split=sp,source_id=sid,claim_id=q["claim_id"],task=q["task_type"],
                                 empty=not query,n_silver=len(positive),silver_unit_ids=" ".join(map(str,sorted(positive))),
                                 **{f"hits{k}":len(positive.intersection(top[:k])) for k in [1,3,5]}))
        df=pd.DataFrame(rows)
        path=p.retr/f"silver_claims_{sp}.csv"
        csv(path,df)
        files.append(path)
        for group,sub in [("all",df),*df.groupby("task")]:
            valid=sub[sub.n_silver>0]
            for k in [1,3,5]:
                hits=valid[f"hits{k}"]
                summary.append(dict(split=sp,task=group,k=k,n=len(sub),eligible=len(valid),empty_query=sub["empty"].sum(),
                    nonempty_no_silver=((~sub["empty"]) & sub.n_silver.eq(0)).sum(),
                    macro_recall=(hits/valid.n_silver).mean(),micro_recall=hits.sum()/valid.n_silver.sum()
                    if len(valid) else None))
    path=p.retr/"silver_summary.csv"
    csv(path,summary)
    p.freeze()
    p.record("04c",files+[path])


def manual(p):
    if p.valid("04d"): return
    d=Split(p,"test")
    eligible={sid:[q for q in qs if q["y"]==0] for sid,qs in d.groups.items()}
    tasks=defaultdict(list)
    for sid,qs in eligible.items():
        if qs: tasks[qs[0]["task_type"]].append(sid)
    rng=np.random.default_rng(p.cfg["seed"])
    selected=stratified(tasks,p.cfg["annotation_claims"],p.cfg["seed"],balanced=True)
    claims,units,key=[],[],[]
    for i,sid in enumerate(rng.permutation(selected),1):
        choices=sorted(eligible[sid],key=lambda q:q["claim_id"])
        q=choices[rng.integers(len(choices))]
        rid=f"R{i:03d}"
        claims.append(dict(review_id=rid,task=q["task_type"],claim=q["text"],judgment="",joint_units="",notes="",reviewer=""))
        key.append(dict(review_id=rid,claim_id=q["claim_id"],source_id=sid,split="test"))
        for j in rng.permutation(len(d.units(sid))):
            u=d.units(sid)[j]
            units.append(dict(review_id=rid,unit_id=u["unit_idx"],evidence=u["text"],relevance="",notes=""))
    paths=[]
    for name,rows in [("claims",claims),("units",units),("private_key",key)]:
        path=p.retr/"annotation"/(name+".csv")
        csv(path,rows)
        paths.append(path)
    p.freeze()
    p.record("04d",paths)

