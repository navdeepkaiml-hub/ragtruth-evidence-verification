"""Compare five prespecified NLI scores at common claim review budgets."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.data import Dataset
from common.io_utils import STAGES, main, write
from common.stats import apply_budget, budget_fit, clustered, counts, holm, ties

SCORES = ["s_unsup", "s_con", "con_at_best", "con_at_top1", "margin_max"]
CONTRASTS = [("conflict_only", "con_at_best", 1), ("baseless_only", "con_at_best", -1),
             ("conflict_only", "s_con", 0)]


def derived(units):
    a = np.array(units)[:, 1:]
    best = a[np.argmax(a[:, 2])]
    return best[0], a[0, 0], (a[:, 0]-a[:, 2]).max(), ["contradicted", "neutral", "entailed"][best.argmax()]


def groups(df):
    conflict, baseless = df.has_conflict == 1, df.has_baseless == 1
    return {"conflict_only": conflict & ~baseless, "baseless_only": baseless & ~conflict,
            "mixed": conflict & baseless, "all_implicit_true": (df.y == 1) & (df.all_implicit_true == 1)}


def swap_p(y, g, a, b, cfg):
    # Each swap moves all observations of a sampled source together.
    _, ix = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    diff = roc_auc_score(y, a)-roc_auc_score(y, b)
    extreme = 0
    for _ in range(cfg["swaps"]):
        swap = rng.integers(2, size=ix.max()+1, dtype=np.int8)[ix].astype(bool)
        d = roc_auc_score(y, np.where(swap, b, a))-roc_auc_score(y, np.where(swap, a, b))
        extreme += abs(d) >= abs(diff)-1e-14
    return (1+extreme)/(1+cfg["swaps"])


def experiment(run):
    ds = Dataset(run.root)
    cfg = run.cfg
    frames = {sp: ds.scored(sp) for sp in ("val", "test")}
    decisions, auc, recalls, three, deltas = [], [], [], [], {}
    for split, df in frames.items():
        df[["con_at_best", "con_at_top1", "margin_max", "category"]] = pd.DataFrame(
            df.per_unit.map(derived).tolist(), index=df.index)
        truth = np.select(list(groups(df).values())[:3], ["conflict_only", "baseless_only", "mixed"],
                          default=np.where(df.y == 0, "clean", "other_positive"))
        for truth_name in ["clean", "baseless_only", "conflict_only", "mixed", "other_positive"]:
            for category in ["contradicted", "neutral", "entailed"]:
                three.append(dict(split=split, truth=truth_name, predicted=category,
                                  n=int(((truth == truth_name) & (df.category == category)).sum())))
    vk = ties(frames["val"].index, cfg["seed"])
    for split, df in frames.items():
        keys = ties(df.index, cfg["seed"])
        masks = groups(df)
        full_predictions = df[["source_id", "y", *SCORES]].copy()
        for label, mask in masks.items():
            sub = df[mask | (df.y == 0)]
            systems = {n: (sub[n], None) for n in SCORES}
            intervals = clustered(sub.y, sub.source_id, systems, [(n, "s_unsup") for n in SCORES[1:]], cfg)
            positive_sources = df.loc[mask, "source_id"].nunique()
            for r in intervals:
                if r["metric"] == "roc_auc":
                    auc.append(dict(split=split, group=label, positives=int(mask.sum()),
                                    positive_sources=positive_sources, **r))
                    deltas[split, label, r["comparison"]] = r["estimate"]
        for b in cfg["budgets"]:
            policies = ["validation_transferred"] + (["retrospective_test_topk"] if split == "test" else [])
            for policy in policies:
                flags = {}
                for col in SCORES:
                    rule = (budget_fit(frames["val"][col], vk, b) if policy == "validation_transferred"
                            else budget_fit(df[col], keys, b))
                    f = apply_budget(df[col], keys, rule)
                    flags[col] = f
                    full_predictions[f"{col}__{policy}_{b}"] = f.astype(int)
                    decisions.append(dict(split=split, policy=policy, budget=b, method=col, **rule, **counts(df.y, f)))
                for label, mask in masks.items():
                    # Resample sources contributing positives to this conditional recall.
                    sub = df[mask]
                    if sub.empty:
                        recalls.append(dict(split=split, policy=policy, budget=b, group=label, n=0))
                        continue
                    systems = {n: (sub[n], flags[n][mask]) for n in SCORES}
                    intervals = clustered(sub.y, sub.source_id, systems, [(n, "s_unsup") for n in SCORES[1:]], cfg)
                    for r in intervals:
                        if r["metric"] == "recall":
                            recalls.append(dict(split=split, policy=policy, group=label, budget=b, **r))
        write(run.pred/f"scores_{split}.jsonl", full_predictions.reset_index().to_dict("records"))
    tests = []
    t = frames["test"]
    for group, score, expected in CONTRASTS:
        mask = groups(t)[group]
        sub = t[mask | (t.y == 0)]
        v = frames["val"]
        vm = groups(v)[group]
        eligible = all(int(m.sum()) >= cfg["min_positives"] and d.loc[m, "source_id"].nunique() >= 2
                       and (d.y == 0).any() for d, m in [(v, vm), (t, mask)])
        key = score+" minus s_unsup"
        dv, dt = (deltas[sp, group, key] for sp in ["val", "test"])
        p = swap_p(sub.y, sub.source_id, sub[score], sub.s_unsup, cfg) if eligible else None
        tests.append(dict(group=group, comparison=key, eligible=eligible, expected_sign=expected,
                          val_delta=dv, test_delta=dt, p_raw=p))
    adj = holm([r["p_raw"] if r["eligible"] else 1. for r in tests])
    for r, p in zip(tests, adj):
        sign = np.sign(r["test_delta"])
        r.update(p_holm=p, criterion_met=bool(r["eligible"] and p < .05 and sign != 0
                 and np.sign(r["val_delta"]) == sign and (not r["expected_sign"] or r["expected_sign"] == sign)))
    write(run.out/"auc_by_group.csv", auc)
    write(run.out/"equal_flag_rate.csv", recalls)
    write(run.out/"operating_points.csv", decisions)
    write(run.out/"three_way.csv", three)
    write(run.out/"holm_contrasts.csv", tests)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table = pd.DataFrame(auc)
    primary = table[(table.split == "test") & (table.comparison == "con_at_best minus s_unsup")]
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    for i, r in enumerate(primary.itertuples()):
        ax.plot([r.ci_low, r.ci_high], [i, i], color="steelblue")
        ax.plot(r.estimate, i, "o", color="navy")
    ax.set_yticks(range(len(primary)), primary.group)
    ax.axvline(0, color="gray", linestyle=":")
    ax.set_xlabel("Test ROC-AUC difference (contradiction at best minus unsupported)")
    fig.savefig(run.out/"label_type_contrasts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(STAGES[4], experiment)

