import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .io_utils import write
from .stats import apply_budget, budget_fit, clustered, counts, f1_threshold, operating_intervals, point, ties


def evaluate(run, val, test, names, contrasts=(), original=None, response=False, strata=None):
    """One threshold policy per method, transferred without test-set adaptation."""
    original = original or {}
    cfg = run.cfg
    kv, kt = ties(val.index, cfg["seed"]), ties(test.index, cfg["seed"])
    metrics, strata_rows, curves, operating, systems, predictions = [], [], [], [], {}, {}
    for split, df in [("val", val), ("test", test)]:
        predictions[split] = df[["source_id", "y", *names]].copy()
    for name in names:
        v, t = val[name].to_numpy(), test[name].to_numpy()
        threshold = original[name] if name in original else f1_threshold(val.y, v)
        pred = t >= threshold
        systems[name] = (t, pred)
        policies = [("original_f1" if name in original else "validation_f1",
                     dict(score=threshold), v >= threshold, pred)]
        if not response:
            for b in cfg["budgets"]:
                rule = budget_fit(v, kv, b)
                policies.append((f"budget_{b:.2f}", rule, apply_budget(v, kv, rule), apply_budget(t, kt, rule)))
        for key, policy, vp, tp in policies:
            for split, df, flags in [("val", val, vp), ("test", test, tp)]:
                operating.append(dict(method=name, policy=key, split=split, **policy, **counts(df.y, flags)))
                predictions[split][f"{name}__{key}"] = flags.astype(int)
        for split, df in [("val", val), ("test", test)]:
            metrics.append(dict(method=name, split=split, **point(df.y, df[name])))
        p, r, th = precision_recall_curve(test.y, t)
        for recall in [.5, .6, .8]:
            metrics[-1][f"retrospective_precision_at_recall_{recall}"] = float(p[r >= recall].max())
        for x, y, thres in zip(r, p, np.r_[th, np.nan]):
            curves.append(dict(method=name, curve="PR", x=x, y=y, score=thres))
        fpr, tpr, th = roc_curve(test.y, t)
        for x, y, thres in zip(fpr, tpr, th):
            curves.append(dict(method=name, curve="ROC", x=x, y=y, score=thres))
        for col in (strata or ["task_type"]):
            for group, sub in test.groupby(col, sort=True):
                strata_rows.append(dict(method=name, stratum=col, level=group, n=len(sub),
                                        **point(sub.y, sub[name])))
    for split, frame in predictions.items():
        write(run.pred / f"scores_{split}.jsonl", frame.reset_index().to_dict("records"))
    table = pd.DataFrame(strata_rows)
    macro = table[table.stratum == "task_type"].groupby("method")[["ap", "roc_auc"]].mean().reset_index()
    intervals = clustered(test.y, test.source_id, systems, contrasts, cfg)
    if not response:
        budget_rows = []
        for b in cfg["budgets"]:
            key = f"budget_{b:.2f}"
            flags = {n: predictions["test"][f"{n}__{key}"].to_numpy(dtype=bool) for n in names}
            rows = operating_intervals(test.y, test.source_id, flags, contrasts, cfg)
            budget_rows.extend(dict(policy=key, **row) for row in rows)
        write(run.out/"budget_intervals.csv", budget_rows)
    write(run.out/"metrics.json", metrics)
    write(run.out/"operating_points.csv", operating)
    write(run.out/"strata.csv", strata_rows)
    write(run.out/"macro_task.csv", macro)
    write(run.out/"source_intervals.csv", intervals)
    write(run.out/"curves.csv", curves)


def figure(run, names, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curves = pd.read_csv(run.out/"curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, curve, xlabel, ylabel in zip(axes, ["PR", "ROC"], ["Recall", "False positive rate"],
                                         ["Precision", "True positive rate"]):
        for name in names:
            rows = curves[(curves.curve == curve) & (curves.method == name)]
            ax.plot(rows.x, rows.y, label=name, linewidth=1)
        ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1))
    ops = pd.read_csv(run.out/"operating_points.csv")
    axes[0].axhline(ops[ops.split == "test"].base_rate.iloc[0], color="gray", linestyle=":")
    axes[0].legend(fontsize=7)
    fig.savefig(run.out/filename, dpi=150)
    plt.close(fig)

