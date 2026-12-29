"""Train-only source-grouped selection, shortcut controls and paired validation cross-fitting."""
import numpy as np

from common.data import Dataset
from common.evaluate import evaluate
from common.io_utils import METHODS, STAGES, main, write
from common.models import BLOCKS, crossfit, shape, tuned
from common.stats import clustered, point


def experiment(run):
    ds = Dataset(run.root)
    cfg = run.cfg
    train = shape(ds.c[ds.c.split == "train"], ds.r)
    v, t = (shape(ds.scored(sp), ds.r) for sp in ["val", "test"])
    targets = dict(val=v, test=t)
    models, names = {}, []
    def checkpoint(name, train_rows, target_frames, cols, kind):
        return run.part(name, run.out/"fits"/(name+".json"),
                        lambda: tuned(train_rows, target_frames, cols, kind, cfg))
    for block, cols in BLOCKS.items():
        for kind in ["logistic", "boosting"]:
            name = f"{block}_{kind}"
            fit = checkpoint(name, train, targets, cols, kind)
            models[name] = {k: d for k, d in fit.items() if k != "scores"}
            names.append(name)
            for sp, df in targets.items():
                df[name] = fit["scores"][sp]
    write(run.out/"models.json", models)
    controls = []
    full = BLOCKS["B12345"]
    for field in ["task_type", "model"]:
        for i, level in enumerate(sorted(train[field].unique())):
            tr, ev = train[train[field] != level], v[v[field] == level]
            fit = checkpoint(f"holdout_{field}_{i}", tr, {"held": ev}, full, "boosting")
            for label, scores in [("omitted", fit["scores"]["held"]), ("ordinary", ev["B12345_boosting"])]:
                controls.append(dict(control="holdout", field=field, level=level, model=label, split="val",
                                     n=len(ev), sources=ev.source_id.nunique(), **point(ev.y, scores)))
    for i in range(cfg["permutation_repeats"]):
        seed = cfg["seed"] + i
        shuffled = train.assign(y=np.random.default_rng(seed).permutation(train.y))
        fit = checkpoint(f"global_permutation_{i}", shuffled, {"val": v}, full, "boosting")
        controls.append(dict(control="global_training_label_permutation", seed=seed, split="val", n=len(v),
                             **point(v.y, fit["scores"]["val"])))
    write(run.out/"controls.csv", controls)
    oof = v[["source_id", "y"]].copy()
    for name, cols in [("metadata", full)] + [("metadata_plus_"+c, full+[c]) for c in METHODS.values()]:
        oof[name] = crossfit(v, cols, cfg)
    labels = list(oof.columns[2:])
    write(run.pred/"oof_val.jsonl", oof.reset_index().to_dict("records"))
    write(run.out/"incremental_oof.csv", clustered(oof.y, oof.source_id, {n: (oof[n], None) for n in labels},
          [(n, "metadata") for n in labels[1:]], cfg))
    write(run.out/"split_summary.json", {sp: dict(n=len(df), sources=df.source_id.nunique(), prevalence=df.y.mean())
          for sp, df in [("train", train), *targets.items()]})
    evaluate(run, v, t, names)


if __name__ == "__main__":
    main(STAGES[2], experiment)

