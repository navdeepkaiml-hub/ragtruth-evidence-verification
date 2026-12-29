"""Compare length-only and length-adjusted detectors at the response level."""
import numpy as np

from common.data import Dataset, indexed
from common.evaluate import evaluate, figure
from common.io_utils import METHODS, STAGES, main, require, write
from common.models import crossfit
from common.stats import clustered, f1_threshold, quantile_bins


def noisy_or(probabilities):
    with np.errstate(divide="ignore"):
        return -np.expm1(np.log1p(-np.asarray(probabilities)).sum())


def experiment(run):
    ds = Dataset(run.root)
    raw = indexed(run.root/"data/raw/RAGTruth/dataset/response.jsonl", "id")
    raw.index = raw.index.astype(str)
    cfg = run.cfg
    rng = np.random.default_rng(cfg["seed"])
    cv, ct = (ds.scored(sp) for sp in ["val", "test"])
    length = ["n_claims", "response_len", "token_count"]
    names = length + ["noise_max"]
    agg_names = []
    for col in METHODS.values():
        cv[col+"_prob"], ct[col+"_prob"] = crossfit(cv, [col], cfg, ct)
        agg_names.extend([col+"_max", col+"_top2", col+"_noisy_or"])
    frames = []
    for split, claims in [("val", cv), ("test", ct)]:
        r = ds.r[ds.r.split == split].rename(columns={"y_resp": "y"}).copy()
        text = raw.loc[r.index, "response"]
        require(np.array_equal(text.str.len(), r.response_len), "Raw text length mismatch")
        r["token_count"] = text.str.split().str.len()
        claims["noise"] = rng.random(len(claims))
        g = claims.groupby("response_id")
        require(set(g.groups) == set(r.index), "A response has no scored claim; aggregation undefined")
        r["noise_max"] = g.noise.max()
        for col in METHODS.values():
            r[col+"_max"] = g[col].max()
            r[col+"_top2"] = g[col].agg(lambda x: np.sort(x.to_numpy())[-2:].mean())
            r[col+"_noisy_or"] = g[col+"_prob"].agg(noisy_or)
        for col in length:
            r["log_"+col] = np.log1p(r[col])
        frames.append(r)
    v, t = frames
    cuts, t["length_bin"] = quantile_bins(v.n_claims, t.n_claims)
    write(run.out/"length_cuts.json", cuts)
    loglength = ["log_"+n for n in length]
    adjusted = {"length_logistic": loglength}
    for col in METHODS.values():
        adjusted["length_plus_"+col] = loglength+[col+"_max"]
    for name, features in adjusted.items():
        v[name], t[name] = crossfit(v, features, cfg, t)
    pairs = [(n, "length_logistic") for n in list(adjusted)[1:]]
    v_systems = {n: (v[n], v[n] >= f1_threshold(v.y, v[n])) for n in adjusted}
    write(run.out/"incremental_oof.csv", clustered(v.y, v.source_id, v_systems, pairs, cfg))
    write(run.pred/"oof_val.jsonl", v[["y", "source_id", *adjusted]].reset_index().to_dict("records"))
    original = {col+"_max": ds.summary[m]["response_level"]["threshold"] for m, col in METHODS.items()}
    evaluate(run, v, t, names+agg_names+list(adjusted), pairs+[(n, "n_claims") for n in agg_names],
             original, response=True, strata=["task_type", "length_bin", "model"])
    figure(run, ["n_claims", "length_logistic", "length_plus_s_unsup"], "response_curves.png")


if __name__ == "__main__":
    main(STAGES[3], experiment)

