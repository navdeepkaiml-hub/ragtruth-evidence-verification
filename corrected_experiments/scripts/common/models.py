import re

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .io_utils import require

B1 = ["task_type"]
B2 = ["model", "temperature"]
B3 = ["words", "characters", "digit", "upper_fraction", "terminal_punct", "list_marker", "opener"]
B4 = ["sent_idx", "relative_index", "n_claims"]
B5 = ["response_len"]
BLOCKS = {"B1": B1, "B12": B1+B2, "B13": B1+B3, "B1234": B1+B2+B3+B4, "B12345": B1+B2+B3+B4+B5}


def shape(frame, responses):
    df = frame.copy()
    for key in ["temperature", "n_claims", "response_len"]:
        df[key] = responses.loc[df.response_id, key].to_numpy()
    texts = df.text
    df["words"] = texts.str.split().str.len()
    df["characters"] = texts.str.len()
    df["digit"] = texts.str.contains(r"\d").astype(int)
    df["upper_fraction"] = texts.map(lambda t: sum(c.isupper() for c in t)/max(1, len(t)))
    df["terminal_punct"] = texts.str.contains(r"[.!?]\s*$").astype(int)
    df["list_marker"] = texts.str.contains(r"^\s*(?:\(?\d+[.)]|[-*•])").astype(int)
    df["opener"] = texts.str.contains(r"^\s*(?:as an ai|i (?:cannot|can't|am unable)|sorry\b|here (?:is|are)\b|certainly\b)",
                                      flags=re.I).astype(int)
    df["relative_index"] = df.sent_idx / np.maximum(1, df.n_claims - 1)
    require(not df[BLOCKS["B12345"]].isna().any().any(), "Missing metadata feature")
    return df


def folds(df, cfg):
    groups = df.source_id
    require(groups.nunique() >= cfg["folds"], "Insufficient distinct training sources for grouped CV")
    for a, b in GroupKFold(cfg["folds"]).split(df, groups=groups):
        require(set(groups.iloc[a]).isdisjoint(groups.iloc[b]), "Source leakage")
        require(df.y.iloc[a].nunique() == 2 and df.y.iloc[b].nunique() == 2, "One-class CV fold")
        yield a, b


def encoder(cols):
    cats = [k for k in cols if k in ["task_type", "model"]]
    nums = [k for k in cols if k not in cats]
    return ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
                              ("number", StandardScaler(), nums)])


def logistic(cols, c=1):
    return make_pipeline(encoder(cols), LogisticRegression(C=c, max_iter=1000, random_state=42))


def fit_model(df, cols, kind, parameter, cfg):
    if kind == "logistic":
        return logistic(cols, parameter).fit(df[cols], df.y), None
    def booster(n):
        return HistGradientBoostingClassifier(max_depth=parameter, max_iter=n, early_stopping=False,
                                               random_state=cfg["seed"])
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=cfg["seed"]).split(df, groups=df.source_id))
    require(df.y.iloc[a].nunique() == df.y.iloc[b].nunique() == 2, "One-class boosting stopping partition")
    enc = encoder(cols)
    x = enc.fit_transform(df.iloc[a][cols])
    stop_x = enc.transform(df.iloc[b][cols])
    iterations = cfg["iterations"]
    model = booster(max(iterations)).fit(x, df.y.iloc[a])
    trial = [(average_precision_score(df.y.iloc[b], p[:, 1]), n)
             for n, p in enumerate(model.staged_predict_proba(stop_x), 1) if n in iterations]
    n = max(trial, key=lambda pair: pair[0])[1]
    pipe = make_pipeline(encoder(cols), booster(n)).fit(df[cols], df.y)
    return pipe, n


def tuned(train, targets, cols, kind, cfg):
    candidates = cfg["logistic_C" if kind == "logistic" else "depth"]
    diagnostics = []
    for param in candidates:
        scores, stops = [], []
        for a, b in folds(train, cfg):
            mdl, n = fit_model(train.iloc[a], cols, kind, param, cfg)
            scores.append(average_precision_score(train.y.iloc[b], mdl.predict_proba(train.iloc[b][cols])[:, 1]))
            stops.append(n)
        diagnostics.append(dict(parameter=param, mean_fold_ap=np.mean(scores), fold_ap=scores, stopping_rounds=stops))
    choice = max(diagnostics, key=lambda d: d["mean_fold_ap"])["parameter"]
    model, n = fit_model(train, cols, kind, choice, cfg)
    return dict(features=cols, kind=kind, selected=choice, iterations=n, cv=diagnostics,
                scores={sp: model.predict_proba(d[cols])[:, 1].tolist() for sp, d in targets.items()})


def crossfit(val, cols, cfg, test=None):
    out = np.full(len(val), np.nan)
    for a, b in folds(val, cfg):
        model = logistic(cols).fit(val.iloc[a][cols], val.y.iloc[a])
        out[b] = model.predict_proba(val.iloc[b][cols])[:, 1]
    require(np.isfinite(out).all(), "Incomplete OOF predictions")
    if test is None:
        return out
    model = logistic(cols).fit(val[cols], val.y)
    return out, model.predict_proba(test[cols])[:, 1]

