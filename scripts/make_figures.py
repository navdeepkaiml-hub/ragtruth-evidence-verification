#!/usr/bin/env python
"""Draw every figure from saved outputs only (results/tables, results/metrics, results/predictions)."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

import _common  # noqa: F401, E402
from src.utils.io import read_json  # noqa: E402

NAMES = {"similarity": "MiniLM similarity", "nli_unsupported": "BART-MNLI: 1 - entailment", "nli_contradiction": "BART-MNLI: contradiction"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--pred-dir", default=None)
    a = ap.parse_args()
    R, pred = Path(a.results), Path(a.pred_dir or Path(a.results) / "predictions")
    fig_dir = R / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = read_json(R / "metrics" / "summary.json")
    tag = "  [FAKE BACKEND - smoke test, not a result]" if res.get("provenance", {}).get("fake_backend") else ""
    methods = list(res["methods"])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        d = pd.read_json(pred / f"decisions_{m}_test.jsonl", lines=True)
        p, r, _ = precision_recall_curve(d.y, d.score)
        ax[0].plot(r, p, label=NAMES.get(m, m))
        fpr, tpr, _ = roc_curve(d.y, d.score)
        ax[1].plot(fpr, tpr, label=NAMES.get(m, m))
    ax[0].axhline(d.y.mean(), ls=":", c="gray", label="base rate")
    ax[1].plot([0, 1], [0, 1], ls=":", c="gray")
    ax[0].set(xlabel="recall", ylabel="precision", title="Claim-level PR curve (test)" + tag)
    ax[1].set(xlabel="false-positive rate", ylabel="true-positive rate", title="Claim-level ROC curve (test)")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "pr_roc_claim_level.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for m in methods:
        c = res["methods"][m]["abstention"]["curve"]
        ax.plot(c["coverage"], c["risk"], label=f"{NAMES.get(m, m)} (AURC {res['methods'][m]['abstention']['aurc']:.3f})")
    ax.set(xlabel="coverage (fraction of claims answered)", ylabel="selective risk (error rate on answered)", title="Risk-coverage (test)" + tag)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(fig_dir / "risk_coverage.png", dpi=160); plt.close(fig)

    def grouped(csv, col, metric, fname, title, flag_col="interpretable"):
        df = pd.read_csv(R / "tables" / csv)
        df = df[df.method.isin(methods)]
        if col not in df or df[col].notna().sum() == 0:
            return
        groups = [g for g in df.group.unique() if g != "clean_negatives"]
        x = np.arange(len(groups)); w = 0.8 / len(methods)
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(groups) + 3), 4.2))
        for i, m in enumerate(methods):
            sub = df[df.method == m].set_index("group").reindex(groups)
            bars = ax.bar(x + i * w, sub[col].fillna(0), w, label=NAMES.get(m, m))
            if flag_col in sub:
                for b, ok in zip(bars, sub[flag_col]):
                    if ok is False or str(ok) == "False":
                        b.set_hatch("//"); b.set_alpha(0.5)
        ax.set_xticks(x + w * (len(methods) - 1) / 2); ax.set_xticklabels(groups, rotation=25, ha="right", fontsize=8)
        ax.set(ylabel=metric, title=title + tag); ax.legend(fontsize=8)
        ax.text(0.01, 0.97, "hatched = too few positives to interpret", transform=ax.transAxes, fontsize=7, va="top")
        fig.tight_layout(); fig.savefig(fig_dir / fname, dpi=160); plt.close(fig)

    grouped("by_task.csv", "f1", "F1 at validation threshold", "task_f1.png", "Task-wise F1 (test)")
    grouped("by_task.csv", "pr_auc", "PR-AUC", "task_prauc.png", "Task-wise PR-AUC (test)")
    grouped("by_generator.csv", "f1", "F1 at validation threshold", "generator_f1.png", "Generator-wise F1 (test)")
    grouped("by_label_type.csv", "recall_at_threshold", "recall at validation threshold", "label_type_recall.png", "Recall by annotated claim type (test)")

    cl = pd.read_csv(R / "tables" / "claim_level.csv")
    fig, axs = plt.subplots(1, len(cl), figsize=(3.6 * len(cl), 3.4))
    for ax, (_, r) in zip(np.atleast_1d(axs), cl.iterrows()):
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=9)
        ax.set_xticks([0, 1], ["pred supported", "pred halluc."], fontsize=7); ax.set_yticks([0, 1], ["true supported", "true halluc."], fontsize=7)
        ax.set_title(NAMES.get(r.method, r.method), fontsize=8)
    fig.suptitle("Claim-level confusion matrices (test)" + tag, fontsize=9); fig.tight_layout(); fig.savefig(fig_dir / "confusion_matrices.png", dpi=160); plt.close(fig)

    lat = R / "metrics" / "latency.json"
    if lat.exists():
        L = read_json(lat)["latency"]
        names = list(L)
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.barh(names, [L[n]["median_ms"] for n in names], xerr=[L[n]["std_ms"] for n in names])
        ax.set(xlabel="median ms per claim (error bar = std)", title="Latency per claim")
        fig.tight_layout(); fig.savefig(fig_dir / "latency.png", dpi=160); plt.close(fig)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()
