"""Run all five real CLI entry points against isolated, clearly synthetic files."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from synthetic_prepare import build, records, save

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME/"scripts"))
from common.io_utils import METHODS, STAGES, digest, read, require, write


def metric_row(yv, sv, yt, st):
    p, r, cut = precision_recall_curve(yv, sv)
    f = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-15)
    tau = cut[np.argmax(f)]
    flags = st >= tau
    fpr, tpr, _ = roc_curve(yt, st)
    return dict(threshold=tau, f1=f1_score(yt, flags), pr_auc=average_precision_score(yt, st),
                roc_auc=roc_auc_score(yt, st), fpr_at_recall={str(v): fpr[np.where(tpr >= v)[0][0]] for v in [.8, .9, .95]})


def fixture(root, home):
    processed = root/"data/processed"
    raw = root/"data/raw/RAGTruth/dataset"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(91)
    sources, responses = [], []
    for i in range(84):
        sp = "train" if i < 48 else "val" if i < 66 else "test"
        task = ["QA", "Summary", "Data2txt"][i % 3]
        units = [dict(unit_idx=0, text="Maya owns a winter garden."), dict(unit_idx=1, text="The ticket costs 300 euros.")]
        common = dict(source_id=str(i), split=sp, task_type=task)
        sources.append(dict(**common, units=units, n_units=2))
        for k in range(3):
            j = i*3+k
            n = 2 + j % 3
            words = ["Maya owns a garden.", "The winter bus costs 400 euros.", "I cannot verify.", "Long ago."][:n]
            labels = [int((i+k+x) % 4 == 0 and j % 5 != 0) for x in range(n)]
            responses.append(dict(**common, id=str(j), model="generator"+str(k), response=" ".join(words),
                                  sentences=words, labels=labels))
    save(raw/"source_info.jsonl", sources)
    save(raw/"response.jsonl", responses)
    build(raw, processed)
    raw_hash = {p.name: digest(p) for p in raw.glob("*.jsonl")}
    write(processed/"manifest.json", {"raw_sha256": raw_hash})
    (root/"data/raw/RAGTRUTH_COMMIT.txt").write_text("synthetic")
    (root/"scripts").mkdir()
    shutil.copy(HOME/"tests/synthetic_prepare.py", root/"scripts/prepare_data.py")
    (root/"configs").mkdir()
    (root/"configs/dataset_config.yaml").write_text("{}")
    audit = root/"audit_source_manifest.sha256"
    audit.write_text(digest(root/"scripts/prepare_data.py")+"  scripts/prepare_data.py\n")
    pred = root/"results/predictions"
    pred.mkdir(parents=True)
    allc = pd.DataFrame(records(processed/"claims.jsonl"))
    allr = pd.DataFrame(records(processed/"responses.jsonl")).set_index("response_id")
    data = {}
    for sp in ["val", "test"]:
        df = allc[allc.split == sp].copy()
        sim, nli = [], []
        for row in df.itertuples():
            p = rng.dirichlet([2, 2, 2], 2).round(5)
            q = float(rng.uniform())
            base = dict(claim_id=row.claim_id, source_id=row.source_id)
            sim.append(dict(**base, s_sim=q, topk_unit_idx=[1, 0]))
            nli.append(dict(**base, s_unsup=1-p[:, 2].max(), s_con=p[:, 0].max(),
                            per_unit=[[u, *v] for u, v in zip([1, 0], p.tolist())]))
        save(pred/f"nli_{sp}.jsonl", nli)
        save(pred/f"similarity_{sp}.jsonl", sim)
        for col, rows in [("s_sim", sim), ("s_unsup", nli), ("s_con", nli)]:
            df[col] = [r[col] for r in rows]
        data[sp] = df
    summary, anchors = {}, {}
    for level in ["claim", "response"]:
        table = []
        for m, col in METHODS.items():
            if level == "claim":
                v, t = (data[sp] for sp in ["val", "test"])
                sv, st, yv, yt = v[col], t[col], v.y, t.y
            else:
                sv, st = (data[sp].groupby("response_id")[col].max() for sp in ["val", "test"])
                yv, yt = allr.loc[sv.index].y_resp, allr.loc[st.index].y_resp
            stats = metric_row(yv, sv, yt, st)
            summary.setdefault(m, {})[level+"_level"] = stats
            if level == "claim":
                summary[m]["threshold"] = stats["threshold"]
                flags = st >= stats["threshold"]
                save(pred/f"decisions_{m}_test.jsonl", [dict(claim_id=k, score=s, pred=int(p), y=y)
                     for k, s, p, y in zip(t.claim_id, st, flags, yt)])
                if col != "s_sim":
                    anchors[m] = [stats["threshold"], stats["pr_auc"], stats["roc_auc"], stats["pr_auc"], int(flags.sum()), 0]
            table.append(dict(method=m, **{k: v for k, v in stats.items() if k != "fpr_at_recall"}))
        write(root/f"results/tables/{level}_level.csv", table)
    write(root/"results/metrics/summary.json", {"methods": summary})
    write(home/"configs/provenance.json", dict(commit="synthetic", audit_count=1, confirmed=anchors,
          processed={p.name: digest(p) for p in processed.glob("*.jsonl")}))
    files = sorted(p for d in ["data", "scripts", "configs", "results"] for p in (root/d).rglob("*") if p.is_file())
    (home/"configs/frozen_original.sha256").write_text("".join(
        f"{digest(p)}  {p.relative_to(root)}\n" for p in [audit, *files]))


def smoke():
    (HOME/"logs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME/"logs", prefix="synthetic_") as path:
        root = Path(path)
        home = root/"corrected_experiments"
        shutil.copytree(HOME/"scripts", home/"scripts", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(HOME/"configs", home/"configs")
        shutil.copy(HOME/"PROTOCOL.md", home)
        cfg = read(home/"configs/analysis.json")
        cfg.update(folds=3, bootstrap=15, swaps=19, iterations=[3, 5], min_positives=2,
                   logistic_C=[.1, 1], depth=[2, 4], permutation_repeats=1)
        write(home/"configs/analysis.json", cfg)
        fixture(root, home)
        scripts = sorted((home/"scripts").glob("[0-9]*.py"))
        require(len(scripts) == 5, "Unexpected experiment scripts")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="-1")
        def call(script, ok=True):
            proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
            if (proc.returncode == 0) != ok:
                raise RuntimeError(proc.stdout+proc.stderr)
            return proc.stdout+proc.stderr
        require("Experiment 0" in call(scripts[1], False), "Missing gate")
        for script, stage in zip(scripts, STAGES):
            print("Synthetic CLI:", stage, flush=True)
            call(script)
            require("skipping" in call(script), "Resume failed")
            require(read(home/"logs"/stage/"complete.json")["outputs"], "Missing output inventory")
        metadata = pd.read_csv(home/"results"/STAGES[2]/"controls.csv")
        require(len(metadata[metadata.control == "holdout"]) == 12, "Missing held-out domain or comparator")
        require(len(read(home/"results"/STAGES[2]/"models.json")) == 10, "Missing feature block or model")
        for stage in STAGES[1:3]:
            table = pd.read_csv(home/"results"/stage/"operating_points.csv")
            val = table[(table.split == "val") & (table.policy == "budget_0.10")]
            require((val.flagged == np.floor(.1*val.n)).all() and len(val) > 0, "Incorrect transferred policy")
        e1 = home/"results"/STAGES[1]/"metrics.json"
        e1.write_text("interrupted")
        call(scripts[1])
        require(isinstance(read(e1), list), "Damaged result was not rebuilt")
        budget = pd.read_csv(home/"results"/STAGES[4]/"operating_points.csv")
        for row in budget[budget.policy == "retrospective_test_topk"].itertuples():
            require(row.flagged == int(np.floor(row.budget*row.n)), "Unequal retrospective workload")
        tests = pd.read_csv(home/"results"/STAGES[4]/"holm_contrasts.csv")
        require(len(tests) == 3 and tests.p_raw.notna().all(), "Synthetic Holm branch not exercised")
        original = root/"data/raw/RAGTRUTH_COMMIT.txt"
        original.write_text("SYNTHETIC CORRUPTION")
        require("failed SHA-256" in call(scripts[0], False), "Damaged input incorrectly accepted")
    print("PASS: five synthetic CLIs, checkpoints, corrupt output recovery and frozen-input rejection.")


if __name__ == "__main__":
    smoke()

