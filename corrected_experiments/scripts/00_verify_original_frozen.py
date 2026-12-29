"""Verify frozen archive contents, regenerate processed bytes and reproduce frozen evaluation."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common.data import Dataset, align, indexed
from common.io_utils import METHODS, STAGES, digest, main, read, require, write
from common.stats import counts, f1_threshold, point


def regenerate(run, ref):
    with tempfile.TemporaryDirectory(dir=run.log, prefix="rebuild_") as tmp:
        wd = Path(tmp)
        with (run.log/"prepare.log").open("w") as log:
            subprocess.run([sys.executable, str(run.root/"scripts/prepare_data.py"),
                            "--config", str(run.root/"configs/dataset_config.yaml"),
                            "--raw-dir", str(run.root/"data/raw/RAGTruth"), "--out-dir", str(wd/"processed")],
                           cwd=wd, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
                                           PYTHONHASHSEED="42"), stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = {k: dict(expected=v, regenerated=digest(wd/"processed"/k),
                        archived=digest(run.root/"data/processed"/k)) for k, v in ref.items()}
        write(run.log/"rebuild_observed.json", rows)
        require(all(len(set(r.values())) == 1 for r in rows.values()), "Regeneration mismatch; see rebuild_observed.json")
        return rows


def verify(run):
    """Experiment 0, including regeneration in an isolated working directory."""
    provenance = read(run.home/"configs/provenance.json")
    audit = (run.root/"audit_source_manifest.sha256").read_text().splitlines()
    require(len(audit) == provenance["audit_count"], "Audit source inventory count differs")
    for line in audit:
        check, name = line.split("  ", 1)
        require(run.manifest.get(name) == check, f"Audit checksum differs: {name}")
    commit = (run.root/"data/raw/RAGTRUTH_COMMIT.txt").read_text().strip()
    require(commit == provenance["commit"], "RAGTruth revision mismatch")
    raw = read(run.root/"data/processed/manifest.json")["raw_sha256"]
    for name, value in raw.items():
        require(digest(run.root/"data/raw/RAGTruth/dataset"/name) == value, f"Raw digest differs: {name}")
    write(run.out/"frozen_original_manifest.json", run.manifest)
    rebuilt = run.part("regeneration", run.out/"dataset_hashes.json",
                       lambda: regenerate(run, provenance["processed"]))
    ds = Dataset(run.root)
    v, t = ds.scored("val"), ds.scored("test")
    details = []
    for level in ["claim", "response"]:
        table = pd.read_csv(run.root/f"results/tables/{level}_level.csv",
                            float_precision="round_trip").set_index("method", verify_integrity=True)
        for method, col in METHODS.items():
            summary = ds.summary[method]
            original = summary[level+"_level"]
            if level == "claim":
                yv, yt, sv, st = v.y, t.y, v[col], t[col]
                tau = summary["threshold"]
            else:
                sv, st = (frame.groupby("response_id")[col].max() for frame in (v, t))
                yv, yt = (ds.r.loc[s.index, "y_resp"] for s in (sv, st))
                tau = original["threshold"]
            tau_val = f1_threshold(yv, sv)
            flags = st >= tau
            metrics = counts(yt, flags)
            ranks = point(yt, st)
            metrics.update(threshold=tau_val, pr_auc=ranks["ap"], roc_auc=ranks["roc_auc"])
            fpr, tpr, _ = roc_curve(yt, st)
            for target in [.8, .9, .95]:
                metrics[f"fpr@recall{target}"] = float(fpr[np.searchsorted(tpr, target)])
            row = dict(level=level, method=method, frozen_threshold=tau, metrics=metrics)
            deltas = {}
            for key in table.columns:
                val = metrics[key]
                if key.startswith("fpr@recall"):
                    target = original["fpr_at_recall"][key.removeprefix("fpr@recall")]
                else:
                    target = tau if key == "threshold" else original[key]
                table_value = table.at[method, key]
                deltas[key] = dict(recomputed_minus_csv=val-table_value, summary_minus_csv=target-table_value)
                require(abs(val-table_value) <= 1e-12 and abs(target-table_value) <= 1e-12,
                        f"{level}/{method}/{key}: {val}, {target}, {table_value}")
            row["differences"] = deltas
            if level == "claim":
                d = align(indexed(run.root/f"results/predictions/decisions_{method}_test.jsonl", "claim_id"),
                          t.index, "decisions")
                require(np.array_equal(flags, d.pred) and np.array_equal(yt, d.y)
                        and np.allclose(st, d.score, atol=5.1e-11, rtol=0), f"Saved decisions differ: {method}")
                row["saved_decision_differences"] = 0
                if method in provenance["confirmed"]:
                    def rounded(p):
                        return 1-max(u[3] for u in p) if col == "s_unsup" else max(u[1] for u in p)
                    rv, rt = v.per_unit.map(rounded), t.per_unit.map(rounded)
                    tr = f1_threshold(yv, rv)
                    rf = rt >= tr
                    rm = point(yt, rt)
                    changed = int(np.sum(rf != flags))
                    observed = [tau_val, ranks["ap"], ranks["roc_auc"], rm["ap"], int(flags.sum()), changed]
                    require(np.allclose(observed, provenance["confirmed"][method], atol=5.1e-11, rtol=0),
                            f"Supplied C1 anchor differs: {method}")
                    row["rounded_per_unit"] = dict(threshold=tr, flagged=int(rf.sum()), different_decisions=changed, **rm)
            details.append(row)
    write(run.out/"verification_v2.json", dict(status="pass", commit=commit, raw_sha256=raw,
          original_files=len(run.manifest), audit_sources=len(audit), regenerated=rebuilt, comparisons=details))


if __name__ == "__main__":
    main(STAGES[0], verify)

