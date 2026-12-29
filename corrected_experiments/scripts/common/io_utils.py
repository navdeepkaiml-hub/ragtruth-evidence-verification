"""Read-only inputs, atomic output, provenance and content-validated stage checkpoints."""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HOME = Path(__file__).resolve().parents[2]
STAGES = ["00_verification", "01_lexical", "02_metadata", "03_response_length", "05_label_type"]
METHODS = {"similarity": "s_sim", "nli_unsupported": "s_unsup", "nli_contradiction": "s_con"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial",
                                     mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            if path.suffix == ".csv":
                pd.DataFrame(obj).to_csv(f, index=False)
            elif path.suffix == ".jsonl":
                for row in obj:
                    f.write(json.dumps(clean(row), allow_nan=False) + "\n")
            else:
                json.dump(clean(obj), f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def environment():
    packages = ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "PyYAML", "pysbd", "threadpoolctl"]
    return dict(python=sys.version, platform=platform.platform(),
                packages={p: metadata.version(p) for p in packages})


class Run:
    def __init__(self, root, stage, home=HOME):
        self.root, self.home, self.stage = Path(root).resolve(), Path(home).resolve(), stage
        self.out = self.home / "results" / stage
        self.pred = self.home / "predictions_new" / stage
        self.log = self.home / "logs" / stage
        for path in [self.out, self.pred, self.log]:
            path.mkdir(exist_ok=True, parents=True)
        self.cfg = read(self.home / "configs/analysis.json")
        self.env = environment()
        self.manifest = {}
        for row in (self.home / "configs/frozen_original.sha256").read_text().splitlines():
            value, name = row.split("  ", 1)
            self.manifest[name] = value
        mismatches = []
        for name, expected in self.manifest.items():
            p = self.root / name
            actual = digest(p) if p.is_file() else None
            if actual != expected:
                mismatches.append(dict(path=name, expected=expected, actual=actual))
        if mismatches:
            write(self.log / "integrity_failure.json", mismatches)
            raise ValueError(f"{len(mismatches)} frozen files failed SHA-256; see {self.log}")
        material = [self.home / "PROTOCOL.md", *sorted((self.home / "configs").glob("*")),
                    *sorted((self.home / "scripts").rglob("*.py"))]
        hashes = {str(p.relative_to(self.home)): digest(p) for p in material}
        self.signature = hashlib.sha256(json.dumps([hashes, self.env], sort_keys=True).encode()).hexdigest()
        self.marker = self.log / "complete.json"

    def valid(self, marker):
        if not marker.is_file():
            return False
        try:
            state = read(marker)
            return state["signature"] == self.signature and bool(state["outputs"]) and all(
                (self.home / k).is_file() and digest(self.home / k) == v for k, v in state["outputs"].items())
        except (ValueError, KeyError, OSError):
            return False

    def commit(self, path, files):
        write(path, dict(signature=self.signature, stage=self.stage, seed=self.cfg["seed"],
                         completed_utc=datetime.now(timezone.utc).isoformat(), environment=self.env,
                         frozen_manifest_sha256=digest(self.home / "configs/frozen_original.sha256"),
                         outputs={str(f.relative_to(self.home)): digest(f) for f in files}))

    def part(self, name, path, build):
        marker = self.log / ("part_" + name + ".json")
        if not self.valid(marker):
            write(path, build())
            self.commit(marker, [path])
        return read(path)


def main(stage, action):
    ap = argparse.ArgumentParser(description=action.__doc__)
    ap.add_argument("--root", type=Path, default=HOME.parent)
    args = ap.parse_args()
    lock = HOME / "logs" / "run.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as f, threadpool_limits(limits=1):
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            import errno
            if exc.errno not in {errno.ENOSYS, errno.EOPNOTSUPP}:
                raise
            # Some Drive mounts do not support advisory locking. The documented
            # execution model is a single writer per project.
            print("Filesystem does not support advisory locking; use one Colab runtime.")
        run = Run(args.root, stage)
        if stage != STAGES[0]:
            gate = HOME / "logs" / STAGES[0] / "complete.json"
            require(run.valid(gate), "Run Experiment 0 for this code, environment and input manifest first.")
        if run.valid(run.marker):
            print(f"{stage}: verified complete; skipping")
            return
        run.marker.unlink(missing_ok=True)
        try:
            action(run)
            outputs = sorted(p for d in (run.out, run.pred) for p in d.rglob("*")
                             if p.is_file() and not p.name.endswith(".partial"))
            require(len(outputs) > 0, "Stage produced no output")
            run.commit(run.marker, outputs)
        except BaseException:
            (run.log / "last_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        print(f"{stage}: complete. {run.out}")

