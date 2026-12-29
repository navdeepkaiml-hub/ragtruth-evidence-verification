"""File contracts, shared inputs and content-addressed completion records."""
import contextlib
import hashlib
import json
import os
import platform
import sys
import tempfile
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parents[1]
SPLITS = ("val", "test")


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


@contextlib.contextmanager
def atomic(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, suffix=".partial") as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def save(path, value):
    with atomic(path) as f:
        json.dump(value, f, indent=2, allow_nan=False)


def csv(path, rows):
    with atomic(path) as f:
        pd.DataFrame(rows).to_csv(f, index=False, float_format="%.17g")


def environment():
    packages = {}
    for p in ["torch", "transformers", "sentence-transformers", "tokenizers", "huggingface-hub",
              "numpy", "pandas", "scikit-learn", "psutil", "scipy"]:
        try:
            packages[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            packages[p] = None
    return dict(python=sys.version, platform=platform.platform(), packages=packages)


def verify_list(base, manifest):
    count = 0
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ", 1)
        p = base/name
        check(p.is_file() and sha(p) == h, f"Frozen input changed or missing: {p}")
        count += 1
    return count


class Project:
    def __init__(self, home=HOME):
        self.home = Path(home).resolve()
        self.phase2 = self.home.parent
        self.root = self.phase2.parent
        self.cfg = read(self.home/"configs/phase3.json")
        self.retr = self.home/"results/04_retrieval"
        self.bench = self.home/"results/07_benchmark"
        self.pred = self.home/"predictions_new"
        self.cp = self.home/"checkpoints"
        self.logs = self.home/"logs"
        files = [self.home/"PROTOCOL.md", *sorted((self.home/"scripts").glob("*.py")),
                 *sorted((self.home/"configs").glob("*"))]
        self.code = signature({str(p.relative_to(self.home)): sha(p) for p in files})

    def freeze(self):
        return {n: verify_list(d, self.home/f"configs/{n}.sha256")
                for n, d in [("original", self.root), ("phase2", self.phase2)]}

    def stamp(self, key):
        return self.cp/key/"complete.json"

    def record(self, key, files, binding=None):
        files = sorted(set(files))
        hashes = {str(p.relative_to(self.home)): sha(p) for p in files}
        check(hashes, f"No outputs for {key}")
        save(self.stamp(key), dict(stage=key, code=self.code, binding=binding, sha256=hashes,
                                   seed=self.cfg["seed"], environment=environment()))

    def valid(self, key, binding=None):
        p = self.stamp(key)
        if not p.is_file():
            return False
        r = read(p)
        return r.get("code") == self.code and r.get("binding") == binding and bool(r.get("sha256")) and all(
            (self.home/k).is_file() and sha(self.home/k) == h for k, h in r["sha256"].items())

    def original_imports(self):
        sys.dont_write_bytecode = True
        for path in [self.root, self.phase2/"scripts"]:
            if str(path) not in sys.path:
                sys.path.append(str(path))


class Split:
    def __init__(self, project, name):
        check(name in SPLITS, "Only validation and test splits are permitted")
        self.name = name
        self.groups = defaultdict(list)
        base = project.root/"data/processed"
        self.sources = {}
        for row in lines(base/"sources.jsonl"):
            if row["split"] == name:
                sid = row["source_id"]
                units = row["units"]
                check(sid not in self.sources and len(units) == row["n_units"] > 0 and
                      [u["unit_idx"] for u in units] == list(range(len(units))), f"Invalid source {sid}")
                self.sources[sid] = row
        ids = set()
        for q in lines(base/"claims.jsonl"):
            if q["split"] == name:
                sid, cid = q["source_id"], q["claim_id"]
                check(cid not in ids and sid in self.sources and q["task_type"] == self.sources[sid]["task_type"],
                      f"Bad claim mapping {cid}")
                self.groups[sid].append(q)
                ids.add(cid)
        self.sim, self.nli = {}, {}
        for method, target in [("similarity", self.sim), ("nli", self.nli)]:
            folder = project.root/"results/predictions"
            meta = read(folder/f"{method}_{name}.meta.json")
            prefix = "encoder" if method == "similarity" else "nli"
            check(meta["hf_revision"] == project.cfg[prefix+"_revision"] and meta["k"] == 5 and
                  meta["model"] == project.cfg[prefix+"_model"], "Unexpected original model")
            for p in lines(folder/f"{method}_{name}.jsonl"):
                check(p["claim_id"] not in target, "Duplicate original prediction")
                target[p["claim_id"]] = p
            check(set(target) == ids, f"Original prediction IDs differ for {method}/{name}")
        for sid, qs in self.groups.items():
            n = len(self.sources[sid]["units"])
            for q in qs:
                cid = q["claim_id"]
                a, b = self.sim[cid], self.nli[cid]
                ix = a["topk_unit_idx"]
                check(a["source_id"] == b["source_id"] == sid and len(set(ix)) == len(ix) == min(n, 5)
                      and all(0 <= i < n for i in ix) and [u[0] for u in b["per_unit"]] == ix,
                      f"Original retrieval inconsistent: {cid}")

    def units(self, sid):
        return self.sources[sid]["units"]

    def shards(self):
        return sorted(self.groups)


def stratified(groups, n, seed, balanced=False):
    """Deterministic largest-remainder allocation, then seeded sampling without replacement."""
    labels = sorted(groups)
    size = np.array([len(groups[k]) for k in labels])
    check(len(labels) <= n <= sum(size), "Insufficient sources for stratified sample")
    target = n * (np.ones(len(size))/len(size) if balanced else size/size.sum())
    alloc = np.minimum(size, np.maximum(1, np.floor(target).astype(int)))
    while sum(alloc) < n:
        alloc[np.argmax(np.where(alloc < size, target-alloc, -np.inf))] += 1
    while sum(alloc) > n:
        alloc[np.argmax(np.where(alloc > 1, alloc-target, -np.inf))] -= 1
    rng = np.random.default_rng(seed)
    return sorted(str(x) for k, m in zip(labels, alloc) for x in rng.choice(sorted(groups[k]), m, replace=False))

