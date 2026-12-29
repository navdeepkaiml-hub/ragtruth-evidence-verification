#!/usr/bin/env python
"""Clone the official RAGTruth repo into data/raw/RAGTruth and record the exact commit (MIT licence)."""
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/ParticleMedia/RAGTruth.git"
dest = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/RAGTruth")
if dest.exists():
    print(f"{dest} already exists - leaving it untouched")
else:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--depth", "1", URL, str(dest)])
commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
(dest.parent / "RAGTRUTH_COMMIT.txt").write_text(commit + "\n")
print("RAGTruth commit:", commit)
