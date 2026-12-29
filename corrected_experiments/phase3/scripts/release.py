"""Verify inputs and run all CPU release tests, then publish and reopen a Phase 3-only ZIP."""
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from importlib import metadata

P=Path(__file__).resolve().parents[1]
Z=P/"phase3_retrieval_benchmark.zip"
DIRS=["configs","scripts","tests","predictions_new","checkpoints","results/04_retrieval","results/07_benchmark","logs","reports"]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def checked_write(path,raw):
    if path.exists():
        if path.read_bytes()!=raw:raise FileExistsError(f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:f.write(raw)
def verify_zip(raw,expected):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        if z.testzip() is not None or len(names)!=len(set(names)):raise ValueError("Corrupt ZIP or duplicate member")
        actual={n[7:]:sha(z.read(n)) for n in names if not n.endswith("/")}
        if any(not n.startswith("phase3/") or ".." in Path(n).parts for n in names) or actual!=expected:
            raise ValueError("ZIP membership or SHA-256 mismatch")
def main():
    root=P.parents[1]
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
    spec=json.loads((P/"release_sources.json").read_text())
    contents={k:(P/k).read_bytes() for k in spec}
    if {k:sha(v) for k,v in contents.items()}!=spec:raise ValueError("Source SHA-256 mismatch")
    for n in ("release_sources.json","scripts/release.py"):contents[n]=(P/n).read_bytes()
    for d in DIRS:(P/d).mkdir(parents=True,exist_ok=True)
    def run(*args):
        res=subprocess.run([sys.executable,*args],cwd=P,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(res.stdout,flush=True)
        res.check_returncode()
        return res.stdout
    run("scripts/run.py","freeze")
    counts=json.loads((P/"logs/input_verification.json").read_text())["counts"]
    if counts!={"original":149,"phase2":92}:raise ValueError(f"Unexpected frozen manifest counts: {counts}")
    expected={"claims.jsonl":"a08c2c95553770f8ee2b04e083d0b744305d23ce90ee4273edff569c99a084b6",
              "responses.jsonl":"b1ef4692fb69d45bc724c61a39f9e3e616879ea4c104d6eecd65db13fc90ce0f",
              "sources.jsonl":"e69051ed1575ff758d0c0e0b5d269039ef41d66652292b29b32293c6d98da97d"}
    for k,v in expected.items():
        with (root/"data/processed"/k).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=v:raise ValueError("Dataset differs: "+k)
    run("scripts/run.py","preflight")
    r=json.loads((P/"logs/preflight.json").read_text())
    unit=run("-m","unittest","discover","-s","tests","-v")
    smoke=run("tests/smoke.py")
    if "Ran 8 tests" not in unit or "PASS:" not in smoke:raise ValueError("Incomplete release tests")
    run("scripts/run.py","freeze")
    report="\n".join(["# Release verification","",
        "The release command executed eight unit/regression tests and the complete synthetic pipeline.",
        "The tests exercised interrupted source scoring, duplicate detection, missing probability columns, validation-only threshold selection, 18 isolated worker processes, three simulated VM sessions and recorded OOM failures.",
        "Frozen manifests matched before and after CPU release verification: 149 originals and 92 Phase 2 inputs.",
        "Dataset SHA-256 values matched the supplied claims, responses and sources hashes.",
        f"Real workload inventory: {r['total_pairs']:,} pairs. Original and Phase 2 results were preserved.",
        "The ZIP checker verifies unique entries, CRCs, exact membership and each uncompressed SHA-256 before and after publication.",
        "Phase 3 neural scoring, human annotation and timed model benchmarks are pending.", "",
        "Python "+platform.python_version(), *[f"{n} {metadata.version(n)}" for n in ("numpy","pandas","scikit-learn","scipy","psutil")], ""])
    contents["reports/RELEASE_VERIFICATION.md"]=report.encode()
    manifest="".join(f"{sha(v)}  {k}\n" for k,v in sorted(contents.items())).encode()
    contents["RELEASE.sha256"]=manifest
    checks={k:sha(v) for k,v in contents.items()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for d in DIRS:
            z.writestr(zipfile.ZipInfo("phase3/"+d+"/"),b"")
        for k,v in sorted(contents.items()):
            info=zipfile.ZipInfo("phase3/"+k)
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,v)
    raw=buf.getvalue()
    verify_zip(raw,checks)
    for k in ("reports/RELEASE_VERIFICATION.md","RELEASE.sha256"):checked_write(P/k,contents[k])
    checked_write(Z,raw)
    verify_zip(Z.read_bytes(),checks)
    checked_write(Path(str(Z)+".sha256"),f"{sha(raw)}  {Z.name}\n".encode())
    print(json.dumps(dict(file=str(Z),bytes=len(raw),sha256=sha(raw),stage="release verified"),indent=2))
if __name__=="__main__":main()
