"""Explicit entry points for independently runnable Phase 3 stages."""
import argparse
import fcntl
import hashlib
import sys
import tempfile
import traceback
from pathlib import Path
sys.dont_write_bytecode=True
from core import Project,save

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="stage",required=True)
    for cmd in ("freeze","preflight","prefetch","analyze","silver","manual","bench-summary"):
        sub.add_parser(cmd)
    sub.add_parser("score").add_argument("--split",choices=["val","test"],required=True)
    b=sub.add_parser("bench")
    b.add_argument("--device",choices=["cpu","cuda"],required=True)
    b.add_argument("--grid",choices=["primary","full"],default="primary")
    b.add_argument("--retry-failed",action="store_true")
    sub.add_parser("verify").add_argument("--stage",dest="verify_stage",choices=["4a","4b","4c","4d","7"],required=True)
    a=parser.parse_args()
    p=Project()
    p.original_imports()
    key=hashlib.sha256(str((p.home,a.stage,getattr(a,"split",None),getattr(a,"device",None))).encode()).hexdigest()
    with (Path(tempfile.gettempdir())/("phase3-"+key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        counts=p.freeze()
        p.logs.mkdir(parents=True,exist_ok=True)
        try:
            if a.stage=="freeze":
                save(p.logs/"input_verification.json",dict(counts=counts,code=p.code))
                p.record("freeze",[p.logs/"input_verification.json"])
                print(counts)
            elif a.stage in ("score","preflight"):
                import preflight
                preflight.run(p)
                if a.stage=="score":
                    import exhaustive
                    exhaustive.run(p,a.split)
            elif a.stage in ("analyze","silver","manual"):
                import retrieval
                getattr(retrieval,a.stage)(p)
            elif a.stage=="verify":
                import verify
                verify.audit(p,a.verify_stage)
            else:
                import benchmark
                if a.stage=="bench":benchmark.bench(p,a.device,a.grid,a.retry_failed)
                elif a.stage=="prefetch":benchmark.prefetch(p)
                else:benchmark.summary(p)
        except BaseException:
            (p.logs/(a.stage+"_last_failure.txt")).write_text(traceback.format_exc())
            raise
        finally:p.freeze()
    print(a.stage,"completed")
if __name__=="__main__": main()
