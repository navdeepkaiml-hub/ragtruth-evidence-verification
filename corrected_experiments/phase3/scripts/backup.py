"""Write a versioned, checked project snapshot inside phase3/backups. Run with research writers stopped."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import tempfile
import uuid
import zipfile

HOME=Path(__file__).resolve().parents[1]
ROOT=HOME.parents[1]
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    directory=HOME/"backups"
    directory.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:10]
    out=directory/("research_backup_"+stamp+".zip")
    tmp=out.with_suffix(".partial")
    files=[]
    for here,dirs,names in os.walk(ROOT):
        base=Path(here)
        dirs[:]=sorted(x for x in dirs if base/x!=directory and x not in ("__pycache__",".git",".ipynb_checkpoints"))
        for name in sorted(names):
            f=base/name
            if f.suffix in (".partial",".gdoc",".gsheet",".gslides") or (f.suffix==".zip" and name.startswith("research_backup")):continue
            if f.is_file():files.append(f)
    with zipfile.ZipFile(tmp,"x",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for f in files:z.write(f,str(f.relative_to(ROOT)))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise ValueError("Backup CRC failed")
        for f in files:
            with z.open(str(f.relative_to(ROOT))) as member:
                if hashlib.file_digest(member,"sha256").hexdigest()!=digest(f):raise ValueError("Input changed during backup: "+str(f))
    tmp.rename(out)
    info={"sha256":digest(out),"bytes":out.stat().st_size,"members":len(files),"path":str(out)}
    out.with_suffix(".json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))
if __name__=="__main__":main()
