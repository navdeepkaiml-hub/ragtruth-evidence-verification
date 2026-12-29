"""Count frozen evaluation pairs and estimate time and storage without loading models."""
import json
import shutil
from core import Split, read, save, sha

def inventory(project):
    splits={}
    for split in ("val","test"):
        data=Split(project,split)
        rows=[]
        for sid in data.shards():
            n=len(data.groups[sid])
            u=len(data.units(sid))
            rows.append(dict(source_id=sid,task=data.sources[sid]["task_type"],claims=n,units=u,
                             pairs=n*u,overlapping_pairs=n*min(5,u)))
        splits[split]=dict(sources=len(rows),sources_detail=rows,
            **{key:sum(r[key] for r in rows) for key in ("claims","pairs","overlapping_pairs")},
            qa_pairs=sum(r["pairs"] for r in rows if r["task"]=="QA"))
    pairs=sum(s["pairs"] for s in splits.values())
    meta=read(project.root/"results/predictions/nli_test.meta.json")
    if meta["seconds"]<=0: raise ValueError("Invalid original reference time")
    rate=splits["test"]["overlapping_pairs"]/meta["seconds"]
    estimates=dict(reference_gpu=meta.get("env",{}).get("gpu"),reference_seconds=meta["seconds"],
        reference_pairs_per_second=rate,model_minutes_at_reference_rate=pairs/rate/60,
        model_minutes_at_half_reference_rate=2*pairs/rate/60,raw_float32_probability_bytes=pairs*12,
        expected_shards=sum(s["sources"] for s in splits.values()),
        drive_free_bytes_reported=shutil.disk_usage(project.home).free,
        runtime_free_bytes_reported=shutil.disk_usage("/tmp").free,gpu_memory_planning_gib=[4,12])
    hashes={n:sha(project.root/"data/processed"/n) for n in ("claims.jsonl","responses.jsonl","sources.jsonl")}
    return dict(splits=splits,total_pairs=pairs,dataset_sha256=hashes,estimates=estimates,
        limitations=["Times exclude Drive I/O, hashing and loading. Long sequences and small batches can reduce throughput.",
                     "Drive mount free space can differ from account quota. Allow extra space for weights and tables.",
                     "T4 availability and VM lifetime vary. Full-precision scoring includes QA."])
def run(project):
    path=project.logs/"preflight.json"
    if project.valid("preflight"): result=read(path)
    else:
        result=inventory(project)
        save(path,result)
        project.freeze()
        project.record("preflight",[path])
    print(json.dumps(dict(total_pairs=result["total_pairs"],estimates=result["estimates"],report=str(path)),indent=2))
