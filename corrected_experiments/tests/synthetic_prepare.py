"""Minimal synthetic preparation adapter used only in the isolated smoke project."""
import argparse
import json
from pathlib import Path


def records(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def save(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def build(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    sources = records(raw/"source_info.jsonl")
    responses, claims = [], []
    for r in records(raw/"response.jsonl"):
        common = {k: r[k] for k in ("source_id", "task_type", "model", "split")}
        common["response_id"] = r["id"]
        labels = r["labels"]
        responses.append(dict(**common, temperature=.7, response_len=len(r["response"]),
                              n_claims=len(labels), y_resp=int(any(labels))))
        for j, (words, y) in enumerate(zip(r["sentences"], labels)):
            kind = (int(r["source_id"])+j+int(r["id"])) % 3
            claims.append(dict(**common, claim_id=f"{r['id']}#{j}", sent_idx=j, text=words, y=y,
                               has_conflict=int(y and kind != 1), has_baseless=int(y and kind != 0),
                               all_implicit_true=int(y and j == 1)))
    for name, rows in [("sources", sources), ("responses", responses), ("claims", claims)]:
        save(out/(name+".jsonl"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("config", "raw-dir", "out-dir"):
        p.add_argument("--"+flag, type=Path)
    args = p.parse_args()
    build(args.raw_dir/"dataset", args.out_dir)

