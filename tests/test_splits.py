import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.splits import make_splits


def _data():
    sources, responses = {}, []
    for i in range(60):
        sid = f"s{i}"
        task = ["QA", "Summary", "Data2txt"][i % 3]
        sources[sid] = {"task_type": task}
        sp = "test" if i % 5 == 0 else "train"
        for m in range(6):
            responses.append({"source_id": sid, "split": sp, "id": f"{sid}-{m}"})
    return responses, sources


def test_test_sources_stay_test_and_val_comes_from_train_only():
    r, s = _data()
    a = make_splits(r, s, 0.2, 7)
    for resp in r:
        if resp["split"] == "test":
            assert a[resp["source_id"]] == "test"
        else:
            assert a[resp["source_id"]] in {"train", "val"}
    assert any(v == "val" for v in a.values())


def test_deterministic_and_seed_sensitive():
    r, s = _data()
    assert make_splits(r, s, 0.2, 7) == make_splits(r, s, 0.2, 7)
    assert make_splits(r, s, 0.2, 7) != make_splits(r, s, 0.2, 8)


def test_leakage_between_official_splits_raises():
    r, s = _data()
    r.append({"source_id": "s1", "split": "test", "id": "leak"})
    with pytest.raises(ValueError):
        make_splits(r, s)
