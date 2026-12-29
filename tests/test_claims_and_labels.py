import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.claim_extraction.sentence_claims import split_sentences
from src.preprocessing.evidence import build_evidence_units
from src.preprocessing.labeling import label_sentences


def test_offsets_round_trip():
    t = "Dr. Smith moved to the U.S. in 2019. He likes tea!  Does he?\nYes, he does."
    s = split_sentences(t)
    assert len(s) >= 3
    assert all(t[x["start"]:x["end"]] == x["text"] for x in s)
    assert all(x["aligned"] for x in s)


def test_bare_list_marker_is_merged_into_next_sentence():
    t = "Items:\n1. Alpha is first.\n2. Beta is second."
    s = split_sentences(t)
    assert not any(x["text"].strip() in {"1.", "2."} for x in s)
    assert all(t[x["start"]:x["end"]] == x["text"] for x in s)


def test_empty_text():
    assert split_sentences("  \n ") == []


SENTS = [{"text": "A b c.", "start": 0, "end": 6}, {"text": "D e f.", "start": 7, "end": 13}]


def _span(start, end, label="Evident Conflict", implicit=False):
    return {"start": start, "end": end, "text": "x", "label_type": label, "implicit_true": implicit, "due_to_null": False}


def test_overlap_labels_and_types():
    out = label_sentences(SENTS, [_span(8, 10)])
    assert [o["y"] for o in out] == [0, 1]
    assert out[1]["has_conflict"] == 1 and out[1]["has_baseless"] == 0


def test_touching_span_is_not_overlap():
    out = label_sentences(SENTS, [_span(6, 7)])          # lies in the gap between the two sentences
    assert [o["y"] for o in out] == [0, 0]


def test_span_across_two_sentences_marks_both():
    out = label_sentences(SENTS, [_span(4, 9, "Subtle Baseless Info")])
    assert [o["y"] for o in out] == [1, 1] and all(o["has_baseless"] == 1 for o in out)


def test_implicit_true_is_kept_separate():
    out = label_sentences(SENTS, [_span(0, 3, "Evident Baseless Info", implicit=True)])
    assert out[0]["y"] == 1 and out[0]["all_implicit_true"] == 1 and out[0]["has_implicit_true"] == 1
    out = label_sentences(SENTS, [_span(0, 3, "Evident Baseless Info", True), _span(2, 4, "Evident Conflict", False)])
    assert out[0]["all_implicit_true"] == 0 and out[0]["has_implicit_true"] == 1


def test_qa_passages_become_units():
    u = build_evidence_units("QA", {"question": "q?", "passages": "passage 1: A one.\n\npassage 2: B two.\n\npassage 3: C three."})
    assert [x["text"] for x in u] == ["A one.", "B two.", "C three."]
    assert [x["unit_idx"] for x in u] == [0, 1, 2]


def test_summary_windows():
    art = "One is here. Two is here. Three is here. Four is here. Five is here."
    u = build_evidence_units("Summary", art, summary_window=3)
    assert len(u) == 3 and u[0]["text"].startswith("One") and u[-1]["text"].endswith("Five is here.")


def test_data2txt_units_cover_hours_attributes_reviews_and_skip_nulls():
    si = {"name": "Cafe X", "address": "1 Main", "city": "Town", "state": "CA", "categories": "Cafe, Bakery",
          "hours": {"Monday": "8:0-17:0"}, "attributes": {"WiFi": "no", "Music": None, "Ambience": {"casual": True, "trendy": None}},
          "business_stars": 4.5, "review_info": [{"review_stars": 5.0, "review_text": "Great food. Nice staff. Cheap too."}]}
    u = build_evidence_units("Data2txt", si, review_window=2)
    kinds = [x["kind"] for x in u]
    assert {"header", "categories", "rating", "hours", "attributes", "review"} <= set(kinds)
    attr = next(x["text"] for x in u if x["kind"] == "attributes")
    assert "WiFi: no" in attr and "Ambience.casual: yes" in attr and "Music" not in attr
