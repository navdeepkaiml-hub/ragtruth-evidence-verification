# Audited results

The CSV tables are copied from the Phase 4 independent verification package. They include baseline comparisons, retrieval analysis, review budgets, decision changes, subgroup results and selected statistical intervals. The original test set was inspected before these follow-up analyses.

`claim_scores.csv.gz` is a numerical subset of the audited claim score table. Original source IDs were remapped to arbitrary integers and rows were shuffled. It contains no sentence or source text. The fields are:

| Field | Meaning |
|---|---|
| source_group | Remapped source group for clustered analysis |
| label | RAGTruth-derived sentence hallucination label (0 or 1) |
| archived_top5 | Original top-five BART unsupported score |
| exhaustive | BART unsupported score over all evidence units |
| fresh_top5 | Recomputed top-five BART unsupported score |
| hit5 | Whether the top five include a unit with the highest model-defined entailment score |

Run `python scripts/check_release_results.py` from the root to recompute the core AP and hit-rate results. This check does not rerun the models or recompute the archived confidence intervals.
