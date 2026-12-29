> Historical pre-experiment design note, retained for context. The completed study and its limitations are described in the manuscript linked from the root README.

# Methodology (implemented design, v0.1 - written before any real model run)

**Status.** The data pipeline, both detectors, the evaluation code and 21 unit tests exist. The pipeline was executed end-to-end on the
real RAGTruth files using deterministic *lexical test doubles* (never reported as results). MiniLM and BART-MNLI have **not** been run yet.
This file describes what the code does. Any later change must be logged in section 16.

## 1. Task and unit of analysis
Given a RAG response and the context it was generated from, decide for each **response sentence** whether it is *hallucinated*
(unsupported by or contradicting the context). Positive class = hallucinated. Sentences are the verification unit because RAGTruth annotates
character spans, not atomic facts, and atomic-fact extraction would need an LLM (paid API or large model). Consequence: a sentence can contain one
correct and one incorrect fact; this is a limitation (`paper/limitations.md`).

## 2. Data and labels
* Official RAGTruth files (MIT licence), joined on `source_id`. Integrity checks: `reports/dataset_report.md` section 1.
* **Sentence label** = 1 if at least one annotated span overlaps the sentence by >= 1 character (`configs/dataset_config.yaml`).
  Label type flags are kept: `has_conflict` (Evident/Subtle Conflict = contradicted), `has_baseless` (Evident/Subtle Baseless Info = unsupported),
  `all_implicit_true` (every overlapping span is flagged `implicit_true`, i.e. correct but not in the context).
  **Unsupported is never silently treated as false.**
* **Response label** = at least one annotated span (reproduces the hallucinated-response count in the RAGTruth README). Sensitivity variant `y_resp_nonimplicit` is stored.
* **Splits** are by `source_id`. Official test split unchanged; validation = 10% of official-train sources per task (seed 42). Train is not used (no training anywhere).
  Source overlap between splits is checked and reported.

## 3. Evidence units (identical for both systems)
QA: the 3 retrieved passages. Summary: windows of 3 consecutive article sentences. Data2txt: the JSON business record verbalised into units
(header, categories, rating, opening hours, attribute chunks of 10, review windows of 2 sentences). Null attributes are skipped, booleans become yes/no.
This verbalisation is our design choice and affects both systems (limitation).

## 4. Shared evidence selection
For each claim, all units of its source are embedded with MiniLM and the **top-k = 5** by cosine similarity are selected. System A scores from these similarities;
System B runs NLI on exactly these 5 (unit, claim) pairs. Hence both systems see *comparable evidence*, and NLI is bounded by MiniLM's retrieval recall (limitation, ablation via `k` and `--aggregation concat`).

## 5. System A - embedding similarity (`sentence-transformers/all-MiniLM-L6-v2`)
Score `s_sim = 1 - max cosine(claim, top-k units)` (higher = less supported). Embeddings are L2-normalised. MiniLM truncates long inputs (its `max_seq_length`
is logged in the run metadata); evidence units are short by construction but truncation can still occur. Max over units (not mean) because support is usually local to one unit; the
multi-unit failure mode (support spread over several passages) is a documented limitation and is partly addressed by the `concat` NLI variant.

## 6. System B - NLI (`facebook/bart-large-mnli`)
Premise = evidence unit, hypothesis = claim, max 512 tokens (premise truncated first). Label order is read from `model.config.id2label`, never hard-coded.
For each claim: `p_ent_max = max over units of P(entailment)`, `p_con_max = max over units of P(contradiction)`.
Scores: `s_unsup = 1 - p_ent_max` (primary detector, flags unsupported *or* contradicted), `s_con = p_con_max` (diagnostic for contradicted claims, not a separate system).
All per-unit probabilities are saved (`results/predictions/nli_*.jsonl`).

## 7. Thresholds (validation only)
Per system, a single global threshold maximises positive-class F1 on validation claims; it is applied unchanged to test. No per-task thresholds, no test-set tuning.
Response-level: response score = max claim score, with its own validation-selected threshold.

## 8. Abstention (selective prediction)
Confidence = |score - threshold|. For each target coverage in {1.0, 0.9, 0.8, 0.7, 0.6, 0.5} the margin `delta` is the validation quantile that retains that fraction of validation claims.
The same `delta` is applied to test and the **realised test coverage is reported** next to selective risk (error rate on answered claims), precision/recall/F1 on answered claims,
and the share of true positives / negatives that were abstained on. A full risk-coverage curve and AURC (mean selective risk over all coverage levels) are saved.
Isotonic calibration on validation gives ECE (10 bins) and Brier score on test. AURC is not reported without the full-coverage error rate beside it.

## 9. Metrics
Claim level and response level are computed separately and never mixed: precision, recall, F1, macro-F1, confusion matrix, FPR, FNR, PR-AUC (average precision), ROC-AUC,
base rate, and **FPR at 80/90/95% recall** (comparable with the recall-constrained framing of Sinha 2025, see `analysis/research_gap/`). Sentence-level classes are heavily imbalanced
(see dataset report), so accuracy is never used as a headline.

## 10. Uncertainty and significance
Cluster bootstrap over `source_id` (B = 1000, seed 42, 95% percentile intervals), because six responses and all their sentences share one source.
Paired: both systems are evaluated on the same resampled sources; differences (NLI minus similarity) are reported with CIs. A difference is called *reliable* only when its CI excludes 0.
No p-values, no multiplicity correction: subgroup results are exploratory, and subgroups with fewer than 100 positives are flagged "do not interpret".

## 11. Subgroups
By task (QA / Data2txt / Summary), by generator, and by annotated type (conflict-only, baseless-only, both, all-spans-implicit-true, has-non-implicit-span; groups overlap and the overlap is documented).
Type analysis reports recall at the validation threshold and ROC-AUC against clean negatives.

## 12. Cost
`scripts/benchmark_latency.py`: cold and warm single-claim latency (median, mean, p95, std), batched throughput, parameter counts, peak GPU memory, with warm-up and repeated passes,
in one process on one machine. NLI numbers include MiniLM retrieval. Hardware and library versions are saved with the numbers; numbers from different hardware must not be compared without saying so.

## 13. Error analysis
`scripts/sample_errors.py` draws a seeded stratified sample of false positives and false negatives (per method x error type x task) with empty `error_category` columns to be coded **by hand** with
`analysis/error_analysis/taxonomy.md`. Nothing is auto-labelled and no counts are reported before the manual coding is done.

## 14. Reproducibility
Fixed seeds, YAML configs, per-run logs, `*.meta.json` next to every prediction file (backend, model, Hugging Face commit hash, k, device, environment), SHA-256 of the raw files in the manifest,
`scripts/capture_env.py` for a full `pip freeze`, saved predictions and decisions so every table can be regenerated from files. Prediction files made with the test doubles are tagged `backend: fake`
and `evaluate.py` refuses them unless `--allow-fake` is given.

## 15. Pre-specified hypotheses (written before seeing any result; they may be wrong)
* **H1** Both detectors rank hallucinated sentences above supported ones better than chance (PR-AUC above the test base rate).
* **H2** NLI (`1 - entailment`) has higher PR-AUC than similarity, with the largest advantage on contradicted claims, because contradictions keep high lexical/semantic overlap with the evidence.
  Prior work on other detectors reports that conflict-type hallucinations can be harder than baseless ones (see literature review); whether that holds here is an open empirical question.
* **H3** Task matters strongly (Data2txt evidence is structured and verbalised by us); no direction is predicted for subgroups.
* **H4** Margin-based abstention lowers selective risk relative to full coverage; whether abstained claims are mostly true errors is to be measured, not assumed.
* **H5** NLI is clearly more expensive than similarity (5 pairs through a ~400M-parameter model vs one pass of a ~22M-parameter encoder); magnitude to be measured.

## 16. Deviation log
_(empty - append date, change, reason, and whether it was decided before or after seeing test results)_

## 17. Not done on purpose
No fine-tuning, no LLM-based claim extraction, no paid APIs, no conformal guarantees, no per-task thresholds, no claim that either system "detects hallucination" in general.
