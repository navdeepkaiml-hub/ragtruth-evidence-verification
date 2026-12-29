# Limitations and threats to validity

## Dataset
* Three tasks, six 2023-era generators; no claim about newer models or other domains.
* Labels are human span annotations; sentence labels are derived by overlap and are an approximation of claim-level truth (a sentence can mix correct and incorrect facts).
* Heavy class imbalance at sentence level; test base rates differ from train/validation (dataset report section 3), so validation-chosen thresholds are not guaranteed to be test-optimal.
* `implicit_true` / `due_to_null` semantics come from the RAGTruth README and were not re-annotated. Whether "unsupported" counts as hallucination is a definitional choice of the benchmark.
* Overlapping spans, identical refusals across generators and a small number of refusals/truncations are present and kept.

## Models
* MiniLM has a short input limit and measures topical/semantic similarity, not factual support. BART-MNLI was trained on MNLI sentence pairs, not on long documents or structured data.
* Evidence selection by MiniLM bounds NLI recall; support spread over several units is only partly handled (`concat` variant).
* Data2txt evidence is verbalised by us; numeric/temporal facts (hours, ratings) are hard for both models.

## Compute
* Only two models, no tuning, no ensembling, no LLM judge (paid APIs excluded on purpose). Latency depends on hardware, batch size and precision (fp16 for NLI); numbers are comparable only within one run.

## Evaluation
* Global thresholds; no per-task thresholds. F1-optimal thresholds depend on the base rate.
* Selective-prediction results depend on the confidence definition (margin); a different confidence could rank differently.
* No multiplicity correction; subgroup results are exploratory. Bootstrap assumes sources are exchangeable.
* Manual error coding is done by one person unless a second coder is added; inter-annotator agreement is then unknown.

## Generalisation
* Results on RAGTruth do not transfer automatically to other RAG pipelines, languages or domains, and sentence-level detection says nothing about span-level detection.

## Novelty
* The bare comparison of embedding similarity vs NLI on RAGTruth is not new (see `analysis/research_gap/`). The contribution is a careful replication/extension; any stronger wording is not supported.
