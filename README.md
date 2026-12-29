# Evidence selection and dataset shortcuts in RAGTruth hallucination detection

**A source-grouped replication and evaluation**  
Navdeep Kumar · Roorkee Institute of Technology, India · December 2026

[![Read manuscript](https://img.shields.io/badge/Read_manuscript-PDF-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/16c9WlC_Vh_2zp9WmemIP97mflie7PGmf/view?usp=drivesdk)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/Code-MIT-2EA44F)](LICENSE)

This is my independent study of hallucination detection in retrieval-augmented generation (RAG). I wanted to find out how much of a verifier's performance comes from choosing the right evidence, and how much a benchmark can be explained by shortcuts such as response length and generator metadata.

The work extends existing MiniLM and natural language inference (NLI) baselines on [RAGTruth](https://github.com/ParticleMedia/RAGTruth). It is a replication and diagnostic evaluation, not a proposed new hallucination detector. The manuscript has not been peer reviewed.

## Research questions

- Does selecting only five evidence units limit the performance of a BART-MNLI verifier?
- How do lexical and metadata-only baselines compare with evidence-based scores?
- What happens when a review policy, calibrated on validation data, is applied to the test set?

## Dataset and evaluation

| Split | Sources | Responses | Sentence claims |
|---|---:|---:|---:|
| Train | 2,264 | 13,584 | 100,979 |
| Validation | 251 | 1,506 | 11,197 |
| Test | 450 | 2,700 | 18,934 |
| Total | 2,965 | 17,790 | 131,110 |

RAGTruth contains question answering, summarization and data-to-text tasks. I derive binary sentence labels from the dataset's human-annotated character spans. Source IDs are kept together when splitting data and resampling for uncertainty estimates. The official test split was previously inspected, so the follow-up analysis should not be read as a blind confirmatory experiment.

MiniLM selects evidence by cosine similarity. BART-MNLI scores the sentence against the selected evidence using one minus the maximum entailment probability. The exhaustive run scores every available evidence unit. It uses the same NLI model, which lets me isolate the effect of expanding the evidence pool.

## Results

![Audited claim-level average precision on the RAGTruth test set](figures/01_baselines.png)

| Method | Claim-level AP |
|---|---:|
| Positive prevalence (reference) | 0.0823 |
| MiniLM similarity | 0.1106 |
| Lexical coverage (all evidence) | 0.1359 |
| BART-MNLI, archived top five | 0.2159 |
| BART-MNLI, exhaustive evidence | 0.2322 |
| Metadata-only boosting (trained diagnostic) | 0.2758 |

AP is average precision; higher is better. The test set has 1,559 positive sentences out of 18,934. The metadata model is supervised and does not read the evidence, so it is a shortcut diagnostic rather than a like-for-like zero-shot comparison.

Exhaustive evidence raised AP by **0.01627** over the archived top five (paired source-bootstrap 95% confidence interval: 0.00755 to 0.02530). The top five missed the unit with the highest BART-defined entailment score in 3,473 of 18,934 test claims (18.34%). That measures model-defined evidence selection, not human-judged evidence recall.

At the response level, adding NLI risk to a length-only logistic baseline increased AP from 0.4882 to 0.5355. Max NLI risk alone scored 0.6037. At the validation-calibrated 10% review target, exhaustive scoring found 463 positives in 1,542 reviews versus 453 in 1,664 for archived top-five scoring. The paired recall difference interval included zero; the result does not establish a reliable recall gain.

## Verify the released results

You can check the core evidence-selection results without a GPU or external model downloads. The release includes the audited test scores, numerical labels and remapped source groups, with no original sentence text, source text or claim identifiers.

```bash
git clone https://github.com/navdeepkaiml-hub/ragtruth-evidence-verification.git
cd ragtruth-evidence-verification
python scripts/check_release_results.py
```

The script uses only the Python standard library. It recomputes the test counts, the three top-five/exhaustive AP values, their difference and the BART-defined top-five miss rate. The archived source-bootstrap intervals and other results are in [results/](results/).

## Code and experiment design

| Path | What's here |
|---|---|
| [src/](src/) | Sentence extraction, evidence preparation, similarity, NLI, scoring and evaluation |
| [scripts/](scripts/) | Data preparation, model runs, evaluation, plots and release verification |
| [configs/](configs/) | Original preprocessing and experiment settings |
| [corrected_experiments/](corrected_experiments/) | Follow-up lexical, metadata, retrieval and statistical analysis code |
| [results/](results/) | Audited aggregate tables and a score-only release |
| [paper/](paper/) | Original methodology and limitations notes |
| [tests/](tests/) | Baseline unit tests |
| [references/](references/) | Bibliographies used in the study |

To regenerate the original baseline inputs, use the recorded RAGTruth revision in [data/RAGTRUTH_COMMIT.txt](data/RAGTRUTH_COMMIT.txt), rather than assuming the latest upstream version is unchanged.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
git -C data/raw/RAGTruth checkout "$(cat data/RAGTRUTH_COMMIT.txt)"
python scripts/download_ragtruth.py
python scripts/prepare_data.py
python scripts/run_similarity.py
python scripts/run_nli.py
python scripts/evaluate.py
```

Model runs require the dependencies and model weights listed in the project; BART inference is best run on a GPU. The follow-up scripts are archived from the study and some integrity gates require the original frozen artifacts, which are not bundled here. The baseline pipeline and follow-up neural inference have not been rerun for this GitHub release. The score verification above is runnable as published.

## Limitations

RAGTruth's labels concern grounding in the supplied context. Unsupported information is not necessarily false in the real world. Sentence-level labels can also combine supported and unsupported facts. The test data were reused during follow-up work, and external-dataset generalization is untested. Model-defined evidence hits are not independent human relevance judgments. The three-session latency benchmark was incomplete, so I do not claim a final throughput comparison.

## Citation and license

If you refer to this work, please cite it as an independent manuscript:

```bibtex
@misc{kumar2026ragtruth,
  author = {Kumar, Navdeep},
  title = {Evidence Selection and Dataset Shortcuts in RAGTruth Hallucination Detection: A Source-Grouped Replication and Evaluation},
  year = {2026},
  note = {Independent research manuscript, not peer reviewed},
  url = {https://drive.google.com/file/d/16c9WlC_Vh_2zp9WmemIP97mflie7PGmf/view}
}
```

The original study code is MIT-licensed. RAGTruth has its own [MIT license](data/RAGTRUTH_LICENSE.txt); the raw dataset and model weights are not redistributed here. The manuscript describes the research and its use of AI assistance.

Questions or replication findings are welcome in [GitHub issues](https://github.com/navdeepkaiml-hub/ragtruth-evidence-verification/issues).
