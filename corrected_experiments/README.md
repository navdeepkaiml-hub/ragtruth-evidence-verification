# Follow-up experiment code

These are archived scripts from the follow-up experiments. The root README and the linked manuscript describe the final findings. The earlier protocols describe what was planned, not necessarily what was completed.

- `scripts/`: lexical baselines, metadata models, response length baselines and label-type analysis.
- `phase3/`: exhaustive evidence scoring, retrieval evaluation and latency benchmarking.
- `phase4/`: independent audit, statistical analysis and figure generation.

Some scripts expect the frozen inputs, original predictions, checkpoints, hashes and environment from the private research backup. Those artifacts are intentionally omitted from this public repository. To check the published test-set AP and evidence-selection miss rate, run `python scripts/check_release_results.py` from the repository root.
