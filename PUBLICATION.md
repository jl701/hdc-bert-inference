# Publication and original history

Complete 358-file snapshot of HDC-BERT at `4ce99c0dcd1ac999a32bfdc79ae4476c01610431` (2026-12-07).

- Original project: https://github.com/GaGaSenorita/token-level-mixture-of-depth
- Verified upstream main: `fcde04d24098163a2eb88d2adc9a22b5d1ec3c8a`, an ancestor of this snapshot.
- Original branch: `codex/hdc-moe-20261205`.
- [Latest results and limitations](docs/stage2_results_20261207.md)
- [Reproduction](docs/stage2_reproduction_20261207.md)
- [Technical and interview evidence](docs/stage2_interview_evidence_20261207.md)
- [All original file hashes](history/source_manifest.json)

## Original history

The workstation credential helper was blocked by the managed process policy. This repository was published through the authorized GitHub connector. Its main branch contains publication commits, rather than reconstructed original author commits.

All **114 original commits**, original authors, timestamps, ancestry and exact commit hashes are preserved in a complete Git bundle, split into small binary parts in `history/parts/` for reliable connector transport. No prerequisite commits are needed. Reassemble and verify it from this repository root:

```bash
python history/restore_history.py
git bundle verify history/full-history.bundle
git clone -b codex/hdc-moe-20261205 history/full-history.bundle ../hdc-bert-original-history
```

Full bundle SHA-256: `7bcaacc7588d23e680f19edd3c99d59437a8dc7201579edde3014e970c002cc8`.

The restored repository ends at `4ce99c0`. The original upstream repository and local worktrees were not overwritten. All 358 original file blobs are retained exactly; publication metadata and history files are additional.

## Included assets

Source code, configurations, tests, curated results, reports and figures are included. Trained weights, datasets, dependency caches and transient runtime logs remain local. Reproduction instructions document required local assets and Windows paths; a fresh clone is not a preconfigured model service. Original authorship and third-party notices are retained. Failed experiments and numerical limitations remain documented; vLLM serving is not claimed as complete.
