# Publication and source history

This public repository contains the complete 358-file snapshot of the HDC-BERT worktree at `4ce99c0dcd1ac999a32bfdc79ae4476c01610431` (2026-12-07).

- Upstream course project: https://github.com/GaGaSenorita/token-level-mixture-of-depth
- Upstream main verified at publication: `fcde04d24098163a2eb88d2adc9a22b5d1ec3c8a`, an ancestor of the exported snapshot.
- Local research branch: `codex/hdc-moe-20261205`.
- Latest experimental report: [Stage 2](docs/stage2_results_20261207.md).
- Reproduction: [Stage 2 reproduction guide](docs/stage2_reproduction_20261207.md).
- Contribution and limitations: [Technical evidence](docs/stage2_interview_evidence_20261207.md).
- All original source-file Git blob hashes are retained in [the snapshot manifest](history/source_manifest.json). Publication metadata and the history archive are additional files.

## Original Git history

The workstation's native Git credential helper could not run under the managed process policy. The approved GitHub connector therefore imports the source snapshot; the commits shown on this repository's main branch are publication commits, not a recreation of the original author history.

The complete **114 original commits**, including original authors, timestamps, branches' ancestry and exact commit hashes, are preserved in [full-history.bundle](history/full-history.bundle). This is a complete, locally verified Git bundle with no prerequisite commits.

SHA-256: `7bcaacc7588d23e680f19edd3c99d59437a8dc7201579edde3014e970c002cc8`.

From a downloaded clone of this repository:

```bash
git bundle verify history/full-history.bundle
git clone -b codex/hdc-moe-20261205 history/full-history.bundle ../hdc-bert-original-history
```

The new directory contains the original Git history ending at `4ce99c0`. The upstream repository and original local worktrees were not overwritten.

## Scope and reproducibility

Code, configurations, tests, curated experimental results, reports and figures are included. Model checkpoints, datasets, dependency caches and transient runtime logs remain local and are excluded by the original Git ignore rules. Some reproduction commands refer to the documented Windows workstation and require its local assets; this publication does not imply a fresh clone contains trained weights or a preconfigured GPU environment.

The original project authorship and third-party notices are retained. Numerical limitations and unsuccessful experiments remain in the reports; vLLM serving is not claimed as completed.
