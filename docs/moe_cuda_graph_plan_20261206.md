# Supplemental CUDA Graph baseline check

Written on 2026-12-06 while the original three-round inference screen was running, before any CUDA Graph measurement. This is a bounded engineering diagnostic authorized by the existing inference-optimization scope. It does not change the trained architecture, weights, data split, six-hour aggregate budget, or original H1/H2 criteria.

## Motivation and scope

The first screen round shows a substantial small-batch host/dispatch cost. Dense and Narrow use BF16 plus SDPA, but eager execution still launches many operations. A stronger fixed-shape baseline is necessary before interpreting MoE latency differences. PyTorch 2.10 provides CUDA Graph replay without a new package or custom kernel.

The original screen, confirmation, sensitivity and profiler jobs finish with their source manifest intact. Only then will the new module be added to the existing guarded launcher. Its separate manifest records the original benchmark manifest, screen, checkpoint hashes, new source hashes and fixed validation indices. Historical outputs remain unchanged.

## Frozen supplemental design

- D1 and N1: capture their existing `compute_all`, BF16+SDPA forward at length 128 separately for batch 1, 8 and 32. No weights or operators are replaced.
- A: use the eligible `compute_all` implementation with the lowest geometric mean of batch 1/32 P50 in the original three-round screen. This selection uses no supplemental results.
- All three models use identical inputs, precision and padding policy. Selective PAD skipping is not mixed into this comparison.
- New GPU input tensors are copied into the graph's fixed buffers on every call. Copies, replay, host dispatch and synchronization are included in timing. Model capture and warmup are excluded from steady-state timing and separately recorded.
- Qualify graph outputs against eager outputs on all 6,000 validation examples at batch 32 (including its actual partial batch), and 128 fixed examples each at batch 1/8. Require identical logits and predictions before scoring. The A backend retains strict live-route equivalence to the Expert Loop.
- Five randomized paired rounds, at least 1,000 timed calls per batch/case, the same 1,024 stratified validation examples, order seed 17042 plus round number. Report all rounds, P50/P95/P99, separately timed throughput, executed FLOPs, allocated and reserved GPU memory.
- Apply the original performance threshold as a supplemental comparison: at least 5% mean paired P50 reduction or throughput improvement, all five directions agree, and mean P95/P99 no more than 5% worse. Keep the original primary H2 decision separately, including negative results.
- Charge every job to the existing `GpuBudget`; run no concurrent GPU jobs. Stop on failed graph equivalence, unsupported capture, OOM, budget exhaustion or loss of network isolation. No package downloads or external training data transfer.

## Limitations

Whole-model replay requires static shapes and capturable control flow. Current live MoE dispatch reads routing counts on the host; replaying precomputed routes would not represent a deployable router. This experiment therefore compares graph-optimized Dense/Narrow against the existing live MoE backend. It does not claim that MoE is fundamentally incompatible with CUDA Graphs.

Capture cost, private graph memory pools, shape specialization and eventual service queues must be considered before deployment. These measurements contain neither tokenization nor host-to-device transfer nor request queuing.

Reference: [PyTorch 2.10 CUDA Graph documentation](https://docs.pytorch.org/docs/2.10/notes/cuda.html#cuda-graphs). It documents side-stream warmup, long-lived input/output buffers, input replacement before replay, and restrictions on CPU/GPU synchronization and dynamic shapes.

## Bounded bulk-throughput probe

Added on 2026-12-06 during primary confirmation, before any supplemental GPU execution. The original screen suggests substantial fixed dispatch overhead; a larger-batch probe can test whether this overhead is amortized. After the five-round graph comparison, measure the same three selected cases at batch 64 and 128 for three randomized rounds, 64 timed calls and 20 warmup calls per cell, order seed 18042 plus round. Continue using the same 1,024 validation examples, compute_all, length 128, BF16+SDPA and global GPU budget. Check graph-versus-eager outputs and live MoE routes at the actual larger shapes before timing.

This probe costs approximately five additional minutes on the observed device, does not train a new model, and is outside the primary H2 decision. With only 64 calls per round, its P95/P99 estimates are exploratory; no stable service-tail claim is permitted. If the earlier graph qualification fails, this probe is not launched. Larger static batches target bulk classification and do not demonstrate good single-request service latency.
