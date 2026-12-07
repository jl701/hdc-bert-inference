# Inference diagnostics and implementation evidence

These additions do not change training, weights, routing semantics, validation
selection, the five-round H2 rule, or the GPU budget. They were prepared before
the first formal inference benchmark manifest was created.

## Low-cost Top-1 packing candidate

`packed_top1` is an inference-only two-expert candidate added before screening.
It replaces two per-expert dynamic index queries (or the general packing path)
with stable token sorting and one scalar split read. It gathers input rows once,
retains the reference fused-bias linear/GELU computations, and scatters outputs
once using the unique Top-1 token permutation. It introduces no capacity limit,
dummy rows or token dropping. It still has a CPU split synchronization and is
not presented as a fully device-resident dispatcher.

The training dispatch source is unchanged. Only the inference loader installs
the additional dispatch name; all original names delegate to the original
function. The new source is pinned in the benchmark manifest. Both padding
policies, complete validation predictions, fixed-route replay and live-route
checks remain required. The original validation timing rule chooses the backend;
there is no assumption that this candidate will be faster.

Before any formal inference measurements, eligibility was tightened to explicitly
require zero live-route disagreements as well as replay logit tolerance and zero
prediction disagreements. This implements the user's same-routing requirement:
identical final labels alone are insufficient. Confirmation checks all 1,024
timing examples at each batch size. Quality, numerical tolerances, speed/tail
thresholds and model-selection data remain unchanged. Non-equivalent runnable
backends can still be timed as labelled diagnostics, not H2 evidence.

## Grouped API is not necessarily a fused grouped kernel

The installed build is PyTorch 2.10.0+cu128 on an SM 12.0 GPU. In the upstream
v2.10.0 implementation, `_grouped_mm_cuda` chooses the BF16 fast path only when
`_scaled_mm_allowed_device(true, true)` passes. That predicate accepts compute
capability major 9 or 10. The alternative copies group offsets to the CPU and
launches an ordinary GPU matrix multiply for each group. Consequently, the
expected path on this device is the library fallback, even when the grouped API
runs successfully. This is a source-based expectation; saved profiler traces
must be checked for the actual runtime behaviour.

Sources:

- [Pinned CUDA dispatcher](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/GroupedBlas.cpp)
- [Pinned architecture predicate](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cuda/CUDAScaledBlas.h)
- [Pinned fallback implementation](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/GroupedMMUtils.h)
- [PyTorch Windows RTX 5060 Ti issue](https://github.com/pytorch/pytorch/issues/170955)

No application fallback is added to conceal unsupported operations. An
executable library fallback remains useful as a measured implementation, but
must not be described as fused GPU grouped execution.

## What the diagnostic phase measures

`benchmarks/profile_moe.py` is called by the same guarded, quality-gated
`benchmarks.measure_moe --phase diagnostics` entry. It uses the same selected
checkpoints, precision, padding policy and validation inputs. All wall time is
charged to the existing GPU budget, and all output stays local.

- Four alternating-order rounds compare live routing with precomputed routes
  on three fixed input groups, at batch sizes 1, 8 and 32. Replay logit errors and
  prediction disagreements are recorded. This is a diagnostic cost estimate:
  cached routes are not an eligible acceleration for unseen service requests.
- Two instrumented forwards record Router, dispatch (including expert GEMMs),
  other operators and synchronization calls. The named wrappers are restored
  immediately after the trace. Profiler times are not substituted for the
  uninstrumented latency/throughput measurements.
- Descendant ordinary `aten::mm` calls underneath `aten::_grouped_mm` provide
  direct evidence of per-group execution. Traces also record whether CUDA
  events were actually available.

The existing executed-shape FLOPs counter includes BMM capacity padding. Token
padding removal and expert capacity padding are distinct: the former is varied
for Dense, Narrow and MoE alike; the latter is additional work specific to BMM.

[PyTorch profiler reference](https://docs.pytorch.org/docs/2.10/profiler.html)

Paired accuracy differences against D1 and N1 are also summarised from saved
FP32 validation logits using 2,000 class-stratified bootstrap samples. These
intervals are exploratory and conditional on the selected checkpoints. The
same validation set selected epochs, so they are not independent test evidence
or uncertainty across training seeds. They do not alter the frozen H1/H2 gates.
