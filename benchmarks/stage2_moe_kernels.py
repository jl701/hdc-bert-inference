# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Top-1 MoE kernels adapted for this BERT experiment.

Modified from vLLM, not an unmodified vLLM FusedMoE installation:
* v0.10.0 moe_align_block_size.py, Git blob 2c9ad509fa98e6f3c7e343e88d287681e514d3a5.
* v0.11.1 fused_moe.py, Git blob 2e042d85fcfcf051ec97717fece7f843a03c1008.
The four reference alignment stages retain upstream logic. The vectorized
E2/E4 alignment is a project adaptation of the same padded-block contract.
GEMM removes quantization, expert parallelism and fused gate weighting.
The upstream four-stage implementation credits SGLang commit
ba5112ff691d791a9e38c6c71f59324a5fcb49d0.

Source URLs and changes: docs/stage2_kernel_feasibility_20261207.md.
Apache-2.0 license: third_party/licenses/vllm_APACHE_2_0.txt.

Triton is lazy-imported; CPU reference tests do not import/initialize CUDA.
GPU execution is deliberately not tested at module import. IDs must come
from a valid Top-1 router; no host read is performed to validate their values.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F


@dataclass
class RoutePlan:
    sorted_ids: torch.Tensor
    expert_ids: torch.Tensor
    padded_count: torch.Tensor
    counts: torch.Tensor
    token_count: int
    block_m: int
    algorithm: str


def _check_shapes(x, ids, gates, w1, b1, w2):
    if x.ndim != 2 or w1.ndim != 3:
        raise ValueError("Expected x[N,H] and w1[E,W,H]")
    n, hidden = x.shape
    experts, width, incoming = w1.shape
    if experts not in (2, 4) or incoming != hidden:
        raise ValueError("Only E2/E4 with matching hidden dimensions are supported")
    if ids.shape != (n, 1) or gates.shape != (n, 1):
        raise ValueError("Only Top-1 routing is supported")
    if b1.shape != (experts, width) or w2.shape != (experts, hidden, width):
        raise ValueError("Expert matrix/bias dimensions do not match")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expert IDs must be int32/int64")
    if gates.dtype != torch.float32:
        raise ValueError("Supply original FP32 E*softmax router gates")
    tensors = (x, ids, gates, w1, b1, w2)
    if any(t.device != x.device for t in tensors):
        raise ValueError("All inputs must share one device")
    if any(t.dtype != x.dtype for t in (w1, b1, w2)):
        raise ValueError("Expert weights and input must share one inference dtype")
    if any(not t.is_contiguous() for t in tensors):
        raise ValueError("Contiguous tensors are required")
    return n, hidden, experts, width


def reference_top1(x, ids, gates, w1, b1, w2):
    """CPU oracle with the original operation/rounding order, before scale+b2."""
    n, hidden, experts, _ = _check_shapes(x, ids, gates, w1, b1, w2)
    if x.device.type != "cpu":
        raise ValueError("This reference is CPU-only; use original loop on GPU")
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= experts):
        raise ValueError("Invalid expert ID")
    result = x.new_empty((n, hidden))
    for e in range(experts):
        rows = torch.where(ids[:, 0] == e)[0]
        up = F.linear(x[rows], w1[e], b1[e])
        activated = F.gelu(up, approximate="none")
        down = F.linear(activated, w2[e])
        result[rows] = down * gates[rows].to(down.dtype)
    return result


def cpu_alignment(ids, experts, block_m=16):
    """Independent CPU oracle for the padded plan, never used by the backend."""
    if ids.device.type != "cpu" or ids.ndim != 2 or ids.shape[1] != 1:
        raise ValueError("CPU Top-1 IDs required")
    if experts not in (2, 4) or block_m not in (16, 32, 64):
        raise ValueError("Unsupported expert count or tile")
    flat = ids[:, 0].tolist()
    if any(i < 0 or i >= experts for i in flat):
        raise ValueError("Invalid expert ID")
    sorted_ids, expert_ids, counts = [], [], []
    for e in range(experts):
        selected = [i for i, eid in enumerate(flat) if eid == e]
        counts.append(len(selected))
        padded = ((len(selected) + block_m - 1) // block_m) * block_m
        sorted_ids.extend(selected + [len(flat)] * (padded - len(selected)))
        expert_ids.extend([e] * (padded // block_m))
    return {"sorted_ids": sorted_ids, "expert_ids": expert_ids,
            "counts": counts, "padded_count": len(sorted_ids)}


def executed_ffn_flops(counts, hidden=768, width=1536, block_m=16):
    """CPU reporting helper. Excludes router, GELU, bias and memory operations.

    Counts include every token actually routed, including PAD in compute_all.
    Padding is expert-block padding, not sequence-padding removal.
    """
    if isinstance(counts, torch.Tensor):
        if counts.device.type != "cpu":
            raise ValueError("Copy counts outside timing before reporting FLOPs")
        counts = counts.tolist()
    counts = [int(v) for v in counts]
    if any(v < 0 for v in counts):
        raise ValueError("Negative expert load")
    actual_rows = sum(counts)
    padded_rows = sum(((v + block_m - 1) // block_m) * block_m for v in counts)
    return {"assigned_rows": actual_rows, "executed_padded_rows": padded_rows,
            "logical_matmul_flops": 4 * actual_rows * hidden * width,
            "executed_matmul_flops": 4 * padded_rows * hidden * width,
            "expert_padding_flops": 4 * (padded_rows - actual_rows) * hidden * width}


@lru_cache(maxsize=1)
def _load_triton_kernels():
    global triton, tl
    import triton
    import triton.language as tl

    @triton.jit
    def moe_align_block_size_stage1(
        topk_ids_ptr,
        tokens_cnts_ptr,
        num_experts: tl.constexpr,
        numel: tl.constexpr,
        tokens_per_thread: tl.constexpr,
    ):
        pid = tl.program_id(0)

        start_idx = pid * tokens_per_thread

        off_c = (pid + 1) * num_experts

        for i in range(tokens_per_thread):
            if start_idx + i < numel:
                idx = tl.load(topk_ids_ptr + start_idx + i)
                token_cnt = tl.load(tokens_cnts_ptr + off_c + idx)
                tl.store(tokens_cnts_ptr + off_c + idx, token_cnt + 1)


    @triton.jit
    def moe_align_block_size_stage2(
        tokens_cnts_ptr,
        num_experts: tl.constexpr,
    ):
        pid = tl.program_id(0)

        last_cnt = 0
        for i in range(1, num_experts + 1):
            token_cnt = tl.load(tokens_cnts_ptr + i * num_experts + pid)
            last_cnt = last_cnt + token_cnt
            tl.store(tokens_cnts_ptr + i * num_experts + pid, last_cnt)


    @triton.jit
    def moe_align_block_size_stage3(
        total_tokens_post_pad_ptr,
        tokens_cnts_ptr,
        cumsum_ptr,
        num_experts: tl.constexpr,
        block_size: tl.constexpr,
    ):
        last_cumsum = 0
        off_cnt = num_experts * num_experts
        for i in range(1, num_experts + 1):
            token_cnt = tl.load(tokens_cnts_ptr + off_cnt + i - 1)
            last_cumsum = last_cumsum + tl.cdiv(token_cnt, block_size) * block_size
            tl.store(cumsum_ptr + i, last_cumsum)
        tl.store(total_tokens_post_pad_ptr, last_cumsum)


    @triton.jit
    def moe_align_block_size_stage4(
        topk_ids_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        tokens_cnts_ptr,
        cumsum_ptr,
        num_experts: tl.constexpr,
        block_size: tl.constexpr,
        numel: tl.constexpr,
        tokens_per_thread: tl.constexpr,
    ):
        pid = tl.program_id(0)
        start_idx = tl.load(cumsum_ptr + pid)
        end_idx = tl.load(cumsum_ptr + pid + 1)

        for i in range(start_idx, end_idx, block_size):
            tl.store(expert_ids_ptr + i // block_size, pid)

        start_idx = pid * tokens_per_thread
        off_t = pid * num_experts

        for i in range(start_idx, tl.minimum(start_idx + tokens_per_thread,
                                             numel)):
            expert_id = tl.load(topk_ids_ptr + i)
            token_cnt = tl.load(tokens_cnts_ptr + off_t + expert_id)
            rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
            tl.store(sorted_token_ids_ptr + rank_post_pad, i)
            tl.store(tokens_cnts_ptr + off_t + expert_id, token_cnt + 1)

    @triton.jit
    def vector_counts(ids_ptr, counts_ptr, NUMEL: tl.constexpr,
                      BLOCK: tl.constexpr):
        expert = tl.program_id(0)
        rows = tl.arange(0, BLOCK)
        ids = tl.load(ids_ptr + rows, mask=rows < NUMEL, other=-1)
        selected = (ids == expert).to(tl.int32)
        tl.store(counts_ptr + expert, tl.sum(selected, axis=0))

    @triton.jit
    def vector_align(ids_ptr, counts_ptr, sorted_ptr, expert_ptr, padded_ptr,
                     NUMEL: tl.constexpr, EXPERTS: tl.constexpr,
                     BLOCK: tl.constexpr, BLOCK_M: tl.constexpr,
                     EXPERT_BLOCKS: tl.constexpr):
        expert = tl.program_id(0)
        es = tl.arange(0, EXPERTS)
        counts = tl.load(counts_ptr + es)
        rounded = tl.cdiv(counts, BLOCK_M) * BLOCK_M
        start = tl.sum(tl.where(es < expert, rounded, 0), axis=0)
        if expert == 0:
            tl.store(padded_ptr, tl.sum(rounded, axis=0))
        rows = tl.arange(0, BLOCK)
        ids = tl.load(ids_ptr + rows, mask=rows < NUMEL, other=-1)
        chosen = (ids == expert) & (rows < NUMEL)
        rank = tl.cumsum(chosen.to(tl.int32), axis=0) - 1
        tl.store(sorted_ptr + start + rank, rows, mask=chosen)
        blocks = tl.arange(0, EXPERT_BLOCKS)
        nblocks = tl.cdiv(tl.load(counts_ptr + expert), BLOCK_M)
        tl.store(expert_ptr + start // BLOCK_M + blocks,
                 expert, mask=blocks < nblocks)

    @triton.jit
    def expert_gemm(a_ptr, b_ptr, c_ptr, bias_ptr, sorted_ptr, expert_ptr,
                    padded_ptr, N: tl.constexpr, K: tl.constexpr,
                    EM: tl.constexpr, TOKENS: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                    HAS_BIAS: tl.constexpr):
        # vLLM v0.11.1 grouped block ordering and token gather/scatter.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(EM, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
        pid_n = (pid % num_pid_in_group) // group_size_m
        if pid_m * BLOCK_M >= tl.load(padded_ptr):
            return
        token_positions = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        tokens = tl.load(sorted_ptr + token_positions)
        token_mask = tokens < TOKENS
        expert = tl.load(expert_ptr + pid_m)
        columns = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        ks = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + tokens[:, None] * K + ks[None, :]
        b_ptrs = b_ptr + expert * N * K + columns[None, :] * K + ks[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs, token_mask[:, None] & (ks[None, :] < K - k * BLOCK_K), 0)
            b = tl.load(b_ptrs, ks[:, None] < K - k * BLOCK_K, 0)
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K
        if HAS_BIAS:
            acc += tl.load(bias_ptr + expert * N + columns)[None, :].to(tl.float32)
        # Deliberately no fused router weight: original rounds GEMM first.
        result = acc.to(c_ptr.dtype.element_ty)
        out_cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        tl.store(c_ptr + tokens[:, None] * N + out_cols[None, :],
                 result, token_mask[:, None] & (out_cols[None, :] < N))

    return {"triton": triton, "counts": vector_counts, "align": vector_align,
            "gemm": expert_gemm,
            "s1": moe_align_block_size_stage1, "s2": moe_align_block_size_stage2,
            "s3": moe_align_block_size_stage3, "s4": moe_align_block_size_stage4}


def make_plan(ids, experts, block_m=16, algorithm="vectorized"):
    """All counts, offsets and aligned assignment storage remain on the GPU."""
    if ids.device.type != "cuda" or ids.ndim != 2 or ids.shape[1] != 1:
        raise ValueError("CUDA Top-1 IDs required")
    if ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous():
        raise ValueError("Contiguous integer IDs required")
    if experts not in (2, 4) or block_m not in (16, 32, 64):
        raise ValueError("Unsupported expert count or tile")
    if algorithm not in ("vectorized", "vllm"):
        raise ValueError("Unknown alignment algorithm")
    n = ids.numel()
    if n < 1 or n > 16384:
        raise ValueError("This bounded microbenchmark supports 1..16384 tokens")
    kernels = _load_triton_kernels()
    triton = kernels["triton"]
    capacity = triton.cdiv(n + experts * (block_m - 1), block_m) * block_m
    sorted_ids = torch.full((capacity,), n, dtype=torch.int32, device=ids.device)
    expert_ids = torch.zeros((capacity // block_m,), dtype=torch.int32, device=ids.device)
    padded_count = torch.empty((1,), dtype=torch.int32, device=ids.device)
    if algorithm == "vectorized":
        counts = torch.empty((experts,), dtype=torch.int32, device=ids.device)
        block = triton.next_power_of_2(n)
        kernels["counts"][(experts,)](ids, counts, n, block)
        kernels["align"][(experts,)](
            ids, counts, sorted_ids, expert_ids, padded_count, n, experts,
            block, block_m, triton.next_power_of_2(triton.cdiv(n, block_m)))
    else:
        tokens_cnts = torch.zeros((experts + 1, experts), dtype=torch.int32, device=ids.device)
        cumsum = torch.zeros((experts + 1,), dtype=torch.int32, device=ids.device)
        per_thread = triton.cdiv(n, experts)
        kernels["s1"][(experts,)](ids, tokens_cnts, experts, n, per_thread)
        kernels["s2"][(experts,)](tokens_cnts, experts)
        kernels["s3"][(1,)](padded_count, tokens_cnts, cumsum, experts, block_m)
        # The final row is read-only in stage 4; preceding rows are rank cursors.
        counts = tokens_cnts[-1]
        kernels["s4"][(experts,)](
            ids, sorted_ids, expert_ids, tokens_cnts, cumsum,
            experts, block_m, n, per_thread)
    return RoutePlan(sorted_ids, expert_ids, padded_count, counts, n, block_m, algorithm)


def dispatch_top1(x, ids, gates, w1, b1, w2, *, block_m=16, block_n=64,
                  block_k=32, alignment="vectorized", return_plan=False):
    """Dropless GPU grouped GEMMs; excludes outer shared scale and output bias.

    Exact GELU and gate multiply stay as PyTorch ops to preserve rounding
    boundaries. The kernel's summation order still needs strict numerical and
    downstream live-route validation. No accuracy guarantee is implied.
    """
    n, hidden, experts, width = _check_shapes(x, ids, gates, w1, b1, w2)
    if x.device.type != "cuda" or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("The kernel requires CUDA BF16/FP16 inference")
    if hidden % 64 or width % 64:
        raise ValueError("This BERT adapter requires H and W divisible by 64")
    if block_n not in (32, 64, 128) or block_k not in (32, 64):
        raise ValueError("Unsupported GEMM tile")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, w1, b1, w2, gates)):
        raise ValueError("Inference-only kernel: use inference_mode/no_grad")
    if not n:
        output = x.new_empty((0, hidden))
        return (output, None) if return_plan else output
    plan = make_plan(ids, experts, block_m, alignment)
    kernels = _load_triton_kernels()
    triton = kernels["triton"]
    up = x.new_empty((n, width))
    down = x.new_empty((n, hidden))
    grid_up = (triton.cdiv(plan.sorted_ids.numel(), block_m) * triton.cdiv(width, block_n),)
    grid_down = (triton.cdiv(plan.sorted_ids.numel(), block_m) * triton.cdiv(hidden, block_n),)
    kernels["gemm"][grid_up](
        x, w1, up, b1, plan.sorted_ids, plan.expert_ids, plan.padded_count,
        width, hidden, plan.sorted_ids.numel(), n,
        block_m, block_n, block_k, 8, True, num_warps=4, num_stages=3)
    activated = F.gelu(up, approximate="none")
    kernels["gemm"][grid_down](
        activated, w2, down, b1, plan.sorted_ids, plan.expert_ids, plan.padded_count,
        hidden, width, plan.sorted_ids.numel(), n,
        block_m, block_n, block_k, 8, False, num_warps=4, num_stages=3)
    output = down * gates.to(down.dtype)
    return (output, plan) if return_plan else output


_selected_tile = (16, 64, 32)


def dispatch(x, ids, gates, w1, b1, w2, backend="loop"):
    if backend == "triton_top1":
        return dispatch_top1(x, ids, gates, w1, b1, w2,
                            block_m=_selected_tile[0], block_n=_selected_tile[1], block_k=_selected_tile[2])
    if backend == "triton_vllm_align":
        return dispatch_top1(x, ids, gates, w1, b1, w2, alignment="vllm")
    from benchmarks.moe_inference_dispatch import dispatch as previous
    return previous(x, ids, gates, w1, b1, w2, backend)


def install_triton_dispatch(tile=(16, 64, 32)):
    """Opt-in adapter; unchanged SparseFFN retains router, scale, b2 and losses."""
    global _selected_tile
    if tuple(tile) not in {(m,n,k) for m in (16,32,64) for n in (32,64,128) for k in (32,64)}:
        raise ValueError("Unsupported tile")
    _selected_tile = tuple(tile)
    from models import fixed_budget_moe
    fixed_budget_moe.dispatch = dispatch
