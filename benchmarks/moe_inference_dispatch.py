"""Inference-only dispatch candidates; frozen training implementation is intact."""
import torch
from torch.nn import functional as F

from benchmarks.moe_dispatch import compute_dtype, dispatch as reference_dispatch


def packed_top1(x, ids, gates, w1, b1, w2):
    """Two experts, one CPU split read, one input gather and one output scatter.

    Stable packing preserves each expert's token order. Unlike capacity-padded
    BMM, every expert matmul contains only its real assigned tokens. The inverse
    permutation is a copy, because Top-1 gives exactly one output per token.
    """
    n, hidden = x.shape
    if w1.shape[0] != 2 or ids.shape != (n, 1) or gates.shape != ids.shape:
        raise ValueError("packed_top1 requires exactly two experts and Top-1 routing")
    if not n:
        return x.new_empty((0, hidden))
    dtype = compute_dtype(x)
    order = ids[:, 0].argsort(stable=True)
    split = int((ids[:, 0] == 0).sum())
    packed = x.index_select(0, order)
    weights = gates[:, 0].index_select(0, order).to(dtype)
    values = []
    for expert, (start, end) in enumerate(((0, split), (split, n))):
        if start == end:
            continue
        h = F.gelu(F.linear(packed[start:end], w1[expert], b1[expert]))
        y = F.linear(h, w2[expert])
        values.append(y * weights[start:end, None])
    concatenated = torch.cat(values, dim=0) if len(values) == 2 else values[0]
    result = torch.empty((n, hidden), device=x.device, dtype=dtype)
    result.index_copy_(0, order, concatenated)
    return result


def dispatch(x, ids, gates, w1, b1, w2, backend="loop"):
    if backend == "packed_top1":
        return packed_top1(x, ids, gates, w1, b1, w2)
    return reference_dispatch(x, ids, gates, w1, b1, w2, backend)


def install_inference_dispatch():
    # Invoked only by the inference loader. Importing this module has no effect
    # on training, and all previous backend names delegate to the exact original.
    from models import fixed_budget_moe
    fixed_budget_moe.dispatch = dispatch
