"""Dropless expert execution. All backends consume the same routing decisions."""
import torch
from torch.nn import functional as F


def compute_dtype(x):
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


def assignments(ids, experts):
    n, k = ids.shape
    order = ids.flatten().argsort(stable=True)
    expert = ids.flatten()[order]
    token = torch.arange(n, device=ids.device).repeat_interleave(k)[order]
    counts = torch.bincount(expert, minlength=experts)
    return order, expert, token, counts


def dispatch(x, ids, gates, w1, b1, w2, backend="loop"):
    """Return the weighted expert sum, excluding the shared output bias."""
    n, hidden = x.shape
    experts = w1.shape[0]
    if ids.shape != gates.shape or ids.shape[0] != n:
        raise ValueError("Routing shapes do not match inputs")
    if n == 0:
        return x.new_empty((0, hidden))
    dtype = compute_dtype(x)
    out = torch.zeros(n, hidden, device=x.device, dtype=dtype)
    if backend == "loop":
        for e in range(experts):
            token, slot = torch.where(ids == e)
            if token.numel() == 0:
                continue
            h = F.gelu(F.linear(x[token], w1[e], b1[e]))
            y = F.linear(h, w2[e])
            out.index_add_(0, token, y * gates[token, slot, None].to(y.dtype))
        return out
    order, expert, token, counts = assignments(ids, experts)
    weights = gates.flatten()[order].to(dtype)
    if backend == "packed_loop":
        starts = [0] + counts.cumsum(0).tolist()
        for e in range(experts):
            start, end = starts[e:e + 2]
            if start == end:
                continue
            t = token[start:end]
            h = F.gelu(F.linear(x[t], w1[e], b1[e]))
            y = F.linear(h, w2[e]) * weights[start:end, None]
            out.index_add_(0, t, y)
        return out
    if backend == "bmm":
        capacity = int(counts.max())
        starts = counts.cumsum(0) - counts
        position = torch.arange(len(token), device=x.device) - starts[expert]
        packed = x.new_zeros((experts, capacity, hidden))
        packed[expert, position] = x[token]
        h = torch.bmm(packed, w1.transpose(1, 2))
        h = F.gelu(h + b1[:, None, :].to(h.dtype))
        y = torch.bmm(h, w2.transpose(1, 2))
        out.index_add_(0, token, y[expert, position] * weights[:, None])
        return out
    if backend == "grouped":
        if x.device.type != "cuda" or dtype != torch.bfloat16:
            raise ValueError("This experiment's grouped backend requires CUDA BF16")
        offs = counts.cumsum(0).to(torch.int32)
        packed = x[token].to(dtype).contiguous()
        h = torch._grouped_mm(packed, w1.to(dtype).transpose(1, 2), offs=offs)
        h = F.gelu(h + b1.to(dtype)[expert])
        y = torch._grouped_mm(h, w2.to(dtype).transpose(1, 2), offs=offs)
        out.index_add_(0, token, y * weights[:, None])
        return out
    raise ValueError(f"Unknown backend: {backend}")
