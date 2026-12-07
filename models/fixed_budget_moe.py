"""FFN shards with one output bias and differentiable full-softmax routing."""
import torch
from torch import nn
from torch.nn import functional as F
from benchmarks.moe_dispatch import dispatch


class DenseFFN(nn.Module):
    def __init__(self, up, down):
        super().__init__()
        self.up, self.down = up, down

    def forward(self, x, valid=None, **kwargs):
        return self.down(F.gelu(self.up(x))), x.new_zeros(())


class SparseFFN(nn.Module):
    def __init__(self, up, down, partition, top_k=1):
        super().__init__()
        partition = torch.as_tensor(partition, dtype=torch.long)
        e, width = partition.shape
        if not 1 <= top_k <= e:
            raise ValueError("Invalid top_k")
        if sorted(partition.flatten().tolist()) != list(range(up.out_features)):
            raise ValueError("Partition must cover each intermediate neuron once")
        self.experts, self.width, self.top_k = e, width, top_k
        self.w1 = nn.Parameter(up.weight.detach()[partition].clone())
        self.b1 = nn.Parameter(up.bias.detach()[partition].clone())
        self.w2 = nn.Parameter(torch.stack([down.weight.detach()[:, s] for s in partition]))
        self.b2 = nn.Parameter(down.bias.detach().clone())
        self.router = nn.Linear(up.in_features, e)
        nn.init.normal_(self.router.weight, std=0.001)
        nn.init.zeros_(self.router.bias)
        self.register_buffer("partition", partition)
        self.register_buffer("scale", torch.tensor(1.0))
        self.backend = "loop"
        self.all_experts = False

    def route(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            probabilities = F.softmax(self.router(x.float()), dim=-1)
        ids = probabilities.topk(self.top_k, dim=-1).indices
        gates = probabilities.gather(1, ids) * self.experts
        return ids, gates, probabilities

    def all_sum(self, x):
        values = [F.linear(F.gelu(F.linear(x, self.w1[e], self.b1[e])), self.w2[e])
                  for e in range(self.experts)]
        y = torch.stack(values).sum(0)
        return y + self.b2.to(y.dtype)

    def forward(self, x, valid=None, auxiliary=False, route=None, recorder=None):
        if self.all_experts:
            return self.all_sum(x), x.new_zeros(())
        if route is None:
            ids, gates, probabilities = self.route(x)
        else:
            ids, gates = route
            probabilities = None
        y = dispatch(x, ids, gates, self.w1, self.b1, self.w2, self.backend)
        y = y * self.scale.to(y.dtype) + self.b2.to(y.dtype)
        balance = x.new_zeros(())
        if auxiliary:
            if probabilities is None:
                raise ValueError("Auxiliary loss needs live router probabilities")
            valid = torch.ones(len(x), device=x.device) if valid is None else valid.float()
            denom = valid.sum().clamp_min(1)
            fractions = (F.one_hot(ids, self.experts).float() * valid[:, None, None]).sum((0, 1))
            fractions = fractions.detach() / (denom * self.top_k)
            p_mean = (probabilities * valid[:, None]).sum(0) / denom
            balance = self.experts * (fractions * p_mean).sum()
            self.last_load = fractions.detach()
        if recorder is not None:
            recorder.append((ids.detach(), gates.detach(), valid))
        return y, balance
