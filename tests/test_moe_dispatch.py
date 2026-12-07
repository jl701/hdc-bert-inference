import unittest
import torch
from torch import nn
from benchmarks.moe_dispatch import dispatch
from models.fixed_budget_moe import SparseFFN


class DispatchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(19)
        self.x = torch.randn(9, 8)
        self.w1 = torch.randn(4, 6, 8)
        self.b1 = torch.randn(4, 6)
        self.w2 = torch.randn(4, 8, 6)

    def test_fixed_routes_backends_empty_experts_and_top_two(self):
        for k in [1,2]:
            ids = torch.tensor([[0,2],[2,0],[0,2]]*3)[:,:k]
            gates = torch.rand(9,k)
            expected=dispatch(self.x,ids,gates,self.w1,self.b1,self.w2)
            for backend in ["packed_loop","bmm"]:
                actual=dispatch(self.x,ids,gates,self.w1,self.b1,self.w2,backend)
                torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)

    def test_unselected_expert_has_zero_gradient(self):
        w=self.w1.clone().requires_grad_()
        ids=torch.zeros(9,1,dtype=torch.long)
        out=dispatch(self.x,ids,torch.ones(9,1),w,self.b1,self.w2)
        out.square().sum().backward()
        self.assertGreater(float(w.grad[0].abs().sum()),0)
        self.assertEqual(float(w.grad[1:].abs().sum()),0)

    def test_backend_gradients_match(self):
        ids=torch.tensor([[0,2],[2,0],[3,2]]*3)
        grads=[]
        for backend in ["loop","packed_loop","bmm"]:
            x=self.x.clone().requires_grad_()
            w=self.w1.clone().requires_grad_()
            gates=torch.full((9,2),.5,requires_grad=True)
            out=dispatch(x,ids,gates,w,self.b1,self.w2,backend)
            out.square().mean().backward()
            grads.append((x.grad,w.grad,gates.grad))
        for trial in grads[1:]:
            for actual,expected in zip(trial,grads[0]):
                torch.testing.assert_close(actual,expected,atol=2e-5,rtol=1e-4)

    def test_auxiliary_excludes_padding_and_statistics_invariant(self):
        f=SparseFFN(nn.Linear(8,24),nn.Linear(24,8),torch.arange(24).reshape(4,6))
        valid=torch.tensor([1,1,1,0,0,0,0,0,0]).bool()
        y,aux=f(self.x,valid,auxiliary=True)
        _,expected=f(self.x[:3],auxiliary=True)
        plain,_=f(self.x)
        torch.testing.assert_close(aux,expected)
        torch.testing.assert_close(y,plain)

    def test_grouped_never_silently_falls_back(self):
        with self.assertRaises(ValueError):
            dispatch(self.x,torch.zeros(9,1,dtype=torch.long),torch.ones(9,1),
                     self.w1,self.b1,self.w2,"grouped")


if __name__ == "__main__":
    unittest.main()
