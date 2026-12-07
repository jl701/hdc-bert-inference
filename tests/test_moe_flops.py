import unittest
import torch
from torch import nn
from torch.profiler import profile,ProfilerActivity
from benchmarks.moe_dispatch import dispatch


class FlopsTests(unittest.TestCase):
    def test_uneven_bmm_padding_cost_matches_profiler(self):
        torch.set_num_threads(1);torch.manual_seed(1)
        n,h,e,width=7,8,3,4
        x=torch.randn(n,h);w1=torch.randn(e,width,h);w2=torch.randn(e,h,width);b1=torch.zeros(e,width)
        ids=torch.tensor([[0],[0],[0],[0],[0],[2],[2]]);gates=torch.ones(n,1)
        for backend,rows in [("loop",7),("packed_loop",7),("bmm",15)]:
            with profile(activities=[ProfilerActivity.CPU],with_flops=True) as p:
                dispatch(x,ids,gates,w1,b1,w2,backend)
            actual=sum(item.flops for item in p.key_averages() if item.key in {"aten::mm","aten::addmm","aten::bmm"})
            self.assertEqual(actual,4*rows*h*width)


if __name__=="__main__":unittest.main()
