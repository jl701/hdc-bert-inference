"""CPU contract tests only; these do not validate the CUDA/Triton kernels."""
import unittest

import torch
from torch.nn import functional as F

from benchmarks.moe_dispatch import dispatch as original_dispatch
from benchmarks.stage2_moe_kernels import (
    _check_shapes, cpu_alignment, executed_ffn_flops, reference_top1,
)


class Top1ContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9027)

    def fixture(self, experts=2, n=17, dtype=torch.float32):
        h, w = 8, 16
        x = torch.randn(n, h, dtype=dtype)
        w1 = torch.randn(experts, w, h, dtype=dtype) * 0.1
        b1 = torch.randn(experts, w, dtype=dtype) * 0.1
        w2 = torch.randn(experts, h, w, dtype=dtype) * 0.1
        ids = torch.randint(experts, (n, 1))
        gates = 0.2 + torch.rand(n, 1, dtype=torch.float32) * experts
        return x, ids, gates, w1, b1, w2

    def test_oracle_matches_frozen_loop_including_bf16_boundaries(self):
        for experts in (2, 4):
            for dtype in (torch.float32, torch.bfloat16):
                values = self.fixture(experts, dtype=dtype)
                expected = original_dispatch(*values, backend="loop")
                actual = reference_top1(*values)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_all_tokens_one_expert_and_empty_experts_are_dropless(self):
        for experts in (2, 4):
            values = list(self.fixture(experts))
            values[1].fill_(experts - 1)
            actual = reference_top1(*values)
            x, _, gates, w1, b1, w2 = values
            expected = F.linear(F.gelu(F.linear(x, w1[-1], b1[-1])), w2[-1])
            expected = expected * gates.to(expected.dtype)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_gate_not_renormalized_and_shared_bias_not_weighted(self):
        x, ids, gates, w1, b1, w2 = self.fixture(2)
        gates.fill_(1.75)
        ids.fill_(0)
        bare = F.linear(F.gelu(F.linear(x, w1[0], b1[0])), w2[0])
        dispatched = reference_top1(x, ids, gates, w1, b1, w2)
        scale, shared_bias = 1.3, torch.full((8,), 0.7)
        expected = bare * 1.75 * scale + shared_bias
        torch.testing.assert_close(dispatched * scale + shared_bias, expected)
        self.assertFalse(torch.allclose(dispatched, bare))
        wrong = (bare + shared_bias) * 1.75 * scale
        self.assertFalse(torch.allclose(expected, wrong))

    def test_top2_and_invalid_routes_fail_loudly(self):
        values = list(self.fixture(2))
        values[1] = values[1].repeat(1, 2)
        values[2] = values[2].repeat(1, 2)
        with self.assertRaisesRegex(ValueError, "Top-1"):
            _check_shapes(*values)
        values = list(self.fixture(4))
        values[1][0] = 4
        with self.assertRaisesRegex(ValueError, "Invalid expert"):
            reference_top1(*values)

    def test_alignment_is_stable_and_no_tokens_are_dropped(self):
        for experts in (2, 4):
            for n in (1, 17, 128, 257):
                ids = torch.randint(experts, (n, 1))
                plan = cpu_alignment(ids, experts)
                real = [v for v in plan["sorted_ids"] if v < n]
                self.assertEqual(sorted(real), list(range(n)))
                self.assertEqual(sum(plan["counts"]), n)
                self.assertEqual(plan["padded_count"] % 16, 0)
                for b, expert in enumerate(plan["expert_ids"]):
                    block = plan["sorted_ids"][16 * b:16 * (b + 1)]
                    rows = [v for v in block if v < n]
                    self.assertEqual(rows, sorted(rows))
                    self.assertTrue(all(int(ids[row, 0]) == expert for row in rows))
                self.assertLessEqual(plan["padded_count"], n + experts * 15)

    def test_expert_padding_and_logical_flops_are_separate(self):
        e2 = executed_ffn_flops([127, 1], hidden=768, width=1536)
        e4 = executed_ffn_flops([125, 1, 1, 1], hidden=768, width=768)
        self.assertEqual(e2["executed_padded_rows"], 144)
        self.assertEqual(e4["executed_padded_rows"], 176)
        self.assertEqual(e2["logical_matmul_flops"], 4 * 128 * 768 * 1536)
        self.assertEqual(e4["logical_matmul_flops"], e2["logical_matmul_flops"] // 2)
        self.assertGreater(e4["expert_padding_flops"], 0)
        for result in (e2, e4):
            self.assertEqual(result["logical_matmul_flops"] + result["expert_padding_flops"],
                             result["executed_matmul_flops"])


if __name__ == "__main__":
    unittest.main()
