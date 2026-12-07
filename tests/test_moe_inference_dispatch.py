"""New dispatch correctness only; no repeat of pilot/model training tests."""
import unittest

import torch

from benchmarks.moe_dispatch import dispatch as reference
from benchmarks.moe_inference_dispatch import packed_top1


class PackedTop1Tests(unittest.TestCase):
    def test_dropless_with_mixed_and_empty_experts(self):
        torch.manual_seed(9)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(17, 16).to(dtype)
            w1 = torch.randn(2, 24, 16).to(dtype)
            b1 = torch.randn(2, 24).to(dtype)
            w2 = torch.randn(2, 16, 24).to(dtype)
            gates = torch.rand(17, 1) + 1
            for ids in (torch.arange(17).remainder(2)[:, None],
                        torch.zeros(17, 1, dtype=torch.long),
                        torch.ones(17, 1, dtype=torch.long)):
                expected = reference(x, ids, gates, w1, b1, w2, "loop")
                actual = packed_top1(x, ids, gates, w1, b1, w2)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            empty = packed_top1(x[:0], ids[:0], gates[:0], w1, b1, w2)
            self.assertEqual(empty.shape, (0, 16))

    def test_top2_is_explicitly_rejected(self):
        with self.assertRaisesRegex(ValueError, "Top-1"):
            packed_top1(torch.zeros(3, 4), torch.zeros(3, 2, dtype=torch.long),
                        torch.ones(3, 2), torch.zeros(2, 8, 4), torch.zeros(2, 8),
                        torch.zeros(2, 4, 8))


if __name__ == "__main__":
    unittest.main()
