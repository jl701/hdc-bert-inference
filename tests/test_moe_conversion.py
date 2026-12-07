import copy
import unittest
import torch
from torch import nn
from transformers import BertConfig
from models.fixed_budget_moe import SparseFFN
from models.moe_bert import MoEBert


class ConversionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_all_experts_recovers_dense_and_shared_bias(self):
        up, down = nn.Linear(16, 32), nn.Linear(32, 16)
        parts = torch.randperm(32).reshape(4, 8)
        ffn = SparseFFN(up, down, parts)
        x = torch.randn(7, 16)
        ffn.all_experts = True
        actual, _ = ffn(x)
        expected = down(torch.nn.functional.gelu(up(x)))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(sum(p.numel() for p in ffn.parameters()),
                         sum(p.numel() for p in up.parameters()) +
                         sum(p.numel() for p in down.parameters()) + 4 * 17)

    def test_invalid_partition_rejected(self):
        with self.assertRaises(ValueError):
            SparseFFN(nn.Linear(4, 8), nn.Linear(8, 4), [[0, 1, 2, 3], [0, 5, 6, 7]])

    def make_model(self):
        config = BertConfig(vocab_size=31, hidden_size=16, intermediate_size=32,
            num_hidden_layers=3, num_attention_heads=4, hidden_dropout_prob=.1,
            attention_probs_dropout_prob=.1)
        config._attn_implementation = "eager"
        return MoEBert(config, num_labels=4, layers=[1, 2])

    def test_full_logits_recovery_and_parameter_count(self):
        dense = self.make_model().eval()
        original = copy.deepcopy(dense)
        parts = {str(i): torch.randperm(32).reshape(2, 16) for i in [1, 2]}
        moe = copy.deepcopy(dense).convert("moe", parts).eval()
        for i in [1, 2]:
            moe.bert.encoder.layer[i].ffn.all_experts = True
        dense.convert("dense")
        ids = torch.tensor([[1, 4, 5, 0], [1, 8, 9, 10]])
        mask = ids.ne(0).long()
        with torch.no_grad():
            a, b, c = original(ids, mask), dense(ids, mask), moe(ids, mask)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, c, atol=1e-6, rtol=1e-5)
        self.assertEqual(sum(p.numel() for p in moe.parameters()) -
                         sum(p.numel() for p in dense.parameters()), 2 * 2 * 17)

    def test_padding_omission_preserves_valid_outputs(self):
        dense = self.make_model().convert("dense").eval()
        ids = torch.tensor([[1, 5, 0, 0], [1, 6, 8, 0]])
        mask = ids.ne(0).long()
        with torch.no_grad():
            expected = dense(ids, mask)
            dense.pad_policy = "valid_only"
            actual = dense(ids, mask)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_gradient_crosses_frozen_attention_and_prefix_unchanged(self):
        model = self.make_model().convert("moe", {str(i):torch.arange(32).reshape(2,16) for i in [1,2]})
        model.configure_training()
        ids = torch.tensor([[1, 3, 4, 0], [1, 6, 9, 8]])
        before = {k:v.clone() for k,v in model.bert.encoder.layer[0].state_dict().items()}
        logits, _, _ = model(ids, ids.ne(0), auxiliary=True)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2])).backward()
        for i in [1,2]:
            f=model.bert.encoder.layer[i].ffn
            self.assertGreater(float(f.router.weight.grad.abs().sum()),0)
            self.assertGreater(float(f.w1.grad.abs().sum()),0)
            self.assertTrue(all(p.grad is None for p in model.bert.encoder.layer[i].attention.parameters()))
        self.assertTrue(all(p.grad is None for p in model.bert.encoder.layer[0].parameters()))
        for k,v in before.items():
            self.assertTrue(torch.equal(v,model.bert.encoder.layer[0].state_dict()[k]))


if __name__ == "__main__":
    unittest.main()
