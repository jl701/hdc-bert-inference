"""CPU-only checks of the staging contract, not vLLM model validation."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from vllm_stage2.client import classify, percentile, softmax
from vllm_stage2.contract import validate_config, require_loopback_namespace
from vllm_stage2.launch import command


def fixture_config():
    return {"model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
            "num_hidden_layers": 12, "num_attention_heads": 12, "hidden_act": "gelu",
            "problem_type": "single_label_classification", "head_dtype": "model",
            "hdc_direct_cls": True, "architectures": ["HdcBertForSequenceClassification"],
            "id2label": {"0": "World", "1": "Sports", "2": "Business", "3": "Sci/Tech"}}


class ContractTests(unittest.TestCase):
    def test_dense_contract_and_wrong_model_rejection(self):
        validate_config(fixture_config())
        for key, wrong in (("intermediate_size", 1536), ("head_dtype", "float32"),
                           ("hdc_direct_cls", False), ("hidden_act", "gelu_new"),
                           ("architectures", ["BertForSequenceClassification"]),
                           ("is_decoder", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(dict(fixture_config(), **{key: wrong}))

    def test_native_windows_execution_stops_before_vllm_import(self):
        with patch("vllm_stage2.contract.platform.system", return_value="Windows"):
            with self.assertRaisesRegex(RuntimeError, "native Windows"):
                require_loopback_namespace()

    def test_command_local_binding_and_fixed_head_precision(self):
        args = command(Path("/models/d1"), 8100, "bfloat16", 32)
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--runner") + 1], "pooling")
        self.assertEqual(json.loads(args[args.index("--hf-overrides") + 1]), {"head_dtype": "model"})
        self.assertNotIn("--trust-remote-code", args)

    def test_probability_and_percentile_helpers(self):
        actual = softmax([1000, 1000, 1000, 1000])
        self.assertEqual(actual, [.25] * 4)
        self.assertEqual(percentile([4, 1, 3, 2], .5), 2.5)
        self.assertIsNone(percentile([], .99))

    def test_http_contract_keeps_raw_logits_and_response_order(self):
        class Response:
            status = 200
            def read(self):
                return json.dumps({"data": [
                    {"index": 1, "probs": [0, -1, -2, -3]},
                    {"index": 0, "probs": [4, 3, 2, 1]},
                ]}).encode()
        class Connection:
            def request(self, method, url, body, headers):
                self.request_body = json.loads(body)
            def getresponse(self):
                return Response()
        connection = Connection()
        values = classify(8100, [[101, 102], [101, 12, 102]], False, connection=connection)
        self.assertEqual(values, [[4, 3, 2, 1], [0, -1, -2, -3]])
        self.assertFalse(connection.request_body["use_activation"])
        self.assertFalse(connection.request_body["add_special_tokens"])

    def test_all_optional_sources_parse_without_dependency_import(self):
        for path in Path(__file__).parent.glob("*.py"):
            ast.parse(path.read_text("utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
