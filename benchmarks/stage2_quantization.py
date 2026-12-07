"""Adapt constant INT32 bias DQ nodes for TensorRT without recalibration.

The original QDQ model is immutable. Only standard-domain, all-constant,
INT32-input DequantizeLinear nodes with FP32 scales are folded. All other nodes
and original initializers are preserved, including now-unused quantization
metadata. CPU parity uses the same validation inputs and disables ORT graph
optimizations on both sides to isolate this representation change.

Semantics: https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html#dequantizelinear-13
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "outputs/stage2_20261207/artifacts"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _broadcast_parameter(value, shape, axis):
    """ONNX scalar/one-element or per-axis broadcast; never NumPy trailing-axis guessing."""
    import numpy as np
    value = np.asarray(value)
    if value.ndim > 1 or value.size == 0:
        raise ValueError("Only nonempty scalar or one-dimensional DQ parameters are supported")
    if value.size == 1:
        return value.reshape(())
    rank = len(shape)
    if not -rank <= axis < rank:
        raise ValueError("Per-axis DQ axis is out of bounds")
    axis %= rank
    if value.shape[0] != shape[axis]:
        raise ValueError("Per-axis DQ parameter length does not match the quantized dimension")
    result_shape = [1] * rank
    result_shape[axis] = value.shape[0]
    return value.reshape(result_shape)


def dequantize_int32_fp32(value, scale, zero_point=None, *, axis=1):
    """Implement the supported ONNX INT32 DQ case with explicit FP32 arithmetic.

    INT32 DQ has zero point zero in the operator specification. Reject nonzero
    values instead of treating an invalid graph as a supported quantization
    variant. FP16/BF16 output and blocked quantization are deliberately outside
    this adapter's scope; their replacement with FP32 would change semantics.
    """
    import numpy as np
    value, scale = np.asarray(value), np.asarray(scale)
    if value.dtype != np.dtype("int32") or scale.dtype != np.dtype("float32"):
        raise ValueError("This adapter only folds INT32 DQ with FP32 scales")
    if not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Quantization scales must be positive and finite")
    expanded_scale = _broadcast_parameter(scale, value.shape, axis)
    if zero_point is None:
        expanded_zero = np.float32(0)
    else:
        zero_point = np.asarray(zero_point)
        if zero_point.dtype != value.dtype or zero_point.shape != scale.shape:
            raise ValueError("DQ zero-point type and shape must match the INT32 input and scale")
        if np.any(zero_point != 0):
            raise ValueError("ONNX INT32 dequantization requires zero point zero")
        expanded_zero = _broadcast_parameter(zero_point, value.shape, axis).astype(np.float32)
    output = np.multiply(np.subtract(value.astype(np.float32), expanded_zero,
                                     dtype=np.float32), expanded_scale, dtype=np.float32)
    if output.shape != value.shape or not np.isfinite(output).all():
        raise ValueError("DQ folding changed the shape or produced nonfinite values")
    # np.ascontiguousarray promotes a scalar to shape (1,), which would violate
    # the DQ shape contract. np.array(..., order='C') preserves scalar rank.
    return np.array(output, dtype=np.float32, copy=True, order="C")


def _constant_arrays(graph):
    """Graph-input initializers remain overridable and therefore are not constants."""
    import numpy as np
    from onnx import helper, numpy_helper
    graph_inputs = {item.name for item in graph.input}
    constants = {value.name: numpy_helper.to_array(value) for value in graph.initializer
                 if value.name not in graph_inputs}
    for node in graph.node:
        if node.op_type != "Constant" or node.domain not in ("", "ai.onnx") or len(node.output) != 1:
            continue
        attributes = {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}
        if "value" in attributes:
            constants[node.output[0]] = numpy_helper.to_array(attributes["value"])
        elif "value_float" in attributes:
            constants[node.output[0]] = np.array(attributes["value_float"], dtype=np.float32)
        elif "value_floats" in attributes:
            constants[node.output[0]] = np.array(attributes["value_floats"], dtype=np.float32)
        elif "value_int" in attributes:
            constants[node.output[0]] = np.array(attributes["value_int"], dtype=np.int64)
        elif "value_ints" in attributes:
            constants[node.output[0]] = np.array(attributes["value_ints"], dtype=np.int64)
    return constants


def quantization_roles(model):
    roles = defaultdict(set)
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx") or node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if node.input and node.input[0]:
            roles[node.input[0]].add("quantized_data" if node.op_type == "DequantizeLinear" else "unquantized_data")
        if len(node.input) > 1 and node.input[1]:
            roles[node.input[1]].add("scale")
        if len(node.input) > 2 and node.input[2]:
            roles[node.input[2]].add("zero_point")
    return roles


def initializer_statistics(model, *, original_roles=None, folded_names=()):
    from onnx import TensorProto, numpy_helper
    roles = quantization_roles(model)
    if original_roles is not None:
        for name, labels in original_roles.items():
            roles[name].update(labels)
    active = {name for node in model.graph.node for name in node.input}
    active.update(item.name for item in model.graph.output)
    folded_names = set(folded_names)
    by_dtype, by_role = {}, {}
    totals = dict(tensors=0, scalar_elements=0, payload_bytes=0,
                  active_tensors=0, active_scalar_elements=0, active_payload_bytes=0,
                  retained_unused_tensors=0, retained_unused_scalar_elements=0, retained_unused_payload_bytes=0)
    for initializer in model.graph.initializer:
        array = numpy_helper.to_array(initializer)
        dtype = TensorProto.DataType.Name(initializer.data_type)
        labels = roles.get(initializer.name, set())
        if initializer.name in folded_names:
            role = "folded_fp32_constant"
        elif "scale" in labels or "zero_point" in labels:
            role = "+".join(sorted(labels & {"scale", "zero_point"}))
        elif "quantized_data" in labels:
            role = "quantized_data"
        else:
            role = "other_data_or_constants"
        is_active = initializer.name in active
        values = dict(tensors=1, scalar_elements=int(array.size), payload_bytes=int(array.nbytes))
        values.update({("active_" if is_active else "retained_unused_") + key: value
                       for key, value in list(values.items())})
        for group in (totals, by_dtype.setdefault(dtype, {}), by_role.setdefault(role, {})):
            for key, value in values.items():
                group[key] = group.get(key, 0) + value
    quant_metadata = {key: sum(group.get(key, 0) for role, group in by_role.items()
                              if "scale" in role or "zero_point" in role)
                      for key in ("tensors", "scalar_elements", "payload_bytes", "active_payload_bytes",
                                  "retained_unused_payload_bytes")}
    return dict(totals=totals, by_dtype=by_dtype, by_role=by_role,
        quantization_scale_and_zero_point=quant_metadata,
        constant_nodes=sum(node.op_type == "Constant" for node in model.graph.node),
        note="Counts describe serialized graph initializers, not trainable model parameters; Constant-node tensors and protobuf overhead are excluded. Original unused initializers are retained deliberately.")


def fold_constant_int32_dq(model):
    """Return a new ModelProto; preserve every non-target node and old initializer."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    converted = onnx.ModelProto()
    converted.CopyFrom(model)
    opset = next((item.version for item in converted.opset_import if item.domain in ("", "ai.onnx")), None)
    if opset is None or not 10 <= opset <= 18:
        raise ValueError("This adapter is validated only for standard ONNX opsets 10 through 18")
    if converted.graph.sparse_initializer:
        raise ValueError("Sparse initializers are outside this adapter's scope")
    constants = _constant_arrays(converted.graph)
    initializer_names = {item.name for item in converted.graph.initializer}
    retained, folded, skipped = [], [], []
    for index, node in enumerate(converted.graph.node):
        target = node.op_type == "DequantizeLinear" and node.domain in ("", "ai.onnx")
        if not target:
            retained.append(node)
            continue
        required = [name for name in node.input if name]
        reason = None
        if not 2 <= len(node.input) <= 3 or len(node.output) != 1:
            reason = "unsupported_node_arity"
        elif not all(name in constants for name in required):
            reason = "input_is_not_an_immutable_constant"
        elif constants[node.input[0]].dtype != np.dtype("int32"):
            reason = "input_is_not_int32"
        elif constants[node.input[1]].dtype != np.dtype("float32"):
            reason = "output_would_not_be_fp32"
        if reason:
            retained.append(node)
            skipped.append(dict(index=index, name=node.name, reason=reason))
            continue
        attributes = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        if set(attributes) - {"axis"} or (opset < 13 and attributes):
            retained.append(node)
            skipped.append(dict(index=index, name=node.name, reason="unsupported_DQ_attributes"))
            continue
        value, scale = (constants[node.input[0]], constants[node.input[1]])
        zero = constants[node.input[2]] if len(node.input) > 2 and node.input[2] else None
        axis = int(attributes.get("axis", 1))
        if opset < 13 and scale.size != 1:
            raise ValueError("Per-axis quantization is not supported before opset 13")
        result = dequantize_int32_fp32(value, scale, zero, axis=axis)
        name = node.output[0]
        if not name or name in initializer_names:
            raise ValueError("Folded output conflicts with an existing initializer")
        converted.graph.initializer.append(numpy_helper.from_array(result, name=name))
        initializer_names.add(name)
        constants[name] = result
        folded.append(dict(index=index, node_name=node.name, output=name,
            input_names=list(node.input), shape=list(value.shape), elements=int(value.size),
            axis=axis, scale_shape=list(scale.shape), zero_point_present=zero is not None,
            output_dtype="FLOAT", output_payload_bytes=int(result.nbytes),
            output_payload_sha256=hashlib.sha256(result.tobytes()).hexdigest()))
    del converted.graph.node[:]
    converted.graph.node.extend(retained)
    onnx.checker.check_model(converted)
    return converted, dict(opset=opset, folded=folded, skipped=skipped,
        nodes_before=len(model.graph.node), nodes_after=len(converted.graph.node),
        node_types_before=dict(Counter(node.op_type for node in model.graph.node)),
        node_types_after=dict(Counter(node.op_type for node in converted.graph.node)))


def adapt_file(source, destination):
    import onnx
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Never overwrite the original quantized model")
    if destination.exists():
        raise FileExistsError("Preserve the existing adapted model: " + str(destination))
    if not source.is_file():
        raise FileNotFoundError(source)
    original_hash = file_hash(source)
    model = onnx.load(str(source), load_external_data=True)
    onnx.checker.check_model(model)
    roles = quantization_roles(model)
    original_stats = initializer_statistics(model, original_roles=roles)
    converted, summary = fold_constant_int32_dq(model)
    if not summary["folded"]:
        raise RuntimeError("No eligible constant INT32 DQ nodes; no adapter artifact written")
    converted_stats = initializer_statistics(converted, original_roles=roles,
        folded_names=[row["output"] for row in summary["folded"]])
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects earlier artifacts even if another process wins
    # the race after the existence check. The source is never opened for writing.
    with destination.open("xb") as stream:
        onnx.save_model(converted, stream, save_as_external_data=False)
    if file_hash(source) != original_hash:
        raise RuntimeError("Original source changed while creating its representation adapter")
    summary.update(source=str(source), destination=str(destination),
        source_sha256=original_hash, source_bytes=source.stat().st_size,
        destination_sha256=file_hash(destination), destination_bytes=destination.stat().st_size,
        source_unchanged=True, initializer_before=original_stats, initializer_after=converted_stats,
        recalibrated=False, mathematical_change=False, original_initializers_retained=True)
    return summary


def cpu_parity(source, destination, *, shapes=((1, 32), (8, 64), (32, 128)), threads=4, seed=20261207):
    import numpy as np
    import onnxruntime as ort
    import torch
    if len(set(shapes)) < 3:
        raise ValueError("At least three distinct input shapes are required")
    if any(batch < 1 or length < 2 or length > 128 for batch, length in shapes):
        raise ValueError("Invalid parity input shapes")
    if threads < 1:
        raise ValueError("CPU thread count must be positive")
    ort.disable_telemetry_events()
    torch.set_num_threads(threads)
    config_path = ROOT / "configs/moe_agnews_20261205.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_data = Path(config["source_run"]) / "data.pt"
    raw = torch.load(source_data, map_location="cpu", weights_only=True, mmap=True)
    validation = raw["validation"]
    del raw
    maximum_batch = max(batch for batch, _ in shapes)
    if maximum_batch > len(validation["labels"]):
        raise ValueError("Parity batch exceeds validation size")
    indices = np.random.default_rng(seed).permutation(len(validation["labels"]))[:maximum_batch].tolist()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    start = time.perf_counter()
    before = ort.InferenceSession(str(source), sess_options=options, providers=["CPUExecutionProvider"])
    source_load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    after = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
    destination_load_seconds = time.perf_counter() - start
    records = []
    for batch, length in shapes:
        selected = indices[:batch]
        inputs = {key: validation[key][selected, :length].contiguous().numpy()
                  for key in ("input_ids", "attention_mask")}
        start = time.perf_counter()
        expected = before.run(None, inputs)
        actual = after.run(None, inputs)
        outputs = []
        if len(expected) != len(actual):
            raise RuntimeError("Output count changed after representation adaptation")
        for index, (left, right) in enumerate(zip(expected, actual)):
            finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
            same_shape = left.shape == right.shape
            same = bool(same_shape and left.dtype == right.dtype
                        and left.tobytes(order="C") == right.tobytes(order="C"))
            diff = np.abs(left.astype(np.float64) - right.astype(np.float64)) if same_shape else None
            agreement = float(np.mean(left.argmax(-1) == right.argmax(-1))) if same_shape and left.ndim == 2 else None
            outputs.append(dict(output_index=index, shape_before=list(left.shape), shape_after=list(right.shape),
                finite=finite, bitwise_equal=same, max_abs_error=float(diff.max()) if diff is not None else None,
                prediction_agreement=agreement))
        records.append(dict(batch_size=batch, sequence_length=length, validation_indices=selected,
            seconds=time.perf_counter() - start, outputs=outputs,
            passed=all(item["bitwise_equal"] and item["finite"] for item in outputs)))
    return dict(provider="CPUExecutionProvider", graph_optimization="ORT_DISABLE_ALL",
        purpose="Representation-equivalence check; these CPU timings are not inference performance claims",
        acceptance="bitwise identical finite logits, with unchanged classification predictions",
        source_load_seconds=source_load_seconds, destination_load_seconds=destination_load_seconds,
        threads=threads, seed=seed, validation_only=True, test_used=False,
        source_data=str(source_data), source_data_sha256=file_hash(source_data),
        shapes=records, passed=all(item["passed"] for item in records),
        max_abs_logit_error=max(item["max_abs_error"] for record in records for item in record["outputs"]
                                if item["max_abs_error"] is not None),
        onnxruntime_version=ort.__version__)


def self_test():
    """Tiny CPU-only tests, embedded to keep this task's changes in one file."""
    import tempfile
    import unittest
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def tiny_model(dtype=np.int32, *, overridable=False):
        value = numpy_helper.from_array(np.array([3, -5, 17], dtype=dtype), "x")
        scale = numpy_helper.from_array(np.array(.125, dtype=np.float32), "scale")
        node = helper.make_node("DequantizeLinear", ["x", "scale"], ["y"], name="bias_dq")
        inputs = [helper.make_tensor_value_info("x", value.data_type, [3])] if overridable else []
        graph = helper.make_graph([node], "constant_bias", inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])], [value, scale])
        result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        result.ir_version = 10
        return result

    class Tests(unittest.TestCase):
        def test_scalar_and_integer_cast_are_fp32(self):
            values = np.array([-2147483648, 16777217, 2147483647], dtype=np.int32)
            result = dequantize_int32_fp32(values, np.array(.125, dtype=np.float32))
            np.testing.assert_array_equal(result, values.astype(np.float32) * np.float32(.125))
            self.assertEqual(result.dtype, np.dtype("float32"))

        def test_per_axis_and_negative_axis_broadcast(self):
            values = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
            scale = np.array([.25, .5, 2], dtype=np.float32)
            zero = np.zeros(3, dtype=np.int32)
            result = dequantize_int32_fp32(values, scale, zero, axis=1)
            expected = np.stack([values[:, i, :].astype(np.float32) * scale[i] for i in range(3)], axis=1)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(result, dequantize_int32_fp32(values, scale, zero, axis=-2))

        def test_scalar_shape_is_preserved(self):
            result = dequantize_int32_fp32(np.array(7, dtype=np.int32), np.array(.5, dtype=np.float32))
            self.assertEqual(result.shape, ())

        def test_invalid_broadcast_and_nonzero_int32_zero_are_rejected(self):
            values = np.ones((2, 3), dtype=np.int32)
            with self.assertRaises(ValueError):
                dequantize_int32_fp32(values, np.ones(2, dtype=np.float32), axis=1)
            with self.assertRaises(ValueError):
                dequantize_int32_fp32(values, np.ones(3, dtype=np.float32), axis=2)
            with self.assertRaises(ValueError):
                dequantize_int32_fp32(values, np.ones(3, dtype=np.float32), np.ones(3, dtype=np.int32), axis=1)

        def test_only_int32_immutable_dq_is_folded(self):
            for model in (tiny_model(np.int8), tiny_model(overridable=True)):
                converted, summary = fold_constant_int32_dq(model)
                self.assertEqual(summary["folded"], [])
                self.assertEqual(converted.SerializeToString(), model.SerializeToString())

        def test_original_initializers_are_unchanged(self):
            model = tiny_model()
            original = model.SerializeToString()
            converted, summary = fold_constant_int32_dq(model)
            self.assertEqual(model.SerializeToString(), original)
            self.assertEqual(len(summary["folded"]), 1)
            self.assertEqual(len(converted.graph.node), 0)
            self.assertEqual([x.SerializeToString() for x in converted.graph.initializer[:2]],
                             [x.SerializeToString() for x in model.graph.initializer])

        def test_file_protection(self):
            with tempfile.TemporaryDirectory(prefix="hdc_dq_adapter_") as folder:
                source, destination = Path(folder) / "original.onnx", Path(folder) / "adapted.onnx"
                onnx.save_model(tiny_model(), str(source))
                original = source.read_bytes()
                with self.assertRaises(ValueError):
                    adapt_file(source, source)
                summary = adapt_file(source, destination)
                adapted = destination.read_bytes()
                self.assertTrue(summary["source_unchanged"])
                with self.assertRaises(FileExistsError):
                    adapt_file(source, destination)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(destination.read_bytes(), adapted)

        def test_tiny_ort_cpu_parity(self):
            import onnxruntime as ort
            ort.disable_telemetry_events()
            model = tiny_model()
            converted, _ = fold_constant_int32_dq(model)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            before = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
            after = ort.InferenceSession(converted.SerializeToString(), options, providers=["CPUExecutionProvider"])
            np.testing.assert_array_equal(before.run(None, {})[0], after.run(None, {})[0])

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--variant", choices=("D1", "N1"), default="N1")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--shapes", nargs="+", default=["1x32", "8x64", "32x128"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"", "-1"}:
        raise RuntimeError("Run this CPU adapter through stage2_entry cpu; GPU must be hidden")
    source = args.source or ARTIFACTS / args.variant / "model_qdq_int8.onnx"
    destination = args.output or source.with_name("model_qdq_int8_trt.onnx")
    report_path = args.report or destination.with_suffix(".adapter.json")
    if report_path.resolve() in {source.resolve(), destination.resolve()}:
        raise ValueError("The JSON report must not share either model path")
    if report_path.exists():
        raise FileExistsError("Preserve previous adapter report: " + str(report_path))
    shapes = [tuple(int(value) for value in shape.lower().split("x")) for shape in args.shapes]
    if any(len(shape) != 2 for shape in shapes):
        raise ValueError("Shapes must use BxL syntax")
    started = time.perf_counter()
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), variant=args.variant,
        change="Constant INT32 DQ represented as FP32 initializer; no recalibration or new model training",
        spec_url="https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html#dequantizelinear-13",
        cpu_only=True, parity_passed=False)
    try:
        report["adaptation"] = adapt_file(source, destination)
        report["parity"] = cpu_parity(source, destination, shapes=shapes, threads=args.threads)
        report["parity_passed"] = report["parity"]["passed"]
        if not report["parity_passed"]:
            raise RuntimeError("CPU parity failed; preserve the failed artifact but do not qualify it for inference")
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps(dict(report=str(report_path), output=str(destination),
        folded_nodes=len(report["adaptation"]["folded"]), parity_passed=report["parity_passed"],
        max_abs_logit_error=report["parity"]["max_abs_logit_error"],
        elapsed_seconds=report["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()
