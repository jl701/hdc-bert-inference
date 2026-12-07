"""CPU-only, local checkpoint conversion; preserve direct CLS and layer widths."""
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from benchmarks.stage2_common import OUT, BASE, setup, model_for, run_identity
from benchmarks.moe_protocol import write_json, file_hash, load_data, stratified


def export_hf_dense(model, folder, tokenizer_path):
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, value in model.state_dict().items():
        key = key.replace(".ffn.up.", ".intermediate.dense.")
        key = key.replace(".ffn.down.", ".output.dense.")
        key = key.replace(".norm.", ".output.LayerNorm.")
        state[key] = value.contiguous()
    if any("pooler" in k for k in state):
        raise RuntimeError("Unexpected pooler; direct CLS model must not acquire tanh")
    save_file(state, str(folder / "model.safetensors"))
    config = model.bert.config.to_dict()
    config.update(architectures=["HdcBertForSequenceClassification"], hdc_direct_cls=True, head_dtype="model",
                  problem_type="single_label_classification", num_labels=4,
                  id2label={0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"},
                  label2id={"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3})
    write_json(folder / "config.json", config)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        path = Path(tokenizer_path) / name
        if path.exists():
            shutil.copy2(path, folder / name)
    # Round-trip on the existing HF encoder confirms remapping, no vLLM claim.
    from transformers import BertModel
    encoder = BertModel(model.bert.config, add_pooling_layer=False).eval()
    encoder.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("bert.")}, strict=True)
    ids = torch.tensor([[101, 2023, 2003, 1037, 3231, 102]])
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        actual = model.classifier(encoder(ids, attention_mask=mask).last_hidden_state[:, 0])
        reference = model(ids, mask)
    error = float((actual-reference).abs().max())
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
    return {"max_abs_logit_error": error, "parameter_keys": len(state),
            "pooler": "absent", "vllm_runtime_verified": False}


def export(variants):
    import onnx
    import onnxruntime as ort
    ort.disable_telemetry_events()
    from onnxruntime.transformers.float16 import convert_float_to_float16
    cfg, base, source = setup()
    data = load_data(source)["validation"]
    run = run_identity("export_cpu", {"variants": variants})
    records = []
    for variant in variants:
        target = OUT / "artifacts" / variant
        target.mkdir(parents=True, exist_ok=True)
        fp32 = target / "model_fp32.onnx"
        model = model_for(variant, attention="eager")
        start = time.perf_counter()
        if not fp32.exists():
            torch.onnx.export(model, (data["input_ids"][:2], data["attention_mask"][:2]),
                str(fp32), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                              "attention_mask": {0: "batch", 1: "sequence"}, "logits": {0: "batch"}},
                opset_version=17, dynamo=False, do_constant_folding=True)
        graph = onnx.load(str(fp32))
        onnx.checker.check_model(graph)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(fp32), sess_options=opts, providers=["CPUExecutionProvider"])
        comparisons = []
        for batch, length in ((1, 32), (2, 64), (4, 128)):
            ids = data["input_ids"][:batch, :length].contiguous()
            mask = data["attention_mask"][:batch, :length].contiguous()
            with torch.inference_mode():
                ref = model(ids, mask)
            actual = torch.from_numpy(session.run(None, {"input_ids": ids.numpy(),
                                                       "attention_mask": mask.numpy()})[0])
            torch.testing.assert_close(actual, ref, atol=2e-4, rtol=1e-4)
            comparisons.append({"batch": batch, "length": length,
                "max_abs_error": float((actual-ref).abs().max()),
                "prediction_equal": bool(torch.equal(actual.argmax(-1), ref.argmax(-1)))})
        del session
        half = target / "model_fp16.onnx"
        if not half.exists():
            converted = convert_float_to_float16(graph, keep_io_types=False, disable_shape_infer=False)
            onnx.save(converted, str(half))
        record = {"variant": variant, "export_seconds": time.perf_counter()-start,
            "cpu_onnx_comparisons": comparisons,
            "files": {p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size}
                      for p in (fp32, half)},
            "layer_widths": [3072]*6 + ([1536]*6 if variant == "N1" else [3072]*6),
            "padding": "compute_all", "pooler": "absent; classifier takes final CLS"}
        if variant == "D1":
            record["hf_direct_cls_export"] = export_hf_dense(model, target / "hf_direct_cls", cfg["model_path"])
        write_json(target / "conversion.json", record)
        records.append(record)
        print(json.dumps(record), flush=True)
    write_json(run / "summary.json", records)


def quantize(variant, count):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
        QuantFormat, QuantType, quantize_static, quantize_dynamic)
    cfg, base, source = setup()
    train = load_data(source)["train"]
    selected = stratified(train["labels"], count, 20261207)
    target = OUT / "artifacts" / variant
    source_onnx = target / "model_fp32.onnx"
    destination = target / "model_qdq_int8.onnx"
    if destination.exists():
        raise RuntimeError("Preserve existing quantized artifact")
    class Reader(CalibrationDataReader):
        def __init__(self):
            self.iterator = iter(selected)
        def get_next(self):
            idx = next(self.iterator, None)
            if idx is None:
                return None
            return {k: train[k][idx:idx+1].numpy() for k in ("input_ids", "attention_mask")}
    start = time.perf_counter()
    quantize_static(str(source_onnx), str(destination), Reader(), quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
        calibrate_method=CalibrationMethod.MinMax, op_types_to_quantize=["MatMul", "Gemm"],
        calibration_providers=["CPUExecutionProvider"],
        # ORT 1.23.2 clears rather than merges ranges at this optional limit;
        # omit it so every training example contributes to calibration.
        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True})
    write_json(target / "quantization.json", {"variant": variant, "method": "QDQ W8A8 per-channel weights, symmetric MinMax",
        "calibration_split": "train", "train_indices": selected, "calibration_samples": count,
        "seconds": time.perf_counter()-start, "source_sha256": file_hash(source_onnx),
        "output_sha256": file_hash(destination), "output_bytes": destination.stat().st_size,
        "accuracy_measured": False})


def export_bf16(variants):
    import onnx
    cfg, base, source = setup()
    data = load_data(source)["validation"]
    for variant in variants:
        target = OUT / "artifacts" / variant / "model_bf16.onnx"
        if target.exists():
            raise RuntimeError("Preserve existing BF16 artifact")
        model = model_for(variant, dtype=torch.bfloat16, attention="eager")
        started = time.perf_counter()
        with torch.inference_mode():
            torch.onnx.export(model, (data["input_ids"][:2], data["attention_mask"][:2]),
                str(target), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                              "attention_mask": {0: "batch", 1: "sequence"}, "logits": {0: "batch"}},
                opset_version=17, dynamo=False, do_constant_folding=True)
        onnx.checker.check_model(str(target))
        write_json(target.with_suffix(".conversion.json"), {"sha256": file_hash(target),
            "bytes": target.stat().st_size, "seconds": time.perf_counter()-started,
            "precision": "bf16", "gpu_qualification_pending": True, "test_used": False})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("export", "quantize", "bf16"), default="export")
    p.add_argument("--variants", nargs="+", choices=("D1", "N1"), default=["D1", "N1"])
    p.add_argument("--calibration-samples", type=int, default=128)
    args = p.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("Export/calibration job must be CPU-only")
    if args.phase == "export":
        export(args.variants)
    elif args.phase == "bf16":
        export_bf16(args.variants)
    else:
        for v in args.variants:
            quantize(v, args.calibration_samples)


if __name__ == "__main__":
    main()
