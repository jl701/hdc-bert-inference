"""Local Stage 2 inference engines with explicit precision and device placement.

All GPU calls belong inside the caller's original GpuBudget context. Importing
this module does not initialize CUDA. Constructors warm/qualify their backend;
callers must exclude construction from steady-state timing, but report it.

References:
https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/python-api-docs.html
"""
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch


PRECISIONS = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
              "fp16": torch.float16, "float16": torch.float16,
              "fp32": torch.float32, "float32": torch.float32}
ONNX_FILES = {"fp32": "model_fp32.onnx", "float32": "model_fp32.onnx",
              "bf16": "model_bf16.onnx", "bfloat16": "model_bf16.onnx",
              "fp16": "model_fp16.onnx", "float16": "model_fp16.onnx",
              "int8": "model_qdq_int8.onnx"}


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inputs(ids, mask, device=None):
    if ids.device.type != "cuda" or mask.device != ids.device:
        raise ValueError("Backend inputs must be on the same CUDA device")
    if device is not None and ids.device != device:
        raise ValueError("Input CUDA device differs from backend device")
    if ids.dtype != torch.int64 or mask.dtype != torch.int64:
        raise ValueError("Input IDs and attention mask must be int64")
    if ids.ndim != 2 or mask.shape != ids.shape:
        raise ValueError("Expected matching [batch, sequence] inputs")
    if not ids.is_contiguous() or not mask.is_contiguous():
        raise ValueError("Make input tensors contiguous before timing")


def _onnx_path(artifact_root, variant, precision):
    if precision not in ONNX_FILES:
        raise ValueError("No exported ONNX artifact for precision " + precision)
    root = Path(artifact_root)
    path = root / variant / ONNX_FILES[precision]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


class TorchBackend:
    @torch.inference_mode()
    def __init__(self, variant, engine, precision, ids, mask):
        from benchmarks.stage2_common import model_for
        _inputs(ids, mask)
        self.device = ids.device
        self.shape = tuple(ids.shape)
        self.engine = engine
        self.graph = None
        self.compiled = None
        self.output = None
        self.metadata = {"engine": engine, "variant": variant, "precision": precision,
                         "attention": "sdpa", "pad_policy": "compute_all",
                         "output_lifetime": "until next invocation; clone if retained"}
        start = time.perf_counter()
        self.model = model_for(variant, PRECISIONS[precision], ids.device, "sdpa")
        if variant == "A":
            from benchmarks.stage2_moe_kernels import install_triton_dispatch
            from benchmarks.stage2_common import OUT
            selected = OUT / "moe_selected_tile.json"
            tile = json.loads(selected.read_text())["tile"] if selected.exists() else [16, 64, 32]
            install_triton_dispatch(tile)
            selected_backend = "packed_top1" if engine == "packed_eager" else "triton_top1"
            self.model.set_backend(selected_backend)
            self.metadata.update(moe_backend=selected_backend, moe_tile=tile)
        torch.cuda.synchronize(self.device)
        self.metadata["model_load_seconds"] = time.perf_counter() - start
        first = time.perf_counter()
        self.model(ids, mask)
        torch.cuda.synchronize(self.device)
        self.metadata["first_eager_call_seconds"] = time.perf_counter() - first
        if engine == "cuda_graph":
            self.ids, self.mask = ids.clone(), mask.clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(self.ids, self.mask)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            start = time.perf_counter()
            with torch.cuda.graph(self.graph):
                self.output = self.model(self.ids, self.mask)
            torch.cuda.synchronize(self.device)
            self.metadata["capture_seconds"] = time.perf_counter() - start
            self.metadata["input_copy_in_timing"] = True
        elif engine == "compile":
            import torch._inductor.config as inductor_config
            # The dedicated interpreter deliberately ignores external PYTHONPATH.
            # Avoid spawned compile workers missing this isolated dependency path.
            inductor_config.compile_threads = 1
            start = time.perf_counter()
            self.compiled = torch.compile(self.model, fullgraph=True, dynamic=False,
                                          mode="default")
            self.compiled(ids, mask)
            torch.cuda.synchronize(self.device)
            self.metadata.update(compile_first_call_seconds=time.perf_counter() - start,
                                 compile_mode="default", fullgraph=True, dynamic=False,
                                 compile_threads=1)

    @torch.inference_mode()
    def __call__(self, ids, mask):
        _inputs(ids, mask, self.device)
        if self.engine in {"cuda_graph", "compile"} and tuple(ids.shape) != self.shape:
            raise ValueError("Create a separate backend for each graph/compiled input shape")
        if self.engine == "cuda_graph":
            self.ids.copy_(ids)
            self.mask.copy_(mask)
            self.graph.replay()
            return self.output
        if self.engine == "compile":
            return self.compiled(ids, mask)
        return self.model(ids, mask)

    def close(self):
        torch.cuda.synchronize(self.device)
        self.graph = self.compiled = self.output = self.model = None
        self.ids = self.mask = None
        gc.collect()


def _profile_summary(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    counts, cpu_nodes = Counter(), []
    # Only integer/control-shape operations are acceptable CPU placements.
    shape_ops = {"Shape", "Size", "Gather", "Unsqueeze", "Squeeze", "Concat", "Slice",
                 "Reshape", "Expand", "Cast", "Add", "Sub", "Mul", "Div", "Range",
                 "Equal", "Where", "Constant", "ConstantOfShape", "Identity"}
    unexpected = []
    for row in records:
        args = row.get("args", {})
        provider = args.get("provider")
        if row.get("cat") != "Node" or not provider or "kernel_time" not in row.get("name", ""):
            continue
        op = args.get("op_name", "unknown")
        counts[(provider, op)] += 1
        if provider == "CPUExecutionProvider":
            node = {"name": row.get("name"), "op": op,
                    "input_type_shape": args.get("input_type_shape", [])}
            cpu_nodes.append(node)
            types = json.dumps(node["input_type_shape"]).lower()
            shape_only = op in {"Shape", "Size"} or (
                op in shape_ops and not any(t in types for t in ("float", "double", "bfloat")))
            if not shape_only:
                unexpected.append(node)
    return {"profile_path": str(path),
            "provider_op_counts": [{"provider": p, "op": o, "count": n}
                                   for (p, o), n in sorted(counts.items())],
            "cpu_shape_nodes": [x for x in cpu_nodes if x not in unexpected],
            "unexpected_cpu_compute_nodes": unexpected,
            "cuda_node_count": sum(n for (p, _), n in counts.items() if p == "CUDAExecutionProvider"),
            "scope": "One qualification call; profiling disabled in timed session"}


class OrtCudaBackend:
    @torch.inference_mode()
    def __init__(self, variant, precision, ids, mask, artifact_root):
        import onnxruntime as ort
        _inputs(ids, mask)
        ort.disable_telemetry_events()
        ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Installed ONNX Runtime has no CUDA Execution Provider")
        self.ort, self.device = ort, ids.device
        # CUDA's legacy default stream is represented by 0. ORT 1.23 can
        # interpret that option as "no user stream", so never use it as the
        # ownership proof for asynchronous execution.
        self.stream = torch.cuda.Stream(device=self.device)
        if not self.stream.cuda_stream:
            raise RuntimeError("ORT requires an explicit nonzero CUDA stream")
        self.run_options = ort.RunOptions()
        self.path = _onnx_path(artifact_root, variant, precision)
        self.providers = [("CUDAExecutionProvider", {
            "device_id": str(ids.device.index or 0),
            "user_compute_stream": str(self.stream.cuda_stream), "use_tf32": "0",
            "do_copy_in_default_stream": "1", "gpu_mem_limit": str(3 << 30)}),
            "CPUExecutionProvider"]
        self.metadata = {"engine": "ort_cuda", "variant": variant, "precision": precision,
                         "onnx_path": str(self.path), "onnx_sha256": _sha(self.path),
                         "version": ort.__version__, "io_binding": True, "use_tf32": False,
                         "stream_policy": "explicit nonzero stream with producer/consumer events; synchronous fallback unless ORT reports the identical handle",
                         "gpu_arena_limit_bytes": 3 << 30, "pad_policy": "compute_all"}
        self.output_cache = {}
        self.binding = None
        profile_dir = Path(artifact_root) / "provider_profiles"
        profile_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        opts = self._options()
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile_dir / (variant + "_" + precision + "_" + str(time.time_ns())))
        self.session = ort.InferenceSession(str(self.path), sess_options=opts, providers=self.providers)
        self._require_cuda()
        self._output_dtype()
        self(ids, mask)
        torch.cuda.synchronize(self.device)
        profile_path = self.session.end_profiling()
        self.metadata["placement"] = _profile_summary(profile_path)
        self.metadata["qualification_session_seconds"] = time.perf_counter() - start
        # Build an explicitly non-profiled session for clean benchmark timing.
        self.binding = None
        self.session = None
        gc.collect()
        placement = self.metadata["placement"]
        if not placement["cuda_node_count"]:
            raise RuntimeError("No CUDA nodes observed in ORT placement profile: " + profile_path)
        if placement["unexpected_cpu_compute_nodes"]:
            raise RuntimeError("ORT would execute model computation on CPU; inspect " + profile_path)
        start = time.perf_counter()
        self.session = ort.InferenceSession(str(self.path), sess_options=self._options(), providers=self.providers)
        self._require_cuda()
        self._output_dtype()
        self.metadata["session_load_seconds"] = time.perf_counter() - start
        self.metadata["providers"] = self.session.get_providers()
        self.metadata["provider_options"] = self.session.get_provider_options()
        start = time.perf_counter()
        self(ids, mask)
        torch.cuda.synchronize(self.device)
        self.metadata["first_call_seconds"] = time.perf_counter() - start

    def _options(self):
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 2
        return options

    def _require_cuda(self):
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ORT failed to initialize CUDA EP; refusing CPU-only fallback")
        self.session.disable_fallback()
        actual = self.session.get_provider_options().get("CUDAExecutionProvider", {})
        reported = str(actual.get("user_compute_stream", ""))
        enabled = str(actual.get("has_user_compute_stream", "0")).lower() in {"1", "true"}
        self.async_stream_verified = enabled and reported == str(self.stream.cuda_stream)
        # A mismatched/private stream is still safe with ORT's synchronization
        # enabled; do not infer stream sharing solely from requested options.
        self.run_options = self.ort.RunOptions()
        self.run_options.add_run_config_entry("disable_synchronize_execution_providers",
                                             "1" if self.async_stream_verified else "0")
        self.metadata.setdefault("stream_verifications", []).append({
            "requested_handle": str(self.stream.cuda_stream),
            "reported_handle": reported,
            "reported_has_user_compute_stream": actual.get("has_user_compute_stream"),
            "asynchronous_execution_enabled": self.async_stream_verified,
        })

    def _output_dtype(self):
        outputs = self.session.get_outputs()
        if len(outputs) != 1 or outputs[0].name != "logits":
            raise RuntimeError("Unexpected ONNX classification output contract")
        types = {"tensor(float)": (torch.float32, np.float32),
                 "tensor(float16)": (torch.float16, np.float16)}
        if outputs[0].type not in types:
            raise RuntimeError("Unsupported ORT output dtype: " + outputs[0].type)
        self.dtype, self.numpy_dtype = types[outputs[0].type]

    @torch.inference_mode()
    def __call__(self, ids, mask):
        _inputs(ids, mask, self.device)
        caller_stream = torch.cuda.current_stream(self.device)
        if not self.async_stream_verified:
            # The provider's private stream is unknown; events on our requested
            # stream would not order it. Use a conservative device barrier.
            torch.cuda.synchronize(self.device)
        self.stream.wait_stream(caller_stream)
        shape = (ids.shape[0], 4)
        if shape not in self.output_cache:
            self.output_cache[shape] = torch.empty(shape, dtype=self.dtype, device=self.device)
        output = self.output_cache[shape]
        binding = self.session.io_binding()
        for name, tensor in (("input_ids", ids), ("attention_mask", mask)):
            binding.bind_input(name, "cuda", self.device.index or 0, np.int64,
                               tuple(tensor.shape), tensor.data_ptr())
        binding.bind_output("logits", "cuda", self.device.index or 0, self.numpy_dtype,
                            tuple(output.shape), output.data_ptr())
        # Tensors can have been produced on a different PyTorch stream. Keep
        # allocator ownership and input -> inference -> consumer ordering
        # explicit, including subsequent CPU copies of the returned logits.
        ids.record_stream(self.stream)
        mask.record_stream(self.stream)
        output.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            self.session.run_with_iobinding(binding, self.run_options)
        if not self.async_stream_verified:
            torch.cuda.synchronize(self.device)
        caller_stream.wait_stream(self.stream)
        self.binding = binding
        return output

    def close(self):
        torch.cuda.synchronize(self.device)
        self.binding = self.session = None
        self.output_cache.clear()
        gc.collect()


class TensorRtRtxBackend:
    @torch.inference_mode()
    def __init__(self, variant, precision, ids, mask, artifact_root):
        import tensorrt_rtx_bindings as trt
        _inputs(ids, mask)
        self.trt, self.device = trt, ids.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.path = _onnx_path(artifact_root, variant, precision)
        if precision == "int8":
            self.path = self.path.with_name("model_qdq_int8_trt.onnx")
            report = json.loads(self.path.with_suffix(".adapter.json").read_text())
            if not report["parity_passed"]:
                raise RuntimeError("Quantized format adapter did not preserve logits")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.output_cache = {}
        self.profile = {"min": [1, 16], "opt": [8, 128], "max": [32, 128]}
        identity = {"onnx_sha256": _sha(self.path), "trt_version": trt.__version__,
                    "torch_cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(self.device),
                    "capability": list(torch.cuda.get_device_capability(self.device)),
                    "profile": self.profile, "strongly_typed": True,
                    "workspace_bytes": 1 << 30, "tf32": False}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        folder = Path(artifact_root) / variant / "tensorrt_engines"
        folder.mkdir(parents=True, exist_ok=True)
        engine_path = folder / (precision + "_" + key + ".engine")
        manifest_path = engine_path.with_suffix(".json")
        self.metadata = {"engine": "tensorrt_rtx", "variant": variant, "precision": precision,
                         "onnx_path": str(self.path), "engine_path": str(engine_path),
                         "identity": identity, "pad_policy": "compute_all", "build_seconds": 0.0,
                         "nondefault_stream": True, "stream_ordering": "producer and consumer wait_stream; tensor record_stream"}
        if engine_path.exists():
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != identity:
                raise RuntimeError("TensorRT engine cache identity mismatch")
            self.metadata["loaded_cached_engine"] = True
        else:
            start = time.perf_counter()
            builder = trt.Builder(self.logger)
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            network = builder.create_network(flags)
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse_from_file(str(self.path)):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError("TensorRT ONNX parse failed: " + "\n".join(errors))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            if hasattr(trt.BuilderFlag, "TF32"):
                config.clear_flag(trt.BuilderFlag.TF32)
            profile = builder.create_optimization_profile()
            for i in range(network.num_inputs):
                name = network.get_input(i).name
                if name not in {"input_ids", "attention_mask"}:
                    raise RuntimeError("Unexpected TensorRT input: " + name)
                result = profile.set_shape(name, self.profile["min"], self.profile["opt"], self.profile["max"])
                # RTX 1.7 Python set_shape returns None on success (unlike
                # several C++/execution-context methods that return bool).
                if result is False:
                    raise RuntimeError("TensorRT rejected dynamic input profile")
                stored = [list(x) for x in profile.get_shape(name)]
                if stored != [self.profile[k] for k in ("min", "opt", "max")]:
                    raise RuntimeError("TensorRT dynamic profile readback mismatch")
            if not bool(profile):
                raise RuntimeError("TensorRT optimization profile validation failed")
            profile_index = config.add_optimization_profile(profile)
            if isinstance(profile_index, int) and profile_index < 0:
                raise RuntimeError("TensorRT could not add optimization profile")
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT builder returned no engine")
            engine_path.write_bytes(bytes(serialized))
            manifest_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
            self.metadata.update(build_seconds=time.perf_counter()-start, loaded_cached_engine=False)
            del serialized, builder, network, parser, config, profile
        start = time.perf_counter()
        self.runtime = trt.Runtime(self.logger)
        self.cuda_engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.cuda_engine is None:
            raise RuntimeError("TensorRT engine deserialization failed")
        self.context = self.cuda_engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT context creation failed")
        self.metadata["engine_load_seconds"] = time.perf_counter() - start
        self.metadata["engine_bytes"] = engine_path.stat().st_size
        names = [self.cuda_engine.get_tensor_name(i) for i in range(self.cuda_engine.num_io_tensors)]
        if set(names) != {"input_ids", "attention_mask", "logits"}:
            raise RuntimeError("Unexpected TensorRT tensor names: " + str(names))
        if any(self.cuda_engine.get_tensor_dtype(name) != trt.int64 for name in ("input_ids", "attention_mask")):
            raise RuntimeError("TensorRT changed the int64 input contract")
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16}
        self.dtype = dtypes[self.cuda_engine.get_tensor_dtype("logits")]
        start = time.perf_counter()
        self(ids, mask)
        torch.cuda.synchronize(self.device)
        self.metadata["first_call_seconds"] = time.perf_counter()-start

    @torch.inference_mode()
    def __call__(self, ids, mask):
        _inputs(ids, mask, self.device)
        batch, length = ids.shape
        if not 1 <= batch <= 32 or not 16 <= length <= 128:
            raise ValueError("Input outside TensorRT profile B1..32, T16..128")
        for name, tensor in (("input_ids", ids), ("attention_mask", mask)):
            if self.context.set_input_shape(name, tuple(tensor.shape)) is False:
                raise RuntimeError("TensorRT input shape rejected")
            if self.context.set_tensor_address(name, tensor.data_ptr()) is False:
                raise RuntimeError("TensorRT input address rejected")
        shape = tuple(self.context.get_tensor_shape("logits"))
        if shape != (batch, 4):
            raise RuntimeError("TensorRT output shape mismatch: " + str(shape))
        if shape not in self.output_cache:
            self.output_cache[shape] = torch.empty(shape, dtype=self.dtype, device=self.device)
        output = self.output_cache[shape]
        if self.context.set_tensor_address("logits", output.data_ptr()) is False:
            raise RuntimeError("TensorRT output address rejected")
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        if self.context.execute_async_v3(self.stream.cuda_stream) is False:
            raise RuntimeError("TensorRT enqueue failed")
        for tensor in (ids, mask, output): tensor.record_stream(self.stream)
        caller.wait_stream(self.stream)
        return output

    def close(self):
        torch.cuda.synchronize(self.device)
        self.context = self.cuda_engine = self.runtime = None
        self.output_cache.clear()
        gc.collect()


def create_backend(variant, engine, precision, idsGPU, maskGPU, artifact_root):
    """Construct a qualified backend; actual accuracy is checked by the caller."""
    if variant not in {"D1", "N1", "A"}:
        raise ValueError("These dense engine adapters support only D1 and N1")
    if engine in {"eager", "cuda_graph", "compile", "packed_eager"}:
        if precision not in PRECISIONS:
            raise ValueError("Unsupported PyTorch precision: " + precision)
        return TorchBackend(variant, engine, precision, idsGPU, maskGPU)
    if engine == "ort_cuda":
        if variant == "A": raise ValueError("MoE is not exported to ONNX")
        return OrtCudaBackend(variant, precision, idsGPU, maskGPU, artifact_root)
    if engine == "tensorrt_rtx":
        if variant == "A": raise ValueError("MoE is not exported to TensorRT")
        return TensorRtRtxBackend(variant, precision, idsGPU, maskGPU, artifact_root)
    raise ValueError("Unknown engine: " + engine)
