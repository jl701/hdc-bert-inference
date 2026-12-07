"""Socket-free local inference worker for a loopback-only HTTP frontend."""
import argparse
import contextlib
import json
import os
import queue
import sys
import threading
import time
import torch
from benchmarks.stage2_common import OUT, budget, run_identity, setup
from benchmarks.stage2_backends import create_backend
from benchmarks.moe_protocol import write_json


def input_lines(deadline, stream=None):
    """A stalled/idle pipe cannot keep a budgeted GPU process alive forever."""
    messages=queue.Queue()
    def reader():
        try:
            if stream is not None:
                for line in stream:messages.put(line)
            else:
                # Do not hold sys.stdin's buffered-reader lock in a daemon:
                # interpreter shutdown must remain clean if the pipe is idle.
                pending=b""
                while True:
                    chunk=os.read(sys.stdin.fileno(),65536)
                    if not chunk:
                        if pending:messages.put(pending.decode("utf-8"))
                        break
                    pending+=chunk
                    lines=pending.split(b"\n")
                    pending=lines.pop()
                    for line in lines:messages.put(line.decode("utf-8")+"\n")
        finally:
            messages.put(None)
    threading.Thread(target=reader,daemon=True,name="bounded-worker-input").start()
    while True:
        remaining=deadline-time.perf_counter()
        if remaining<=0:return
        try:line=messages.get(timeout=remaining)
        except queue.Empty:return
        if line is None:return
        yield line


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("D1", "N1"), default="N1")
    p.add_argument("--engine", choices=("ort_cuda", "tensorrt_rtx", "cuda_graph", "eager"), default="tensorrt_rtx")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32", "int8"), default="fp16")
    p.add_argument("--max-seconds", type=float, default=600)
    p.add_argument("--prewarm", action="store_true")
    args = p.parse_args()
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        folder = run_identity("service_worker", vars(args))
        setup()
        with budget("service_worker") as clock:
            backend = None
            requests = 0
            started = time.perf_counter()
            duration=min(args.max_seconds, clock.limit-clock.previous["charged_seconds"]-5)
            if duration<=0:raise RuntimeError("Insufficient remaining GPU budget for service cleanup")
            try:
                for line in input_lines(started+duration):
                    if time.perf_counter()-started > args.max_seconds:
                        raise RuntimeError("Service worker duration reached")
                    request = json.loads(line)
                    request_id = request.get("id")
                    try:
                        if request.get("op") != "predict":
                            raise ValueError("Only predict is supported")
                        ids_cpu = torch.tensor(request["input_ids"], dtype=torch.int64)
                        mask_cpu = torch.tensor(request["attention_mask"], dtype=torch.int64)
                        if ids_cpu.ndim != 2 or ids_cpu.shape != mask_cpu.shape:
                            raise ValueError("Input shape mismatch")
                        batch, length = ids_cpu.shape
                        if not 1 <= batch <= 32 or length not in (32, 64, 128):
                            raise ValueError("Unapproved service shape")
                        if bool(((ids_cpu < 0) | (ids_cpu >= 30522)).any()) or bool(((mask_cpu != 0) & (mask_cpu != 1)).any()):
                            raise ValueError("Token/mask values outside contract")
                        t = time.perf_counter()
                        ids, mask = ids_cpu.cuda(), mask_cpu.cuda()
                        torch.cuda.synchronize()
                        h2d_ms = (time.perf_counter()-t)*1000
                        # Dynamic ONNX/TRT reuse one session. Fixed graph backend is
                        # deliberately rebuilt on a new shape and charged separately.
                        construction_ms = 0.
                        if backend is None or (args.engine=="cuda_graph" and backend.shape != tuple(ids.shape)):
                            if backend is not None: backend.close()
                            t = time.perf_counter()
                            backend = create_backend(args.variant, args.engine, args.precision, ids, mask, OUT/"artifacts")
                            if args.prewarm and args.engine == "tensorrt_rtx":
                                warm_started = time.perf_counter()
                                for warm_length in (32, 64, 128):
                                    for warm_batch in range(1, 33):
                                        warm_ids = torch.zeros((warm_batch, warm_length), device="cuda", dtype=torch.int64)
                                        warm_mask = torch.ones_like(warm_ids)
                                        warm_ids[:, 0] = 101
                                        warm_ids[:, -1] = 102
                                        for _ in range(2):
                                            backend(warm_ids, warm_mask)
                                        torch.cuda.synchronize(); clock.tick()
                                backend.metadata["service_prewarm_seconds"] = time.perf_counter()-warm_started
                                backend.metadata["service_prewarm_shapes"] = 96
                            construction_ms = (time.perf_counter()-t)*1000
                        t = time.perf_counter()
                        logits = backend(ids, mask)
                        torch.cuda.synchronize()
                        model_ms = (time.perf_counter()-t)*1000
                        t = time.perf_counter()
                        result = logits.float().cpu().tolist()
                        d2h_ms = (time.perf_counter()-t)*1000
                        response = {"id": request_id, "logits": result, "model_ms": model_ms,
                            "h2d_ms": h2d_ms, "d2h_ms": d2h_ms, "construction_ms": construction_ms}
                        requests += 1
                    except Exception as exc:
                        response = {"id": request_id, "error": type(exc).__name__+": "+str(exc)}
                    output.write(json.dumps(response)+"\n"); output.flush()
                    clock.tick()
            finally:
                metadata = backend.metadata if backend is not None else None
                memory = None
                if backend is not None:
                    free, total = torch.cuda.mem_get_info()
                    memory = {"device_used_before_close_bytes":total-free,
                        "torch_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                        "note":"Torch allocator excludes TensorRT allocations; device-used is a point observation, not allocator peak."}
                if backend is not None: backend.close()
                write_json(folder/"summary.json", {"batches": requests, "metadata": metadata,
                    "duration_cap_seconds":duration,"memory":memory,
                    "socket_network_used": False, "transport": "JSON stdin/stdout"})


if __name__ == "__main__":
    main()
