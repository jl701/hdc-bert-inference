"""Build a reproducible command, or launch under a native loopback-only namespace.

The default is a CPU-only dry run. --execute is unavailable on Windows and
requires native network isolation plus the existing aggregate GPU budget.
"""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from vllm_stage2.contract import (
    SOURCE_CHECKED_VLLM, local_model, offline_environment, require_loopback_namespace,
)


def command(model, port, dtype, max_num_seqs):
    if not 1024 <= port <= 65535 or max_num_seqs not in (1, 8, 32):
        raise ValueError("Use an unprivileged local port and max_num_seqs in 1/8/32")
    return [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(model),
        "--runner", "pooling", "--host", "127.0.0.1", "--port", str(port),
        "--served-model-name", "hdc-d1", "--dtype", dtype,
        "--hf-overrides", '{"head_dtype":"model"}',
        "--pooler-config", '{"seq_pooling_type":"CLS","use_activation":true}',
        "--max-model-len", "128", "--max-num-seqs", str(max_num_seqs),
        "--max-num-batched-tokens", str(max_num_seqs * 128),
        "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.5",
        "--enforce-eager", "--disable-log-requests",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--budget-dir", required=True)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    model, _ = local_model(args.model)
    budget_dir = Path(args.budget_dir).resolve(strict=True)
    ledger = json.loads((budget_dir / "gpu_budget.json").read_text("utf-8"))
    if (ledger["charged_seconds"] < 12763.9999 or
            not any(job["phase"] == "selected" for job in ledger.get("jobs", []))):
        raise RuntimeError("Reuse the original Stage 1 ledger; a fresh budget is not authorized")
    remaining = 21600 - ledger["charged_seconds"]
    if remaining <= 0 or args.max_seconds <= 0 or args.max_seconds > remaining:
        raise RuntimeError("Requested job exceeds the original aggregate six-hour budget")
    env = offline_environment()
    argv = command(model, args.port, args.dtype, args.max_num_seqs)
    plan = {"status": "not_executed", "source_checked_vllm": SOURCE_CHECKED_VLLM,
            "argv": argv, "environment_overrides": env, "remaining_gpu_seconds": remaining,
            "max_job_seconds": args.max_seconds, "scope": "local encoder classification"}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    proof = require_loopback_namespace()
    if metadata.version("vllm") != SOURCE_CHECKED_VLLM:
        raise RuntimeError("Recheck adapter source compatibility before changing vLLM version")
    # Import the shared ledger only after proving native network isolation.
    from benchmarks.moe_protocol import GpuBudget

    child = None
    with GpuBudget(budget_dir, 21600, "stage2_vllm_local_server") as budget:
        try:
            print(json.dumps({"network_proof": proof}), flush=True)
            child = subprocess.Popen(argv, env=os.environ.copy(), start_new_session=True)
            deadline = time.monotonic() + args.max_seconds
            while child.poll() is None and time.monotonic() < deadline:
                budget.tick()
                time.sleep(0.25)
            if child.poll() is not None and child.returncode:
                raise RuntimeError(f"vLLM exited with status {child.returncode}")
        finally:
            if child is not None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
                # Also reap vLLM workers if the CLI has already exited. Every
                # subprocess inherits this dedicated process group.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)


if __name__ == "__main__":
    main()
