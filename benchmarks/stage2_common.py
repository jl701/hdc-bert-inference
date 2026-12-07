"""Shared Stage 2 assets, immutable run records and the original GPU budget."""
import importlib.metadata
import os
from pathlib import Path
import time
import torch
from benchmarks.moe_protocol import (ROOT, GpuBudget, context, file_hash, read_json,
    write_json, classification_metrics, load_data)
from benchmarks.moe_conversion import load_variant

OUT = ROOT / "outputs/stage2_20261207"
BASE = ROOT / "outputs/moe_agnews_20261205"


def setup():
    cfg, base, source = context(ROOT / "configs/moe_agnews_20261205.json")
    OUT.mkdir(parents=True, exist_ok=True)
    return cfg, base, source


def model_for(variant, dtype=torch.float32, device="cpu", attention="sdpa"):
    cfg, base, source = setup()
    model = load_variant(cfg, base, source, variant,
                         base / "selected" / variant / "best.pt", attention)
    model.eval().to(device).inference_dtype(dtype)
    return model


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError("Preserve prior artifact: " + str(path))
    else:
        write_json(path, value)


def run_identity(name, arguments):
    import datetime
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = OUT / "runs" / (stamp + "_" + name)
    folder.mkdir(parents=True)
    packages = {}
    for n in ("torch", "transformers", "numpy", "onnx", "onnxruntime-gpu", "triton-windows",
              "tensorrt-rtx-cu12-bindings", "tensorrt-rtx-cu12-libs", "fastapi", "uvicorn"):
        try:
            packages[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            packages[n] = None
    write_json(folder / "identity.json", {
        "arguments": arguments, "packages": packages,
        "config_sha256": file_hash(ROOT / "configs/stage2_20261207.json"),
        "sources": {str(p.relative_to(ROOT)): file_hash(p)
                    for p in sorted((ROOT / "benchmarks").glob("stage2_*.py"))},
        "weights": {v: file_hash(BASE / "selected" / v / "best.pt") for v in ("D1", "N1", "A")},
        "isolation_receipt": os.environ.get("HDC_STAGE2_ISOLATION_RECEIPT"),
        "initial_budget": read_json(BASE / "gpu_budget.json"),
        "selected_moe_tile": read_json(OUT/"moe_selected_tile.json") if (OUT/"moe_selected_tile.json").exists() else None,
    })
    return folder


def budget(name):
    if not os.environ.get("HDC_STAGE2_ISOLATION_RECEIPT"):
        raise RuntimeError("Stage 2 GPU work requires the original fresh isolation verifier")
    return GpuBudget(BASE, 21600, "stage2_" + name)


def validation():
    cfg, base, source = setup()
    return load_data(source)["validation"]


def parameter_counts(model):
    return {"total": sum(p.numel() for p in model.parameters()),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}
