"""Pure-stdlib configuration and runtime checks; no model loading."""
import json
import os
from pathlib import Path
import platform

SOURCE_CHECKED_VLLM = "0.33.0"
LABELS = ("World", "Sports", "Business", "Sci/Tech")


def validate_config(config):
    expected = {
        "model_type": "bert", "hidden_size": 768, "intermediate_size": 3072,
        "num_hidden_layers": 12, "num_attention_heads": 12,
        "hidden_act": "gelu", "problem_type": "single_label_classification",
        "head_dtype": "model", "hdc_direct_cls": True,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Dense D1 export requires {key}={value!r}")
    if config.get("architectures") != ["HdcBertForSequenceClassification"]:
        raise ValueError("Register the explicit HdcBertForSequenceClassification adapter")
    if config.get("is_decoder", False) or config.get("add_cross_attention", False):
        raise ValueError("Dense D1 uses bidirectional encoder attention")
    labels = config.get("id2label", {})
    if len(labels) != 4 or set(map(str, labels)) != {"0", "1", "2", "3"}:
        raise ValueError("Exactly four ordered AG News labels are required")
    return config


def local_model(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Use an existing local directory, never a Hub model id")
    config = validate_config(json.loads((path / "config.json").read_text("utf-8")))
    if not (path / "model.safetensors").is_file():
        raise ValueError("An explicit local model.safetensors export is required")
    if not any((path / f).is_file() for f in ("tokenizer.json", "vocab.txt")):
        raise ValueError("The local tokenizer is required")
    return path, config


def offline_environment():
    values = {
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_XET": "1",
        "VLLM_HOST_IP": "127.0.0.1", "VLLM_PLUGINS": "hdc_direct_cls",
        "WANDB_DISABLED": "true", "WANDB_MODE": "disabled",
    }
    os.environ.update(values)
    return values


def require_loopback_namespace():
    """Future Linux runs require native network isolation, not just opt-out flags.

    `unshare -Urn` creates an empty network namespace. Only its loopback device
    may be brought up. The benchmark client must run in that same namespace.
    These checks never modify OS networking or the existing Windows guard.
    """
    if platform.system() != "Linux":
        raise RuntimeError("vLLM GPU execution is unavailable in native Windows")
    devices = {p.name for p in Path("/sys/class/net").iterdir()}
    if devices != {"lo"}:
        raise RuntimeError("Execution requires a verified loopback-only Linux network namespace")
    routes = Path("/proc/net/route").read_text().splitlines()[1:]
    if any(line.split() and line.split()[0] != "lo" for line in routes):
        raise RuntimeError("Non-loopback route found; no model import or GPU work started")
    if Path("/proc/self/ns/net").readlink() == Path("/proc/1/ns/net").readlink():
        raise RuntimeError("An independent network namespace is required")
    return {"platform": "Linux", "interfaces": sorted(devices), "external_routes": 0}
