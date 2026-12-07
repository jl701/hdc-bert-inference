"""CPU-only import diagnostics; no training, user tensors, HTTP calls or CUDA init.

This intentionally does not reproduce the rejected GPU action. A Python audit
hook records only destination metadata and stack locations before denying any
Python network operation. Native-library/host networking is outside its scope.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import json
import hashlib
import traceback
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from benchmarks.run_offline import configure

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/moe_agnews_20261205/environment_investigation_20261206"
OUT.mkdir(exist_ok=True)


def record_attempt(event,args):
    if event not in {"socket.connect","socket.getaddrinfo","socket.sendto"}:
        return
    address=args[0:2] if event=="socket.getaddrinfo" else args[-1]
    # Never retain socket payloads, HTTP headers, credentials, local variables or source lines.
    record={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"event":event,
        "address":str(address),"stack":[{"file":f.filename,"line":f.lineno,"function":f.name}
        for f in traceback.extract_stack(limit=18)],"action":"blocked before Python network operation"}
    with (OUT/"blocked_python_network.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(record)+"\n")
    raise PermissionError("Environment diagnostic prohibits network access")


def main():
    sys.addaudithook(record_attempt)
    configure()
    # Import the same ML entry module but never invoke its main/training/model loader.
    import benchmarks.train_moe
    import torch
    from huggingface_hub import constants
    from huggingface_hub.utils import _telemetry
    import importlib.metadata as metadata
    train_manifest=json.loads((OUT.parent/"manifest.json").read_text())
    findings={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope":"CPU-only import diagnostics, no dataset/checkpoint loaded, no training, no live telemetry request",
        "cuda_initialized":torch.cuda.is_initialized(),
        "python_executable":sys.executable,
        "versions":{k:metadata.version(k) for k in ["torch","transformers","huggingface_hub"]},
        "effective_flags":{"HF_HUB_OFFLINE":constants.HF_HUB_OFFLINE,
            "HF_HUB_DISABLE_TELEMETRY":constants.HF_HUB_DISABLE_TELEMETRY},
        "imported_network_candidates":{k:k in sys.modules for k in ["hf_xet","grpc","wandb","sentry_sdk","opentelemetry","requests","httpx"]},
        "hf_telemetry_thread_exists":_telemetry._TELEMETRY_THREAD is not None,
        "hf_telemetry_queue_size":_telemetry._TELEMETRY_QUEUE.qsize(),
        "training_sources_unchanged":all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in train_manifest["sources"].items()),
        "limitation":"No conclusion about original denied endpoint/payload, native CUDA DLLs, host process or delayed runtime behavior"}
    assert not findings["cuda_initialized"]
    assert findings["training_sources_unchanged"]
    (OUT/"cpu_import_probe.json").write_text(json.dumps(findings,indent=2)+"\n")
    print(json.dumps(findings,indent=2))


if __name__=="__main__":main()
