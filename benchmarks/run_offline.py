"""Local-only entry point: disable telemetry and prohibit Python socket egress.

Use before importing third-party ML packages. This does not change system-wide
network settings or replace the host sandbox. All experiment assets are local.
"""
import os
import runpy
import sys
from pathlib import Path


def configure():
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_XET",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN", "DO_NOT_TRACK"):
        os.environ[key] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["WANDB_DISABLED"] = "true"

    def prohibit_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            # Retain destination and stack locations only; never payloads or headers.
            import json
            import traceback
            from datetime import datetime, timezone
            folder=Path(__file__).resolve().parents[1]/"outputs/moe_agnews_20261205"
            if folder.is_dir():
                address=args[0:2] if event=="socket.getaddrinfo" else args[-1]
                item={"time":datetime.now(timezone.utc).isoformat(),"event":event,"address":str(address),
                    "stack":[{"file":f.filename,"line":f.lineno,"function":f.name} for f in traceback.extract_stack(limit=18)],
                    "action":"blocked before Python network operation"}
                with (folder/"blocked_python_network.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(item)+"\n")
            raise PermissionError("This local MoE experiment prohibits network access")
    sys.addaudithook(prohibit_network)


def main():
    isolation=None
    if len(sys.argv)>1 and sys.argv[1]=="--process-isolated":
        from benchmarks.moe_process_run import validate_invocation, verify_process_isolation
        validate_invocation(sys.argv[2:])
        isolation=verify_process_isolation()  # Fresh native denial, pinned runtime/assets and admin receipt.
        sys.argv.pop(1)
    configure()
    if len(sys.argv)>1 and sys.argv[1]=="--isolated":
        from benchmarks.local_moe import verify_isolation
        isolation=verify_isolation()  # Live OS proof, not an environment-variable override.
        sys.argv.pop(1)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m benchmarks.run_offline MODULE [ARGS]")
    module = sys.argv[1]
    allowed = {"benchmarks.train_moe", "benchmarks.measure_moe", "benchmarks.measure_moe_graphs",
               "benchmarks.summarize_moe_pilot", "unittest"}
    if module not in allowed:
        raise SystemExit("Not an approved local experiment entry point")
    if module in {"unittest", "benchmarks.summarize_moe_pilot"}:
        # Tests are explicitly CPU-only; no GPU job is started by this entry point.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        blocked = Path(__file__).resolve().parents[1]/"outputs/moe_agnews_20261205/execution_blocked.json"
        if blocked.exists() and isolation is None:
            raise SystemExit("GPU execution paused by host review; inspect execution_blocked.json before any restart")
    sys.argv = sys.argv[1:]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
