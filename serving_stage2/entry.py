"""Bootstrap the non-ML loopback front end without changing any environment.

Run with the existing ordinary Python and -I -S, not the WFP-blocked model
interpreter. The GPU subprocess still uses its separate guarded entry point.
"""
import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    modules = {"serve": "serving_stage2.app", "loadtest": "serving_stage2.loadtest", "experiment": "serving_stage2.experiment"}
    if mode not in modules:
        raise SystemExit("Usage: python -I -S serving_stage2/entry.py {serve|loadtest} [arguments]")
    if os.environ.get("POWERSHELL_TELEMETRY_OPTOUT", "").lower() not in {"1", "true", "yes"}:
        raise RuntimeError("Use a launcher started after the official PowerShell telemetry opt-out")
    base = Path(sys.base_prefix)
    handles = [os.add_dll_directory(str(path)) for path in
               (base, base / "DLLs", base / "Library/bin") if path.is_dir()] if os.name == "nt" else []
    paths = [root, root / "outputs/stage2_20261207/packages",
             root.parent / "hdc-latency-20261108/.venv/Lib/site-packages",
             base / "Lib/site-packages"]
    sys.path[:0] = [str(path) for path in paths if path.is_dir()]
    from serving_stage2.security import configure_local_frontend
    configure_local_frontend()
    sys.argv = [modules[mode], *sys.argv[2:]]
    try:
        runpy.run_module(modules[mode], run_name="__main__")
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
