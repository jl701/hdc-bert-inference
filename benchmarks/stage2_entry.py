"""Stage 2 bootstrap. Keep the original native network isolation and ledger."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage2_20261207"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cpu", "gpu"))
    p.add_argument("module", choices=("benchmarks.stage2_export", "benchmarks.stage2_engines",
        "benchmarks.stage2_micro", "benchmarks.stage2_moe_full", "benchmarks.stage2_e4_pilot", "benchmarks.stage2_worker", "benchmarks.stage2_report",
        "benchmarks.stage2_quantization", "benchmarks.stage2_evaluate", "benchmarks.stage2_freeze", "serving_stage2.make_corpus", "unittest"))
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = Path("C:/Users/10537/miniconda3")
    handles = [os.add_dll_directory(str(x)) for x in
               (base, base / "DLLs", base / "Library/bin") if x.is_dir()]
    from benchmarks.moe_process_run import verify_launcher_optout
    verify_launcher_optout()
    if args.mode == "gpu":
        if args.module in {"unittest", "benchmarks.stage2_export", "benchmarks.stage2_quantization", "benchmarks.stage2_report", "benchmarks.stage2_freeze", "serving_stage2.make_corpus"}:
            raise RuntimeError("This module is CPU only")
        # Unchanged verifier: fresh admin receipt, native socket denials, original
        # source/assets hashes and available aggregate budget, before ML imports.
        from benchmarks.moe_process_run import verify_process_isolation
        proof = verify_process_isolation()
        os.environ["HDC_STAGE2_ISOLATION_RECEIPT"] = proof["receipt"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from benchmarks.run_offline import configure
    configure()
    for key in ("VLLM_NO_USAGE_STATS", "VLLM_DO_NOT_TRACK"):
        os.environ[key] = "1"
    for key, folder in (("TRITON_CACHE_DIR", "triton_cache"),
                        ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache"),
                        ("MPLCONFIGDIR", "matplotlib_cache"),
                        ("CUDA_CACHE_PATH", "cuda_cache")):
        path = OUT / folder
        path.mkdir(exist_ok=True)
        os.environ[key] = str(path)
    for folder in ("packages", "trt_packages"):
        sys.path.insert(0, str(OUT / folder))
    # Official triton-windows overrides for an isolated --target installation.
    # The wheel bundles ptxas, CUDA headers/import libraries and TinyCC.
    triton = OUT / "packages/triton"
    if (triton / "backends/nvidia/bin/ptxas.exe").exists():
        os.environ["CUDA_PATH"] = str(triton / "backends/nvidia")
        compiler = OUT / "toolchains/llvm-mingw-20261202-ucrt-x86_64/bin/clang.exe"
        if compiler.is_file():
            os.environ["CC"] = str(compiler)
            os.environ["PATH"] = str(compiler.parent) + os.pathsep + os.environ["PATH"]
        else:
            os.environ["CC"] = str(triton / "runtime/tcc/tcc.exe")
    sys.argv = [args.module, *args.arguments]
    try:
        runpy.run_module(args.module, run_name="__main__")
    finally:
        for h in handles:
            h.close()


if __name__ == "__main__":
    main()
