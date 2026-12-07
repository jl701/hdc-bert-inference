"""CPU-only Clang/CPython and Triton driver probe; no device calls.

Checked-in copy of the successful 2026-12-07 local toolchain probe. Run with
the project's dedicated Python; original timestamped probe evidence is kept.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("C:/Users/10537/miniconda3")
DLL_HANDLES = [os.add_dll_directory(str(p)) for p in
               (BASE, BASE / "DLLs", BASE / "Library/bin") if p.is_dir()]
from benchmarks.run_offline import configure
configure()
from benchmarks.moe_process_run import verify_launcher_optout
verify_launcher_optout()

import datetime
import hashlib
import importlib.util
import json
import subprocess
import time
import traceback

OUT = ROOT / "outputs/stage2_20261207"
RUNTIME = Path(sys.executable).parent
if RUNTIME.resolve() != (OUT.parent / "moe_agnews_20261205/process_runtime").resolve():
    raise RuntimeError("Run this probe with the existing dedicated project Python")
TOOLCHAIN = OUT / "toolchains/llvm-mingw-20261202-ucrt-x86_64"
CLANG = TOOLCHAIN / "bin/clang.exe"
CUDA = OUT / "packages/triton/backends/nvidia"
RUN = OUT / "toolchain_probe" / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
RUN.mkdir(parents=True, exist_ok=False)
os.environ["CC"] = str(CLANG)
os.environ["CUDA_PATH"] = str(CUDA)
os.environ["PATH"] = str(TOOLCHAIN / "bin") + os.pathsep + os.environ["PATH"]
DLL_HANDLES.append(os.add_dll_directory(str(TOOLCHAIN / "bin")))
RESULT = {
    "gpu_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    "gpu_tensor_created": False,
    "gpu_functions_called": [],
    "offline_hook_enabled": True,
    "python": sys.executable,
    "python_version": sys.version,
    "toolchain": str(TOOLCHAIN),
    "commands": [],
    "sources": {},
    "checks": {},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_file(source, target, *, cuda=False):
    argv = [str(CLANG), str(source), "-O3", "-shared", "-Wno-psabi",
            "-o", str(target),
            "-I" + str(RUNTIME / "include"),
            "-L" + str(RUNTIME / "libs"), "-lpython313"]
    if cuda:
        argv += ["-I" + str(CUDA / "include"),
                 "-L" + str(CUDA / "lib/x64"), "-lcuda"]
    start = time.perf_counter()
    proc = subprocess.run(argv, cwd=RUN, env=os.environ.copy(),
                          text=True, capture_output=True, timeout=60)
    RESULT["commands"].append({"argv": argv, "cwd": str(RUN),
        "seconds": time.perf_counter() - start, "returncode": proc.returncode,
        "stdout": proc.stdout, "stderr": proc.stderr})
    if proc.returncode:
        raise RuntimeError(f"Compiler failed with code {proc.returncode}")
    return target


def load_extension(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert not any(name in sys.modules for name in ("torch", "triton"))
    for path in (CLANG, RUNTIME / "include/Python.h", RUNTIME / "libs/python313.lib",
                 CUDA / "lib/x64/cuda.lib"):
        if not path.is_file():
            raise FileNotFoundError(path)
        RESULT["sources"][str(path)] = digest(path)
    simple = RUN / "stage2_cpu_probe.c"
    simple.write_text("""
#define PY_SSIZE_T_CLEAN
#include <Python.h>
static PyObject *answer(PyObject *self, PyObject *args) {
    return PyLong_FromLong(42);
}
static PyMethodDef methods[] = {
    {"answer", answer, METH_NOARGS, "Return a constant; no GPU functions."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "stage2_cpu_probe", NULL, -1, methods
};
PyMODINIT_FUNC PyInit_stage2_cpu_probe(void) {
    return PyModule_Create(&definition);
}
""".lstrip(), encoding="utf-8")
    RESULT["sources"][str(simple)] = digest(simple)
    compiled = compile_file(simple, RUN / "stage2_cpu_probe.cp313-win_amd64.pyd")
    mod = load_extension("stage2_cpu_probe", compiled)
    answer = mod.answer()
    assert answer == 42
    RESULT["checks"]["cpython_extension_answer"] = answer
    RESULT["checks"]["cpython_extension_sha256"] = digest(compiled)

    # Compile the existing pure-C driver wrapper, but do not call its methods.
    # Read PyInit_cuda_utils beforehand: it only creates a Python type/module.
    driver_source = CUDA / "driver.c"
    RESULT["sources"][str(driver_source)] = digest(driver_source)
    driver = compile_file(driver_source, RUN / "cuda_utils.cp313-win_amd64.pyd", cuda=True)
    driver_mod = load_extension("cuda_utils", driver)
    RESULT["checks"]["cuda_utils_imported"] = True
    RESULT["checks"]["cuda_utils_sha256"] = digest(driver)
    RESULT["checks"]["cuda_utils_method_names"] = [
        name for name in ("load_binary", "get_device_properties",
                          "cuOccupancyMaxActiveClusters", "set_printf_fifo_size",
                          "fill_tma_descriptor") if callable(getattr(driver_mod, name, None))]
    assert len(RESULT["checks"]["cuda_utils_method_names"]) == 5
    RESULT["checks"]["torch_imported"] = "torch" in sys.modules
    RESULT["checks"]["triton_imported"] = "triton" in sys.modules
    assert not RESULT["checks"]["torch_imported"]
    assert not RESULT["checks"]["triton_imported"]
    RESULT["ok"] = True
except Exception as exc:
    RESULT["ok"] = False
    RESULT["error"] = {"type": type(exc).__name__, "message": str(exc),
                       "traceback": traceback.format_exc()}
finally:
    RESULT["completed_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result_path = RUN / "result.json"
    result_path.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": RESULT["ok"], "result": str(result_path),
                      "checks": RESULT["checks"], "error": RESULT.get("error")}, ensure_ascii=False))
    for handle in DLL_HANDLES:
        handle.close()
raise SystemExit(0 if RESULT["ok"] else 1)
