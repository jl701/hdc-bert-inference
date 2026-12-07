"""Immutable experiment identities, bounded GPU jobs, and validation-only selection."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import random
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SOURCES = ["models/fixed_budget_moe.py", "models/moe_bert.py",
    "benchmarks/moe_dispatch.py", "benchmarks/moe_protocol.py",
    "benchmarks/moe_conversion.py", "benchmarks/train_moe.py"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log(out, event, **values):
    item = {"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "event":event, **values}
    line = json.dumps(item, ensure_ascii=True)
    print(line, flush=True)
    with (Path(out) / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def context(config_path):
    cfg = read_json(config_path)
    out = (ROOT / cfg["output_root"]).resolve()
    if not out.is_relative_to(ROOT / "outputs"):
        raise ValueError("New run must stay inside this worktree's outputs")
    source = Path(cfg["source_run"]).resolve()
    if source == out or out.is_relative_to(source):
        raise ValueError("Source experiment is read-only")
    out.mkdir(parents=True, exist_ok=True)
    identity = {"config":cfg, "sources":{n:file_hash(ROOT/n) for n in TRAIN_SOURCES}}
    manifest = out / "manifest.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise RuntimeError("Configuration/source changed: use a new run directory")
    if not manifest.exists():
        if file_hash(source / "stage1_best.pt") != cfg["source_checkpoint_sha256"]:
            raise RuntimeError("Dense checkpoint hash mismatch")
        if file_hash(source / "data.pt") != cfg["source_data_sha256"]:
            raise RuntimeError("Data hash mismatch")
        write_json(manifest, identity)
    cfg["model_path"] = read_json(source / "config_resolved.json")["model_name"]
    torch.set_num_threads(cfg["cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_all(cfg["seed"])
    return cfg, out, source


def load_data(source):
    raw = torch.load(Path(source)/"data.pt", map_location="cpu", mmap=True, weights_only=True)
    # Test tensors are never exposed to conversion/training callers.
    return {s:{k:v for k,v in raw[s].items() if torch.is_tensor(v)} for s in ["train","validation"]}


def selection_split(data, split):
    if split not in {"train","validation"}:
        raise ValueError("Test data is forbidden for calibration/training/selection")
    return data[split]


def stratified(labels, n, seed):
    y = labels.numpy(); rng = np.random.default_rng(seed)
    classes = np.unique(y)
    if n % len(classes):
        raise ValueError("Subset size must be divisible by class count")
    ids = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n//len(classes)] for c in classes])
    return rng.permutation(ids).tolist()


def minibatches(data, indices, size, device="cuda"):
    for start in range(0, len(indices), size):
        idx = indices[start:start+size]
        yield idx, {k:data[k][idx].to(device) for k in ["input_ids","attention_mask","labels"]}


def autocast(enabled=True):
    return torch.autocast("cuda",dtype=torch.bfloat16) if enabled else contextlib.nullcontext()


class GpuBudget:
    """Charge elapsed job time conservatively, including its CPU/I/O work."""
    def __init__(self, out, seconds, phase):
        self.out, self.limit, self.phase = Path(out), seconds, phase
        self.path = self.out/"gpu_budget.json"
        self.lock = self.out/"gpu_job_active.json"

    def __enter__(self):
        if self.lock.exists():
            raise RuntimeError("A GPU job marker exists; inspect its PID before recovery")
        self.previous = read_json(self.path) if self.path.exists() else {"charged_seconds":0,"jobs":[]}
        if self.previous["charged_seconds"] >= self.limit:
            raise RuntimeError("GPU budget exhausted")
        self.start = time.perf_counter(); self.last = self.start
        with self.lock.open("x", encoding="utf-8") as f:
            json.dump({"pid":os.getpid(),"phase":self.phase,"started_unix":time.time()}, f)
        self.awake = False
        if os.name == "nt":
            import ctypes
            self.awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        log(self.out,"job_start",phase=self.phase,remaining_seconds=self.limit-self.previous["charged_seconds"])
        return self

    def tick(self):
        used = time.perf_counter()-self.start
        if time.perf_counter()-self.last >= 30:
            write_json(self.out/"live_budget.json",{"phase":self.phase,"current_job_seconds":used,
                "total_charged_seconds":self.previous["charged_seconds"]+used})
            self.last = time.perf_counter()
        if self.previous["charged_seconds"]+used >= self.limit:
            raise RuntimeError("Six-hour GPU job budget reached")

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter()-self.start
        self.previous["charged_seconds"] += elapsed
        self.previous["jobs"].append({"phase":self.phase,"seconds":elapsed,"ok":exc_type is None,
                                       "error":None if exc is None else str(exc)})
        write_json(self.path,self.previous)
        self.lock.unlink()
        if self.awake:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        log(self.out,"job_end",phase=self.phase,seconds=elapsed,ok=exc_type is None,
            total_charged_seconds=self.previous["charged_seconds"])


def save_state(model, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp)
    tmp.replace(path)


def classification_metrics(logits, labels):
    prediction=logits.argmax(-1); c=logits.shape[1]
    cm=torch.bincount(labels.cpu()*c+prediction.cpu(),minlength=c*c).reshape(c,c).double()
    precision=cm.diag()/cm.sum(0).clamp_min(1)
    recall=cm.diag()/cm.sum(1).clamp_min(1)
    f1=2*precision*recall/(precision+recall).clamp_min(1e-30)
    return {"accuracy":float((prediction.cpu()==labels.cpu()).float().mean()),
            "correct":int(cm.diag().sum()),"samples":len(labels),"macro_f1":float(f1.mean()),
            "class_precision":precision.tolist(),"class_recall":recall.tolist(),"confusion":cm.long().tolist(),
            "ce":float(torch.nn.functional.cross_entropy(logits.float().cpu(),labels.cpu()))}


@torch.inference_mode()
def evaluate(model, data, indices=None, batch_size=32, bf16=False, budget=None):
    model.eval(); indices=list(range(len(data["labels"]))) if indices is None else list(indices)
    logits=[]
    for _, batch in minibatches(data,indices,batch_size):
        with autocast(bf16):
            logits.append(model(batch["input_ids"],batch["attention_mask"]).float().cpu())
        if budget is not None: budget.tick()
    values=torch.cat(logits)
    return classification_metrics(values,data["labels"][indices]),values
