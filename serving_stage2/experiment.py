"""Run bounded, sequential localhost service comparisons; no ML imports here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from serving_stage2.loadtest import run_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage2_20261207"


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def http(method, path, payload=None):
    connection = HTTPConnection("127.0.0.1", 8765, timeout=120)
    try:
        connection.request(method, path, body=json.dumps(payload) if payload else None,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1024)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--modes", nargs="+", default=["direct128", "direct_bucket", "dynamic128", "dynamic_bucket"])
    parser.add_argument("--precision", choices=["fp16", "bf16", "int8"], default="fp16")
    parser.add_argument("--qualification-corpus", type=Path, default=OUT/"service_corpus.jsonl")
    args = parser.parse_args()
    if (ROOT/"outputs/moe_agnews_20261205/gpu_job_active.json").exists():
        raise RuntimeError("A GPU job is active; service experiments are serial")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = OUT/"runs"/(stamp+"_service")
    folder.mkdir(parents=True)
    corpus_records = [json.loads(x) for x in (OUT/"service_corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    corpus = [x["text"] for x in corpus_records]
    qualification_records=[json.loads(x) for x in args.qualification_corpus.read_text(encoding="utf-8").splitlines()]
    command = [str(ROOT/"outputs/moe_agnews_20261205/process_runtime/python.exe"), "-X", "utf8", "-m",
        "benchmarks.stage2_entry", "gpu", "benchmarks.stage2_worker", "--variant", "N1",
        "--engine", "tensorrt_rtx", "--precision", args.precision, "--max-seconds", "600", "--prewarm"]
    write(folder/"worker_command.json", command)
    write(folder/"identity.json", {"arguments":{**vars(args),"qualification_corpus":str(args.qualification_corpus)}, "scope": "localhost, closed-loop, one GPU worker",
        "worker_command": command, "test_used": False,
        "sources": {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((ROOT/"serving_stage2").glob("*.py"))},
        "corpus_sha256": hashlib.sha256((OUT/"service_corpus.jsonl").read_bytes()).hexdigest(),
        "qualification_corpus_sha256":hashlib.sha256(args.qualification_corpus.read_bytes()).hexdigest()})
    complete = []
    modes = {"direct128": ("direct", [128]), "direct_bucket": ("direct", [32,64,128]),
             "dynamic128": ("dynamic", [128]), "dynamic_bucket": ("dynamic", [32,64,128]),
             "dynamic_bucket0": ("dynamic", [32,64,128])}
    for name in args.modes:
        charged=json.loads((ROOT/"outputs/moe_agnews_20261205/gpu_budget.json").read_text())["charged_seconds"]
        if 21600-charged<630:
            raise RuntimeError("Less than one bounded 600-second service window remains; preserve completed modes")
        mode, buckets = modes[name]
        target = folder/name
        target.mkdir()
        stop = target/"stop.request"
        front = [sys.executable, "-I", "-S", str(ROOT/"serving_stage2/entry.py"), "serve",
            "--worker-command-json", str(folder/"worker_command.json"), "--worker-cwd", str(ROOT),
            "--tokenizer-dir", str(OUT/"artifacts/D1/hf_direct_cls"), "--mode", mode,
            "--max-wait-ms", "0" if name=="dynamic_bucket0" else "2",
            "--buckets", *map(str, buckets), "--duration-seconds", "600", "--request-timeout", "120",
            "--metrics-output", str(target/"metrics.json"), "--worker-stderr", str(target/"worker.log"),
            "--stop-file", str(stop)]
        started = time.perf_counter()
        with (target/"frontend.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(front, cwd=ROOT, stdout=log, stderr=log, shell=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            try:
                deadline = time.monotonic()+120
                while True:
                    if process.poll() is not None:
                        raise RuntimeError("Frontend exited; inspect " + str(target/"frontend.log"))
                    try:
                        status, health = http("GET", "/health")
                        if status == 200: break
                    except OSError:
                        pass
                    if time.monotonic() >= deadline: raise TimeoutError("Frontend startup")
                    time.sleep(.1)
                first_start = time.perf_counter()
                status, first = http("POST", "/classify", {"text":corpus[0]})
                if status != 200: raise RuntimeError("Worker warmup failed: " + str(first))
                write(target/"startup.json", {"frontend_and_worker_seconds":time.perf_counter()-started,
                    "first_request_with_model_loading_seconds":time.perf_counter()-first_start,
                    "response":first, "prewarm_all_96_shapes":True})
                # Qualification corpus is validation only; full 6000 for final runs.
                local=threading.local()
                connections=[]
                connection_lock=threading.Lock()
                def verify(record):
                    if not hasattr(local,"connection"):
                        local.connection=HTTPConnection("127.0.0.1",8765,timeout=120)
                        with connection_lock:connections.append(local.connection)
                    local.connection.request("POST","/classify",body=json.dumps({"text":record["text"]}),
                        headers={"Content-Type":"application/json"})
                    response=local.connection.getresponse()
                    status,value=response.status,json.loads(response.read())
                    if status != 200: raise RuntimeError("HTTP qualification failed")
                    return {"input":{k:v for k,v in record.items() if k!="text"}, **value["predictions"][0]}
                try:
                    with ThreadPoolExecutor(max_workers=32) as pool:
                        qualified = list(pool.map(verify, qualification_records))
                finally:
                    for connection in connections:connection.close()
                write(target/"http_qualification.json", qualified)
                negative = [http("POST", "/classify", x)[0] for x in
                            ({"text":""}, {"texts":[]}, {"text":"x","texts":["x"]})]
                if negative != [422,422,422]: raise RuntimeError("HTTP validation contract failed")
                write(target/"http_contract_checks.json", {"invalid_request_statuses":negative,
                    "expected":[422,422,422],"passed":True,
                    "excluded_from_load_error_rate":True})
                cells=[]
                configurations=[(1,1),(8,1),(32,1)]
                if mode=="direct": configurations += [(1,8),(1,32)]
                for repeat in range(args.rounds):
                    order=configurations[repeat%len(configurations):]+configurations[:repeat%len(configurations)]
                    for concurrency, texts_per_request in order:
                        cell = run_cell("127.0.0.1", 8765, corpus, concurrency=concurrency,
                            requests=args.requests, texts_per_request=texts_per_request,
                            seed=9042+repeat)
                        cell.update(round=repeat, mode=name)
                        cells.append(cell)
                        write(target/"measurements.json", cells)
                        print(json.dumps({"event":"service_cell","mode":name,"round":repeat,
                            "concurrency":concurrency,"texts_per_request":texts_per_request,
                            "p50_ms":cell["end_to_end_ms"]["p50"],"texts_s":cell["texts_per_second"],
                            "error_rate":cell["error_rate"]}), flush=True)
                status, metrics = http("GET", "/metrics")
                write(target/"http_metrics.json", metrics)
                complete.append({"mode":name,"folder":str(target),"cells":len(cells)})
            finally:
                stop.write_text("Graceful benchmark shutdown\n", encoding="utf-8")
                process.wait(timeout=45)
                if (ROOT/"outputs/moe_agnews_20261205/gpu_job_active.json").exists():
                    raise RuntimeError("Worker did not release original GPU job lock")
    result={"folder":str(folder),"modes":complete,"test_used":False}
    write(folder/"summary.json", result)
    write(OUT/"service_latest.json", result)


if __name__ == "__main__":
    main()
