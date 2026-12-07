"""Freeze a validation-selected local service and all final Test comparators."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/stage2_20261207"
BASE=ROOT/"outputs/moe_agnews_20261205"


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    if (BASE/"gpu_job_active.json").exists():raise RuntimeError("Finish active GPU job before freezing")
    target=OUT/"final_configuration_freeze.json"
    if target.exists():raise RuntimeError("Configuration already frozen; do not select again")
    if (OUT/"test_evaluation_started.json").exists():raise RuntimeError("Test already opened; no selection allowed")
    selected=read(OUT/"service_latest.json")
    candidates=[]
    for entry in selected["modes"]:
        folder=Path(entry["folder"])
        q=read(folder/"http_qualification.json")
        if len(q)!=6000 or sorted(x["input"]["index"] for x in q)!=list(range(6000)):
            raise RuntimeError("Full validation HTTP qualification is required")
        accuracy=sum(x["label_id"]==x["input"]["label"] for x in q)/len(q)
        cells=[x for x in read(folder/"measurements.json") if x["concurrency"]==32 and x["texts_per_request"]==1]
        if len(cells)!=3 or any(x["requests"]<1000 for x in cells):
            raise RuntimeError("Three repeated service cells are required")
        candidates.append({"mode":entry["mode"],"accuracy":accuracy,
            "texts_s":statistics.mean(x["texts_per_second"] for x in cells),
            "p95_ms":statistics.mean(x["end_to_end_ms"]["p95"] for x in cells),
            "eligible":accuracy>=.9405 and all(x["error_rate"]==0 for x in cells)})
    eligible=[x for x in candidates if x["eligible"]]
    if not eligible:raise RuntimeError("No deployment candidate passes accuracy/error gates")
    winner=sorted(eligible,key=lambda x:(-x["texts_s"],x["p95_ms"],x["mode"]))[0]
    routes=read(OUT/"moe_benchmark_route_latest.json")
    whole=read(OUT/"moe_full_quality_latest.json")
    moe_ok=all(next(c for c in r["route_checks"] if c["batch_size"]==32)["same_semantics_eligible"] for r in (routes,whole))
    tests=["D1:cuda_graph:bf16","N1:cuda_graph:bf16","A:packed_eager:bf16",
           "D1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16"]
    if moe_ok:tests.append("A:cuda_graph:bf16")
    assets=[BASE/"selected"/v/"best.pt" for v in ("D1","N1","A")]
    assets += [OUT/"artifacts"/v/"model_fp16.onnx" for v in ("D1","N1")]
    engines=read(OUT/"engines_confirm_latest.json")["quality"]
    for variant in ("D1","N1"):
        engine=Path(engines[variant+":tensorrt_rtx:fp16"]["metadata"]["engine_path"])
        assets.extend((engine,engine.with_suffix(".json")))
    assets += [ROOT/"benchmarks"/x for x in ("stage2_backends.py","stage2_common.py","stage2_entry.py",
        "stage2_evaluate.py","stage2_worker.py","stage2_moe_kernels.py","moe_conversion.py","moe_protocol.py")]
    assets += list((ROOT/"serving_stage2").glob("*.py"))
    assets += [ROOT/"models/moe_bert.py",ROOT/"models/fixed_budget_moe.py",OUT/"moe_selected_tile.json",
        ROOT/"configs/moe_agnews_20261205.json",ROOT/"configs/stage2_20261207.json"]
    value={"frozen_utc":datetime.now(timezone.utc).isoformat(),"selection_split":"validation",
        "deployment_case":"N1:tensorrt_rtx:fp16","service_mode":winner["mode"],
        "max_batch_size":32,"buckets":[128] if winner["mode"].endswith("128") else [32,64,128],
        "max_wait_ms":0 if winner["mode"].endswith("0") or winner["mode"].startswith("direct") else 2,
        "selection_rule":"Among zero-error modes with full-Validation accuracy >= 94.05%, maximize mean texts/s at 32 concurrent one-text requests; tie-break by P95 then name. Report single-request tradeoff separately.",
        "service_candidates":candidates,"test_cases":tests,"test_batch":32,"test_sequence_length":128,
        "test_policy":"One run after freeze; no configuration changes from Test results",
        "asset_sha256":{str(p.resolve()):sha(p) for p in assets},
        "code_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}
    with target.open("x",encoding="utf-8") as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(json.dumps({"frozen":str(target),"service_mode":winner["mode"],"test_cases":tests}))


if __name__=="__main__":main()
