"""Paired, GPU-resident backend qualification and bounded screening."""
import argparse
import gc
import json
import time
import traceback
import numpy as np
import torch
from benchmarks.stage2_common import OUT, BASE, setup, model_for, run_identity, budget, validation
from benchmarks.moe_protocol import write_json, read_json, stratified, classification_metrics, file_hash
from benchmarks.stage2_backends import create_backend, PRECISIONS
from benchmarks.measure_latency import telemetry


@torch.inference_mode()
def timed(execute, groups, calls, clock):
    for i in range(30): execute(*groups[i % len(groups)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for i in range(calls):
        ids, mask = groups[i % len(groups)]
        start = time.perf_counter(); execute(ids, mask); torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
        if i % 100 == 0: clock.tick()
    torch.cuda.synchronize()
    count = max(64, len(groups))
    start = time.perf_counter()
    for i in range(count): execute(*groups[i % len(groups)])
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    free, total = torch.cuda.mem_get_info()
    return {"p50_ms": float(np.percentile(samples, 50)), "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)), "latencies_ms": samples,
        "throughput_texts_per_second": count*groups[0][0].shape[0]/elapsed,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "device_used_bytes": total-free, "telemetry": telemetry(),
        "scope": "GPU resident inputs; synchronized wall latency; separate throughput loop; no H2D/HTTP/tokenizer"}


def padded_batch(data, start, size=32, length=128):
    end = min(start+size, len(data["labels"]))
    ids, mask = [data[k][start:end, :length] for k in ("input_ids", "attention_mask")]
    actual = len(ids)
    if actual < size:
        ids = torch.cat([ids, ids[:1].expand(size-actual, -1)])
        mask = torch.cat([mask, mask[:1].expand(size-actual, -1)])
    return ids.contiguous().cuda(), mask.contiguous().cuda(), actual


@torch.inference_mode()
def qualify(variant, engine, precision, data, clock, folder):
    # Cache only the expensive 6000-example accuracy pass, under exact backend
    # source/checkpoint/precision identity. Timing always runs anew.
    import hashlib
    identity = {"variant":variant,"engine":engine,"precision":precision,
                "backend_sha":file_hash(OUT.parents[1]/"benchmarks/stage2_backends.py"),
                "checkpoint_sha":file_hash(BASE/"selected"/variant/"best.pt")}
    if engine in {"ort_cuda", "tensorrt_rtx"}:
        from benchmarks.stage2_backends import ONNX_FILES
        filename = "model_qdq_int8_trt.onnx" if engine == "tensorrt_rtx" and precision == "int8" else ONNX_FILES[precision]
        identity["onnx_sha256"] = file_hash(OUT/"artifacts"/variant/filename)
    if variant=="A":
        identity["moe_source_sha"]=file_hash(OUT.parents[1]/"benchmarks/stage2_moe_kernels.py")
        identity["tile"]=read_json(OUT/"moe_selected_tile.json")
    cachekey=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    cache=OUT/"quality_cache"/(cachekey+".json")
    if cache.exists():
        result=read_json(cache)["result"]
        return {**result,"reused_quality_cache":str(cache)}
    ids, mask, _ = padded_batch(data, 0)
    backend = create_backend(variant, engine, precision, ids, mask, OUT/"artifacts")
    # Catch interop/stream conversion mistakes before the full validation pass.
    quickpath = OUT/"reference_logits"/(variant+"_"+precision+".pt")
    if quickpath.exists() and precision != "int8":
        quickref = torch.load(quickpath, weights_only=True, map_location="cpu")[:32]
        quickactual = backend(ids, mask).float().cpu()
        if not torch.allclose(quickactual, quickref, atol=.05, rtol=.02):
            write_json(folder/(variant+"_"+engine+"_quick_failure.json"),
                       {"max_error": float((quickactual-quickref).abs().max()), "metadata": backend.metadata})
            backend.close()
            raise RuntimeError("Backend failed first 32-example numerical check")
    values = []
    for start in range(0, len(data["labels"]), 32):
        x, m, actual = padded_batch(data, start)
        values.append(backend(x, m)[:actual].float().cpu())
        clock.tick()
    logits = torch.cat(values)
    reference_precision = precision if precision != "int8" else "fp32"
    refpath = OUT/"reference_logits"/(variant+"_"+reference_precision+".pt")
    if not refpath.exists():
        dtype = PRECISIONS[reference_precision]
        refmodel = model_for(variant, dtype, "cuda")
        refvalues = []
        for start in range(0, len(data["labels"]), 32):
            x, m, actual = padded_batch(data, start)
            refvalues.append(refmodel(x, m)[:actual].float().cpu()); clock.tick()
        reference = torch.cat(refvalues)
        refpath.parent.mkdir(exist_ok=True)
        torch.save(reference, refpath)
        del refmodel
    else:
        reference = torch.load(refpath, weights_only=True, map_location="cpu")
    finite = bool(torch.isfinite(logits).all())
    metrics = classification_metrics(logits, data["labels"])
    atol, rtol = ((2e-4, 1e-4) if precision == "fp32" else
                  (.05, .02) if precision == "bf16" else (.02, .01))
    result = {"variant": variant, "engine": engine, "precision": precision,
        "metrics": metrics, "reference_precision": reference_precision,
        "max_abs_logit_error": float((logits-reference).abs().max()),
        "rms_logit_error": float((logits-reference).square().mean().sqrt()),
        "prediction_disagreements": int((logits.argmax(-1)!=reference.argmax(-1)).sum()),
        "prediction_agreement": float((logits.argmax(-1)==reference.argmax(-1)).float().mean()),
        "finite": finite, "atol": None if precision=="int8" else atol,
        "rtol": None if precision=="int8" else rtol,
        "same_precision_numerical_check": None if precision=="int8" else bool(torch.allclose(logits, reference, atol=atol, rtol=rtol)),
        "quality_floor": .9405,
        "quality_gate": finite and metrics["accuracy"] >= .9405,
        "metadata": backend.metadata}
    torch.save(logits, folder/(variant+"_"+engine+"_"+precision+"_validation_logits.pt"))
    backend.close(); del backend
    gc.collect(); torch.cuda.empty_cache()
    write_json(cache,{"identity":identity,"result":result,"validation_logits":str(folder/(variant+"_"+engine+"_"+precision+"_validation_logits.pt"))})
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("screen", "confirm", "probe", "lengths"), default="screen")
    p.add_argument("--cases", nargs="+", default=["D1:cuda_graph:bf16", "N1:cuda_graph:bf16",
        "D1:cuda_graph:fp16", "N1:cuda_graph:fp16", "D1:ort_cuda:fp16", "N1:ort_cuda:fp16",
        "D1:tensorrt_rtx:fp16", "N1:tensorrt_rtx:fp16"])
    p.add_argument("--length", type=int, choices=(32, 64, 128), default=128)
    p.add_argument("--calls", type=int)
    p.add_argument("--rounds", type=int)
    args = p.parse_args()
    folder = run_identity("engines_"+args.phase, vars(args))
    cases = [tuple(x.split(":")) for x in args.cases]
    rows, qualities, failures = [], {}, []
    with budget("engines_"+args.phase) as clock:
        setup(); data = validation()
        indices = stratified(data["labels"], 256, 20261207)
        write_json(folder/"selection.json", {"validation_indices": indices, "test_used": False,
            "quality_floor": .9405, "cases": cases, "length": args.length})
        for variant, engine, precision in cases:
            key = ":".join((variant, engine, precision))
            try:
                qualities[key] = qualify(variant, engine, precision, data, clock, folder)
                write_json(folder/"quality.json", qualities)
                print(json.dumps({"event": "engine_quality", "case": key, "quality": qualities[key]}), flush=True)
            except Exception as exc:
                failures.append({"case": key, "phase": "qualification", "error": str(exc), "traceback": traceback.format_exc()})
                write_json(folder/"failures.json", failures)
                print(json.dumps({"event": "engine_failure", **failures[-1]}), flush=True)
                gc.collect(); torch.cuda.empty_cache()
            clock.tick()
        calls = args.calls or (1000 if args.phase=="confirm" else 32 if args.phase=="probe" else 128)
        rounds = args.rounds or (5 if args.phase=="confirm" else 1 if args.phase=="probe" else 2)
        for repeat in range(rounds):
            order = list(cases); np.random.default_rng(20261207+repeat).shuffle(order)
            for variant, engine, precision in order:
                key = ":".join((variant, engine, precision))
                if key not in qualities or not qualities[key]["quality_gate"]:
                    continue
                for batch in (1, 8, 32):
                    backend = None
                    try:
                        groups = [(data["input_ids"][indices[s:s+batch], :args.length].contiguous().cuda(),
                                   data["attention_mask"][indices[s:s+batch], :args.length].contiguous().cuda())
                                  for s in range(0, len(indices), batch)]
                        backend = create_backend(variant, engine, precision, *groups[0], OUT/"artifacts")
                        row = {"case": key, "repeat": repeat, "batch_size": batch, "length": args.length,
                               "timing": timed(backend, groups, calls, clock), "metadata": backend.metadata}
                        if variant=="A":
                            strict=read_json(OUT/"moe_full_quality_latest.json")
                            check=next(c for c in strict["route_checks"] if c["batch_size"]==batch)
                            row["same_route_eligible"]=check["same_semantics_eligible"]
                            row["strict_check_source"]=strict["folder"]
                            row["scope"]="same-route main comparison" if row["same_route_eligible"] else "diagnostic only: live routing differs"
                        rows.append(row); write_json(folder/"measurements.json", rows)
                        print(json.dumps({"event": "engine_timing", "case": key, "repeat": repeat, "batch": batch,
                                          "p50_ms": row["timing"]["p50_ms"], "throughput": row["timing"]["throughput_texts_per_second"]}), flush=True)
                    except Exception as exc:
                        failures.append({"case": key, "phase": "timing", "batch": batch, "error": str(exc), "traceback": traceback.format_exc()})
                        write_json(folder/"failures.json", failures)
                        print(json.dumps({"event": "engine_failure", **failures[-1]}), flush=True)
                    finally:
                        if backend is not None: backend.close()
                        del backend; gc.collect(); torch.cuda.empty_cache()
                    clock.tick()
        summary = {"folder": str(folder), "quality": qualities, "rows": rows, "failures": failures}
        write_json(folder/"summary.json", summary)
        suffix="_T"+str(args.length) if args.phase=="lengths" else ""
        write_json(OUT/("engines_"+args.phase+suffix+"_latest.json"), summary)


if __name__ == "__main__":
    main()
