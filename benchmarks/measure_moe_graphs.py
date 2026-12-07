"""Supplemental, fixed-shape CUDA Graph baselines; original H2 remains frozen.

Uses the same selected weights, validation indices, precision, SDPA and padded
inputs. A graph replays real new inputs, never cached routes or cached logits.
This module is wired into the guarded launcher only after the original matrix
has completed. All job wall time uses the existing aggregate GPU budget.
"""
import argparse
import csv
import gc
import time

import numpy as np
import torch

from benchmarks.measure_latency import telemetry
from benchmarks.measure_moe import (aggregate, case_name, check_backends,
    count_case, environment_snapshot, input_groups, load_case, make_case, time_case)
from benchmarks.moe_protocol import (GpuBudget, ROOT, classification_metrics,
    context, file_hash, load_data, log, read_json, stratified, write_json)


class StaticGraph:
    """One live model and one captured fixed input shape; copies are timed."""

    @torch.inference_mode()
    def __init__(self, model, ids, mask):
        if model.kind == "moe" or model.pad_policy != "compute_all":
            raise ValueError("Only fixed-shape Dense/Narrow compute_all is capturable here")
        self.model = model
        self.ids, self.mask = ids.clone(), mask.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model(self.ids, self.mask)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.output = model(self.ids, self.mask)
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - start

    @torch.inference_mode()
    def __call__(self, ids, mask):
        if ids.shape != self.ids.shape or mask.shape != self.mask.shape:
            raise ValueError("Graph replay requires its captured shape")
        self.ids.copy_(ids)
        self.mask.copy_(mask)
        self.graph.replay()
        return self.output


def supplemental_context(cfg, out, source):
    original = out / "inference"
    for phase in ("screen", "confirmation", "sensitivity"):
        if not (original / f"{phase}_summary.json").is_file():
            raise RuntimeError("Finish the unchanged main matrix before this supplemental experiment")
    if not (original / "diagnostics_summary.json").is_file():
        raise RuntimeError("Original operator diagnostics are required before graph comparison")
    manifest = read_json(original / "manifest.json")
    if manifest["train_manifest_sha256"] != file_hash(out / "manifest.json"):
        raise RuntimeError("Training identity changed")
    for path, digest in manifest["sources"].items():
        # The launcher gains this exact guarded module after all main phases;
        # every model, dispatch, FLOP and primary timing source remains pinned.
        if path != "benchmarks/run_offline.py" and file_hash(ROOT / path) != digest:
            raise RuntimeError("Original benchmark source changed: " + path)
    hashes = {v: file_hash(out / "selected" / v / "best.pt") for v in ("D1", "N1", "A")}
    if hashes != manifest["checkpoints"]:
        raise RuntimeError("Selected checkpoint identity changed")
    data = load_data(source)["validation"]
    indices = stratified(data["labels"], cfg["benchmark_samples"], cfg["seed"] + 4000)
    if indices != manifest["validation_indices"]:
        raise RuntimeError("Validation benchmark indices changed")
    screen = read_json(original / "screen_summary.json")
    candidates = []
    for backend in ("loop", "packed_loop", "packed_top1", "bmm", "grouped"):
        case = make_case("A", backend)
        if read_json(original / "quality" / (case_name(case) + ".json"))["eligible"]:
            values = [r["p50_ms_mean"] for r in screen["aggregate"]
                      if r["case_id"] == case_name(case) and r["batch_size"] in (1, 32)]
            if len(values) != 2:
                raise RuntimeError("Incomplete original screening")
            candidates.append((float(np.exp(np.log(values).mean())), case))
    if not candidates:
        raise RuntimeError("No same-route MoE backend is eligible")
    best = min(candidates, key=lambda item: item[0])[1]
    cases = [dict(make_case("D1"), execution="cuda_graph"),
             dict(make_case("N1"), execution="cuda_graph"),
             dict(best, execution="eager")]
    folder = out / "inference_graphs"
    folder.mkdir(exist_ok=True)
    identity = {"original_manifest_sha256": file_hash(original / "manifest.json"),
                "original_screen_sha256": file_hash(original / "screen_summary.json"),
                "checkpoints": hashes, "validation_indices": indices, "cases": cases,
                "sources": {name: file_hash(ROOT / name) for name in (
                    "benchmarks/measure_moe_graphs.py", "benchmarks/measure_moe.py",
                    "benchmarks/run_offline.py", "benchmarks/moe_process_run.py",
                    "benchmarks/moe_inference_dispatch.py", "benchmarks/moe_flops.py")},
                "rounds": 5, "min_calls": 1000, "order_seed": cfg["seed"] + 17000,
                "bulk_probe": {"batches": [64, 128], "rounds": 3, "calls": 64,
                               "warmup": 20, "order_seed": cfg["seed"] + 18000,
                               "scope": "Exploratory overhead-amortization check, outside the primary H2 gate"},
                "scope": "Supplemental stronger baselines; original H2 unchanged; all compute_all, BF16+SDPA, GPU resident T128",
                "selection": "Eligible compute_all MoE minimizing original screen geometric mean B1/B32 P50",
                "timing": "New GPU inputs copied to fixed graph buffers each call; capture outside steady-state timing",
                "criteria": "Same as main H2: >=5% paired mean P50 or throughput gain, all 5 directions agree, mean P95/P99 ratios <=1.05"}
    path = folder / "manifest.json"
    if path.exists() and read_json(path) != identity:
        raise RuntimeError("Preserve the existing supplemental identity")
    if not path.exists():
        write_json(path, identity)
        write_json(folder / "environment.json", environment_snapshot())
    return folder, data, indices, cases


def name(case):
    return case_name(case) + "_" + case["execution"]


@torch.inference_mode()
def qualify_graph(cfg, out, source, folder, data, indices, case, budget):
    path = folder / (name(case) + "_quality.json")
    if path.exists():
        result = read_json(path)
        if not result["eligible"]:
            raise RuntimeError("Previously failed graph qualification")
        return result
    model = load_case(cfg, out, source, case)
    result = {"case": case, "comparisons": [], "capture_seconds": [], "eligible": True}
    for batch in (32, 1, 8):
        chosen = list(range(len(data["labels"]))) if batch == 32 else indices[:128]
        groups = input_groups(data, chosen, batch)
        graph = None
        max_error, disagreements, exact = 0.0, 0, True
        values = []
        for ids, mask, _ in groups:
            if graph is None or graph.ids.shape != ids.shape:
                del graph
                graph = StaticGraph(model, ids, mask)
                result["capture_seconds"].append(graph.capture_seconds)
            reference = model(ids, mask)
            actual = graph(ids, mask)
            max_error = max(max_error, float((reference.float() - actual.float()).abs().max()))
            disagreements += int((reference.argmax(-1) != actual.argmax(-1)).sum())
            exact &= bool(torch.equal(reference, actual))
            if batch == 32:
                values.append(actual.float().cpu())
            budget.tick()
        result["comparisons"].append({"batch_size": batch, "samples": len(chosen),
            "max_abs_logit_error": max_error, "prediction_disagreements": disagreements,
            "bitwise_equal": exact})
        result["eligible"] &= exact and disagreements == 0
        if batch == 32:
            result["metrics"] = classification_metrics(torch.cat(values), data["labels"])
        del graph, groups
    write_json(path, result)
    log(out, "graph_quality", **result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if not result["eligible"]:
        raise RuntimeError("CUDA Graph changed predictions or numerical results; do not time as equivalent")
    return result


def compare(summary, cases):
    results = []
    moe = next(c for c in cases if c["variant"] == "A")
    for variant in ("D1", "N1"):
        baseline = next(c for c in cases if c["variant"] == variant)
        for batch in (1, 8, 32):
            d = next(r for r in summary["aggregate"] if r["case_id"] == name(baseline) and r["batch_size"] == batch)
            m = next(r for r in summary["aggregate"] if r["case_id"] == name(moe) and r["batch_size"] == batch)
            latency = np.array(m["p50_ms_by_repeat"]) / d["p50_ms_by_repeat"]
            throughput = np.array(m["throughput_texts_per_second_by_repeat"]) / d["throughput_texts_per_second_by_repeat"]
            tails = {q: m[q + "_mean"] / d[q + "_mean"] for q in ("p95_ms", "p99_ms")}
            checks = [r["correctness"] for r in summary["rows"]
                      if r["case_id"] == name(moe) and r["batch_size"] == batch and r["correctness"]]
            equivalent = bool(checks) and all(x["same_semantics_eligible"] for x in checks)
            gain = (latency.mean() <= .95 and bool((latency < 1).all())) or (
                throughput.mean() >= 1.05 and bool((throughput > 1).all()))
            results.append({"baseline": variant, "batch_size": batch,
                "latency_ratio_by_repeat": latency.tolist(), "throughput_ratio_by_repeat": throughput.tolist(),
                "mean_latency_reduction": float(1 - latency.mean()),
                "mean_throughput_improvement": float(throughput.mean() - 1),
                "tail_ratios": tails, "same_semantics_eligible": equivalent,
                "passes_same_performance_rule": bool(equivalent and len(latency) == 5 and gain and max(tails.values()) <= 1.05)})
    return {"scope": "Supplemental CUDA Graph baseline comparison; does not overwrite original H2", "results": results}


@torch.inference_mode()
def verify_new_graph_shape(model, execution, groups, budget):
    error, disagreements, exact = 0.0, 0, True
    for ids, mask, _ in groups:
        reference, actual = model(ids, mask), execution(ids, mask)
        error = max(error, float((reference.float() - actual.float()).abs().max()))
        disagreements += int((reference.argmax(-1) != actual.argmax(-1)).sum())
        exact &= bool(torch.equal(reference, actual))
        budget.tick()
    result = {"applicable": True, "graph_max_abs_error": error,
              "prediction_disagreements": disagreements,
              "same_semantics_eligible": exact and disagreements == 0,
              "scope": "Graph versus eager on all 1024 benchmark inputs at this actual batch shape"}
    if not result["same_semantics_eligible"]:
        raise RuntimeError("The larger-batch graph changed numerical results")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=["compare", "bulk"], required=True)
    args = parser.parse_args()
    cfg, out, source = context(args.config)
    bulk = args.phase == "bulk"
    phase = "inference_cuda_graphs_bulk" if bulk else "inference_cuda_graphs"
    with GpuBudget(out, cfg["gpu_budget_seconds"], phase) as budget:
        folder, data, indices, cases = supplemental_context(cfg, out, source)
        if bulk and not (folder / "summary.json").is_file():
            raise RuntimeError("Finish the qualified graph comparison before the exploratory bulk probe")
        for case in cases:
            if case["execution"] == "cuda_graph":
                qualify_graph(cfg, out, source, folder, data, indices, case, budget)
        if bulk:
            folder = folder / "bulk"
            folder.mkdir(exist_ok=True)
        repeats, calls, warmup = (3, 64, 20) if bulk else (5, 1000, 50)
        batches = [64, 128] if bulk else cfg["benchmark_batches"]
        rows = []
        for repeat in range(repeats):
            order = np.random.default_rng(cfg["seed"] + (18000 if bulk else 17000) + repeat).permutation(len(cases))
            for pos in order:
                case = cases[int(pos)]
                model = load_case(cfg, out, source, case)
                for batch in np.roll(batches, repeat).tolist():
                    path = folder / f"{name(case)}_b{batch}_r{repeat}.json"
                    if path.exists():
                        rows.append(read_json(path))
                        continue
                    groups = input_groups(data, indices, batch)
                    checks = check_backends(model, data, indices, batch, budget=budget) if repeat == 0 and case["variant"] == "A" else None
                    if checks and not checks["same_semantics_eligible"]:
                        raise RuntimeError("Live MoE routes changed in supplemental qualification")
                    compute = count_case(model, groups, case["backend"])
                    execution = StaticGraph(model, groups[0][0], groups[0][1]) if case["execution"] == "cuda_graph" else model
                    if bulk and repeat == 0 and case["execution"] == "cuda_graph":
                        checks = verify_new_graph_shape(model, execution, groups, budget)
                    before = telemetry()
                    timing, raw = time_case(execution, groups, max(calls, len(groups)), warmup, budget)
                    after = telemetry()
                    row = {"case_id": name(case), "case": case, "batch_size": batch, "repeat": repeat,
                           "timing": timing, "compute": compute, "correctness": checks,
                           "capture_seconds": getattr(execution, "capture_seconds", None),
                           "telemetry_before": before, "telemetry_after": after}
                    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["call", "batch_size", "sequence_length", "latency_ms"])
                        writer.writerows((i, batch, 128, value) for i, value in enumerate(raw))
                    write_json(path, row)
                    rows.append(row)
                    log(out, "graph_inference_cell", phase=phase, case_id=name(case), batch_size=batch, repeat=repeat, **timing)
                    del execution, groups
                    gc.collect()
                    torch.cuda.empty_cache()
                    budget.tick()
                del model
                gc.collect()
                torch.cuda.empty_cache()
        summary = {"phase": phase, "aggregate": aggregate(rows), "rows": rows,
                   "scope": "Exploratory three-round bulk probe; no primary H2 decision" if bulk else "Supplemental five-round graph baseline comparison"}
        write_json(folder / "summary.json", summary)
        if bulk:
            log(out, "graph_bulk_summary", aggregate=summary["aggregate"], scope=summary["scope"])
        else:
            decision = compare(summary, cases)
            write_json(folder / "comparison.json", decision)
            log(out, "graph_comparison", **decision)


if __name__ == "__main__":
    main()
