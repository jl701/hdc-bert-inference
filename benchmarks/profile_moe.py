"""Bounded local inference diagnostics, separate from scored timing rounds."""
import gc
import time
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.moe_protocol import log, read_json, write_json
from models import fixed_budget_moe as ffn_module


def backend_evidence(backend):
    version = torch.__version__.split("+")[0]
    capability = list(torch.cuda.get_device_capability())
    result = {"api": backend, "torch_version": version, "compute_capability": capability,
              "application_level_fallback": False}
    if backend == "grouped" and version == "2.10.0":
        fast = capability[0] in (9, 10)
        result.update({
            "library_execution_expected_from_pinned_source":
                "native grouped BF16 fast path" if fast else "CPU offsets and individual GPU mm calls",
            "library_fallback_expected": not fast,
            "evidence_type": "upstream v2.10.0 dispatch source; profiler observations recorded separately",
            "sources": [
                "https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/GroupedBlas.cpp",
                "https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cuda/CUDAScaledBlas.h",
                "https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/GroupedMMUtils.h"],
        })
    return result


@torch.inference_mode()
def paired_router_timing(model, groups, budget):
    """Same weights/inputs/routes; replay isolates a diagnostic routing cost."""
    routes = []
    max_error, disagreements = 0.0, 0
    for ids, mask, _ in groups:
        reference, _, records = model(ids, mask, collect_routes=True)
        route = {i: (r[0], r[1]) for i, r in records.items()}
        actual = model(ids, mask, routes=route)
        max_error = max(max_error, float((actual.float() - reference.float()).abs().max()))
        disagreements += int((actual.argmax(-1) != reference.argmax(-1)).sum())
        routes.append(route)
    if disagreements:
        raise RuntimeError("Diagnostic route replay changed predictions")
    times = {"live": [], "replay": []}
    for _ in range(10):
        model(groups[0][0], groups[0][1])
    # Alternate order per round to reduce clock/temperature/order confounding.
    for round_id in range(4):
        for mode in (["live", "replay"] if round_id % 2 == 0 else ["replay", "live"]):
            values = []
            for j in range(30):
                pos = j % len(groups)
                ids, mask, _ = groups[pos]
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == "live":
                    model(ids, mask)
                else:
                    model(ids, mask, routes=routes[pos])
                torch.cuda.synchronize()
                values.append((time.perf_counter() - start) * 1000)
            times[mode].append(float(np.median(values)))
            budget.tick()
    return {"live_p50_ms_by_round": times["live"], "replay_p50_ms_by_round": times["replay"],
            "mean_paired_p50_router_difference_ms": float(np.mean(np.array(times["live"]) - times["replay"])),
            "replay_max_abs_logit_error": max_error, "prediction_disagreements": disagreements,
            "scope": "diagnostic only; cached routes cannot be used for unknown service requests; not an H2 candidate"}


def ancestors(event):
    names = []
    while event is not None:
        names.append(event.name)
        event = event.cpu_parent
    return names


def paired_accuracy_evidence(out, data, seed):
    """Exploratory intervals conditional on validation-selected checkpoints."""
    labels = data["labels"].numpy()
    correct = {}
    for variant in ("D1", "N1", "A"):
        values = torch.load(out / "selected" / variant / "best_validation_logits.pt",
                            map_location="cpu", weights_only=True)
        correct[variant] = values.argmax(-1).numpy() == labels
    groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    result = []
    for baseline in ("D1", "N1"):
        difference = correct["A"].astype(float) - correct[baseline]
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(2000):
            indices = np.concatenate([rng.choice(group, len(group)) for group in groups])
            samples.append(float(difference[indices].mean()))
        result.append({"comparison": "A minus " + baseline,
                       "accuracy_difference_pp": float(100 * difference.mean()),
                       "paired_stratified_bootstrap_95pct_pp": (100 * np.quantile(samples, [.025, .975])).tolist(),
                       "moe_only_correct": int((correct["A"] & ~correct[baseline]).sum()),
                       "baseline_only_correct": int((~correct["A"] & correct[baseline]).sum())})
    return {"rows": result, "resamples": 2000, "seed": seed,
            "scope": "exploratory, conditional on selected weights; validation is also used for epoch selection; not an independent test or across-seed interval; frozen gates unchanged"}


@torch.inference_mode()
def operator_trace(model, ids, mask, path):
    from torch.profiler import ProfilerActivity, profile, record_function, supported_activities

    original_route, original_dispatch = ffn_module.SparseFFN.route, ffn_module.dispatch

    def route(self, *args, **kwargs):
        with record_function("moe.router"):
            return original_route(self, *args, **kwargs)

    def dispatch(*args, **kwargs):
        with record_function("moe.dispatch_including_expert_gemm"):
            return original_dispatch(*args, **kwargs)

    activities = [ProfilerActivity.CPU]
    if ProfilerActivity.CUDA in supported_activities():
        activities.append(ProfilerActivity.CUDA)
    for _ in range(10):
        model(ids, mask)
    torch.cuda.synchronize()
    with patch.object(ffn_module.SparseFFN, "route", route), patch.object(ffn_module, "dispatch", dispatch):
        with profile(activities=activities, record_shapes=False, with_stack=False) as prof:
            for _ in range(2):
                with record_function("model.forward"):
                    model(ids, mask)
                torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    categories = {}
    grouped_child_mm = 0
    for event in prof.events():
        if not str(event.device_type).endswith("CPU"):
            continue
        names = ancestors(event)
        if event.name == "aten::mm" and "aten::_grouped_mm" in names:
            grouped_child_mm += 1
        category = ("router" if "moe.router" in names else
                    "expert_dispatch_and_gemm" if "moe.dispatch_including_expert_gemm" in names else
                    "other")
        value = categories.setdefault(category, {"self_cpu_us": 0.0, "self_device_us": 0.0,
                                                  "synchronization_calls": 0})
        value["self_cpu_us"] += event.self_cpu_time_total
        value["self_device_us"] += event.self_device_time_total
        value["synchronization_calls"] += int("Synchronize" in event.name)
    operators = [{"name": event.key, "calls": event.count,
                  "self_cpu_us": event.self_cpu_time_total,
                  "self_device_us": event.self_device_time_total}
                 for event in prof.key_averages()]
    operators.sort(key=lambda item: item["self_cpu_us"], reverse=True)
    return {"forwards": 2, "categories": categories, "operators": operators,
            "grouped_mm_child_individual_mm_calls": grouped_child_mm,
            "cuda_profiler_requested": ProfilerActivity.CUDA in activities,
            "cuda_events_observed": any(str(event.device_type).endswith("CUDA") for event in prof.events()),
            "trace": str(path),
            "scope": "profiler adds overhead; self times are diagnostics, not scored latency; dispatch range includes expert GEMMs"}


@torch.inference_mode()
def run_diagnostics(cfg, out, source, bench, data, indices, selection, budget, load_case, input_groups):
    folder = bench / "diagnostics"
    folder.mkdir(exist_ok=True)
    cases = list(selection["cases"])
    # Include all runnable MoE implementations, even when numerical differences
    # made them ineligible for the scored same-semantics comparison.
    for backend in ("loop", "packed_loop", "packed_top1", "bmm", "grouped"):
        case = dict(selection["best_moe"], backend=backend)
        name = "_".join(str(case[k]) for k in ("variant", "backend", "precision", "attention", "pad_policy", "trim"))
        quality = read_json(bench / "quality" / (name + ".json"))
        if "error" not in quality and case not in cases:
            cases.append(case)
    rows = []
    for case in cases:
        name = "_".join(str(case[k]) for k in ("variant", "backend", "precision", "attention", "pad_policy", "trim"))
        pending = [batch for batch in cfg["benchmark_batches"] if not (folder / f"{name}_b{batch}.json").exists()]
        model = load_case(cfg, out, source, case) if pending else None
        for batch in cfg["benchmark_batches"]:
            path = folder / f"{name}_b{batch}.json"
            if path.exists():
                rows.append(read_json(path))
                continue
            chosen = indices[:batch] + indices[384:384 + batch] + indices[768:768 + batch]
            groups = input_groups(data, chosen, batch, case["trim"])
            row = {"case": case, "batch_size": batch, "backend_evidence": backend_evidence(case["backend"])}
            if model.kind == "moe":
                row["router_replay"] = paired_router_timing(model, groups, budget)
            row["profile"] = operator_trace(model, groups[0][0], groups[0][1], path.with_suffix(".trace.json"))
            write_json(path, row)
            rows.append(row)
            log(out, "inference_diagnostics", case_id=name, batch_size=batch,
                grouped_child_mm=row["profile"]["grouped_mm_child_individual_mm_calls"],
                router_difference_ms=row.get("router_replay", {}).get("mean_paired_p50_router_difference_ms"))
            del groups
            budget.tick()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write_json(bench / "diagnostics_summary.json", {"rows": rows, "selection_unchanged": True})
    write_json(bench / "paired_accuracy.json", paired_accuracy_evidence(out, data, cfg["seed"] + 9000))
