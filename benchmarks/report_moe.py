"""Summarise saved evidence only; never load model weights or launch GPU work."""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def csv_file(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact_evidence(out, destination, resources):
    """Keep compact numerical evidence and hashes beside the readable report."""
    value = {"schema_version": 1, "source_run": str(out),
             "training_resources": resources, "artifacts": {}, "sha256": {}}
    if (destination / "inference_environment.json").is_file():
        value["inference_environment"] = read(destination / "inference_environment.json")
    names = ["manifest.json", "selected_summary.json", "gpu_budget.json",
             "interrupted_confirmation_20261206/recovery.json",
             "dense_baseline_validation.json", "inference/manifest.json", "inference/environment.json",
             "inference/inference_selection.json", "inference/h2_decision.json", "inference/paired_accuracy.json",
             "inference_graphs/manifest.json", "inference_graphs/environment.json", "inference_graphs/comparison.json"]
    for path in sorted((out / "inference" / "quality").glob("*.json")):
        names.append(path.relative_to(out).as_posix())
    for path in sorted((out / "inference_graphs").glob("*_quality.json")):
        names.append(path.relative_to(out).as_posix())
    names += ["inference/" + phase + "_summary.json" for phase in ("screen", "confirmation", "sensitivity", "diagnostics")]
    names.append("inference_graphs/summary.json")
    names.append("inference_graphs/bulk/summary.json")
    for name in names:
        path = out / name
        if not path.is_file():
            continue
        item = read(path)
        if "aggregate" in item:
            item = {key: val for key, val in item.items() if key != "rows"}
        elif name == "inference/diagnostics_summary.json":
            rows = []
            for row in item["rows"]:
                row = dict(row)
                row["profile"] = {key: val for key, val in row["profile"].items() if key != "operators"}
                rows.append(row)
            item = dict(item, rows=rows)
        value["artifacts"][name] = item
        with path.open("rb") as stream:
            value["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (destination / "evidence.json").write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def resource_summary(out):
    starts, end = {}, None
    for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item.get("phase") != "selected":
            continue
        if item["event"] == "training_start":
            starts[item["variant"]] = datetime.fromisoformat(item["time"])
        elif item["event"] == "job_end":
            end = datetime.fromisoformat(item["time"])
    if len(starts) != 3 or end is None:
        return []
    samples = []
    for path in sorted(out.glob("formal_resource_*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            samples.extend(csv.DictReader(stream))
    ordered = sorted(starts, key=starts.get)
    result = []
    for index, variant in enumerate(ordered):
        stop = starts[ordered[index + 1]] if index + 1 < len(ordered) else end
        selected = [row for row in samples if starts[variant] <= datetime.fromisoformat(row["utc_time"]) < stop]
        if not selected:
            continue
        result.append({"variant": variant, "samples": len(selected),
                       "sampled_device_memory_max_mib": max(float(row["memory_used_mib"]) for row in selected),
                       "mean_device_utilization_pct": sum(float(row["utilization_pct"]) for row in selected) / len(selected),
                       "mean_device_power_w": sum(float(row["power_w"]) for row in selected) / len(selected),
                       "sampled_temperature_max_c": max(float(row["temperature_c"]) for row in selected)})
    return result


def inference_environment(out):
    """Match native two-second samples to completed jobs, excluding idle/retries."""
    path = out / "continuous_gpu_20261206_attempt2.csv"
    if not path.exists():
        return {"rows": [], "scope": "Continuous native GPU log unavailable"}
    shanghai = timezone(timedelta(hours=8))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        samples = [(datetime.strptime(row["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=shanghai), row)
                   for row in csv.DictReader(stream)]
    starts, rows = {}, []
    for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        phase = item.get("phase", "")
        if not phase.startswith("inference_"):
            continue
        if item["event"] == "job_start":
            starts[phase] = datetime.fromisoformat(item["time"])
        elif item["event"] == "job_end" and item.get("ok") and phase in starts:
            start, end = starts[phase], datetime.fromisoformat(item["time"])
            chosen = [row for stamp, row in samples if start <= stamp < end]
            if not chosen:
                continue
            rows.append({"phase": phase, "start": start.isoformat(), "end": end.isoformat(),
                         "samples": len(chosen),
                         "sampled_device_memory_max_mib": max(float(r["memory_used_mib"]) for r in chosen),
                         "mean_device_utilization_pct": sum(float(r["utilization_pct"]) for r in chosen) / len(chosen),
                         "sampled_temperature_max_c": max(float(r["temperature_c"]) for r in chosen),
                         "confirmation_samples_above_1500_mib": sum(float(r["memory_used_mib"]) > 1500 for r in chosen) if phase == "inference_confirmation" else None})
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"rows": rows, "source": str(path), "sha256": digest,
            "scope": "Whole-device two-second samples, not allocator peaks; no claim about events between samples. The 1500 MiB check applies only to the restarted BF16 confirmation."}


def curves(out, destination):
    # Earlier interrupted attempts remain in progress.jsonl. Keep the last
    # observation for a variant/epoch/step instead of concatenating retries.
    progress = {}
    for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item.get("phase") == "selected" and item["event"] == "training_progress":
            key = (item["variant"], item["epoch"], item["step"])
            progress[key] = item
    training, expert, epochs = [], [], []
    for key in sorted(progress):
        item = progress[key]
        training.append({"variant": key[0], "epoch": key[1], "step": key[2],
                         "global_step": (key[1] - 1) * item["steps"] + key[2],
                         "epoch_running_loss": item["mean_losses"][0],
                         "epoch_running_ce": item["mean_losses"][1],
                         "epoch_running_kd": item["mean_losses"][2],
                         "epoch_running_balance": item["mean_losses"][3],
                         "epoch_elapsed_seconds": item["seconds"]})
        for layer, fractions in enumerate(item.get("expert_load", []), start=7):
            for index, fraction in enumerate(fractions):
                expert.append({"epoch": key[1], "step": key[2],
                               "global_step": training[-1]["global_step"],
                               "layer": layer, "expert": index, "window_mean_valid_token_fraction": fraction})
    for variant in ("D1", "N1", "A"):
        for item in read(out / "selected" / variant / "history.json"):
            epochs.append({"variant": variant, "epoch": item["epoch"], "steps": item["steps"],
                           "accuracy": item["validation"]["accuracy"],
                           "macro_f1": item["validation"]["macro_f1"],
                           "validation_ce": item["validation"]["ce"],
                           "train_and_validation_seconds": item["training_seconds"]})
    csv_file(destination / "training_curves.csv", training)
    csv_file(destination / "validation_curves.csv", epochs)
    csv_file(destination / "expert_load_curves.csv", expert)
    return training, epochs, expert


def plot_curves(destination, training, epochs, expert):
    os.environ.setdefault("MPLCONFIGDIR", str(destination / "matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = {"D1": "#315a90", "N1": "#bc7134", "A": "#16816a"}
    for variant, color in colors.items():
        rows = [x for x in training if x["variant"] == variant]
        axes[0, 0].plot([x["global_step"] for x in rows],
                        [x["epoch_running_ce"] for x in rows], label=variant, color=color)
        rows = [x for x in epochs if x["variant"] == variant]
        for ax, metric in ((axes[0, 1], "accuracy"), (axes[1, 0], "macro_f1")):
            ax.plot([x["epoch"] for x in rows], [100 * x[metric] for x in rows],
                    marker="o", label=variant, color=color)
            ax.set_xticks([1, 2, 3])
    for layer in sorted({x["layer"] for x in expert}):
        rows = [x for x in expert if x["layer"] == layer and x["expert"] == 0]
        axes[1, 1].plot([x["global_step"] for x in rows],
                        [x["window_mean_valid_token_fraction"] for x in rows], label=f"Layer {layer}", lw=1)
    labels = [("Training CE (running epoch mean)", "Optimizer step", "CE"),
              ("Validation accuracy", "Epoch", "Accuracy (%)"),
              ("Validation macro-F1", "Epoch", "Macro-F1 (%)"),
              ("Expert 0 share; expert 1 = 1 - share", "Optimizer step", "Window mean valid-token fraction")]
    for ax, (title, xlabel, ylabel) in zip(axes.flat, labels):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[1, 1].set_ylim(0, 1)
    fig.savefig(destination / "training_curves.png", dpi=180)
    fig.savefig(destination / "training_curves.svg")
    plt.close(fig)


def plot_inference(destination, summary, graphs=None):
    os.environ.setdefault("MPLCONFIGDIR", str(destination / "matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Primary BF16 + SDPA comparison", summary)]
    if graphs is not None:
        panels.append(("Supplemental CUDA Graph baselines", graphs))
    fig, axes = plt.subplots(len(panels), 3, figsize=(12, 3.4 * len(panels)),
                             squeeze=False, layout="constrained")
    colors = {"D1": "#315a90", "N1": "#bc7134", "A": "#16816a"}
    for row_index, (title, values) in enumerate(panels):
        for col, batch in enumerate((1, 8, 32)):
            ax = axes[row_index, col]
            rows = sorted([x for x in values["aggregate"] if x["batch_size"] == batch],
                          key=lambda x: (("D1", "N1", "A").index(x["case"]["variant"]), x["case"]["backend"]))
            labels = [x["case"]["variant"] + "\n" + ("CUDA Graph" if x["case"].get("execution") == "cuda_graph"
                       else x["case"]["backend"] if x["case"]["variant"] == "A" else "eager") for x in rows]
            bars = ax.bar(range(len(rows)), [x["p50_ms_mean"] for x in rows],
                          color=[colors[x["case"]["variant"]] for x in rows])
            for index, item in enumerate(rows):
                points = item["p50_ms_by_repeat"]
                ax.scatter([index] * len(points), points, color="#222222", s=10, zorder=3)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
            ax.set_xticks(range(len(rows)), labels, fontsize=8)
            ax.set(title=f"{title}\nBatch {batch}", ylabel="P50 model latency (ms)")
            ax.set_ylim(0, max(max(x["p50_ms_by_repeat"]) for x in rows) * 1.18)
            ax.grid(axis="y", alpha=.2)
    fig.savefig(destination / "inference_latency.png", dpi=180)
    fig.savefig(destination / "inference_latency.svg")
    plt.close(fig)


def report(out, destination, plots):
    selected = read(out / "selected_summary.json")
    if any(x["epochs_completed"] != 3 for x in selected["results"].values()):
        raise RuntimeError("Three complete epochs per variant are required for the final report")
    destination.mkdir(parents=True, exist_ok=False)
    training, epochs, expert = curves(out, destination)
    d0 = read(out / "dense_baseline_validation.json")["accuracy"]
    d1 = selected["results"]["D1"]["best_validation"]["accuracy"]
    rows, class_rows = [], []
    for variant, result in selected["results"].items():
        metric = result["best_validation"]
        rows.append([variant, result["selected_epoch"], f'{100 * metric["accuracy"]:.4f}',
                     f'{100 * metric["macro_f1"]:.4f}',
                     f'{100 * (metric["accuracy"] - d0):+.4f}',
                     f'{100 * (metric["accuracy"] - d1):+.4f}', str(result["updates"])])
        for index, (precision, recall) in enumerate(zip(metric["class_precision"], metric["class_recall"])):
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            class_rows.append([variant, index, f'{100 * precision:.3f}', f'{100 * recall:.3f}', f'{100 * f1:.3f}'])
    text = ["# Fixed-budget MoE formal evidence", "",
            "All model and backend selection uses validation data. No test-set selection is included.", "",
            table(["Model", "Selected epoch", "Accuracy %", "Macro-F1 %", "vs D0 (pp)", "vs D1 (pp)", "Steps by epoch"], rows), "",
            f'Frozen quality floor: {100 * selected["threshold"]:.4f}%. MoE passed: {selected["moe_quality_goal_met"]}.', "",
            "D0 is the original prepared Dense baseline. D1 is the equally continued Dense control.", "",
            table(["Model", "Class index", "Precision %", "Recall %", "F1 %"], class_rows), "",
            "## Resource accounting", "",
            "Epoch wall time below includes validation, but excludes subsequent checkpoint serialization. "
            "The GPU budget ledger charges whole-job wall time including CPU and I/O; it is not summed CUDA kernel time.", "",
            table(["Model", "Epoch train + validation seconds"],
                  [[v, f'{sum(x["train_and_validation_seconds"] for x in epochs if x["variant"] == v):.2f}']
                   for v in ("D1", "N1", "A")]), ""]
    budget = read(out / "gpu_budget.json")
    text += [f'Total job budget charged at report generation: {budget["charged_seconds"]:.2f} seconds.', "",
             "Whole-device GPU samples are separate CSV logs; they include the desktop and cannot be called model-only peak memory.", ""]
    resources = resource_summary(out)
    if resources:
        csv_file(destination / "training_resources.csv", resources)
        text += [table(["Model", "10-second samples", "Sampled whole-GPU max MiB", "Mean GPU utilization %", "Mean GPU power W", "Sampled max temperature C"],
                       [[x["variant"], x["samples"], f'{x["sampled_device_memory_max_mib"]:.0f}',
                         f'{x["mean_device_utilization_pct"]:.1f}', f'{x["mean_device_power_w"]:.1f}',
                         f'{x["sampled_temperature_max_c"]:.0f}'] for x in resources]), ""]
    bench = out / "inference"
    quality_paths = sorted((bench / "quality").glob("*.json"))
    parameter_rows = []
    for variant in ("D1", "N1", "A"):
        path = bench / "quality" / f"{variant}_loop_bfloat16_sdpa_compute_all_False.json"
        if path.exists() and "parameters" in read(path):
            item = read(path)["parameters"]
            parameter_rows.append([variant, item["total_parameters"], item["router_parameters"],
                                   item["activated_transformer_matrix_parameters_per_valid_token"]])
    if parameter_rows:
        text += ["## Parameters", "", table(["Model", "Total", "Router", "Active transformer matrix parameters/token"], parameter_rows), "",
                 "Activated parameters count transformer matrices only. Embedding lookup rows, LayerNorm, biases "
                 "and the sample-level classifier are not included in that column; total parameters include them.", ""]
    for phase in ("screen", "confirmation", "sensitivity"):
        path = bench / f"{phase}_summary.json"
        if not path.exists():
            text += [f"{phase}: no completed summary available.", ""]
            continue
        summary = read(path)
        rows, flat = [], []
        for item in summary["aggregate"]:
            rows.append([item["case_id"], item["batch_size"], item["repeats"],
                         f'{item["p50_ms_mean"]:.3f}', f'{item["p95_ms_mean"]:.3f}',
                         f'{item["p99_ms_mean"]:.3f}', f'{item["throughput_texts_per_second_mean"]:.1f}',
                         f'{item["matmul_flops_per_text"] / 1e9:.4f}', f'{item["peak_allocated_bytes"] / 2**20:.1f}'])
            flat.append({key: value for key, value in item.items() if not isinstance(value, (list, dict))})
        csv_file(destination / f"{phase}_aggregate.csv", flat)
        text += [f"## {phase}", "", table(["Case", "Batch", "Rounds", "P50 ms", "P95 ms", "P99 ms", "texts/s", "Executed GFLOPs/text", "Peak allocated MiB"], rows), ""]
    decision = bench / "h2_decision.json"
    if decision.exists():
        value = read(decision)
        text += ["## Frozen H2 decision", "", f'Supported in this run: {value["h2_supported_in_this_run"]}.', "",
                 table(["Batch", "P50 change % (positive = faster)", "Throughput change %", "P95 ratio", "P99 ratio", "Pass"],
                       [[x["batch_size"], f'{100*x["mean_latency_reduction"]:.2f}',
                         f'{100*x["mean_throughput_improvement"]:.2f}',
                         f'{x["tail_ratios"]["p95_ms"]:.3f}', f'{x["tail_ratios"]["p99_ms"]:.3f}', x["passes"]]
                        for x in value["results"]]), ""]
    if quality_paths:
        rows = []
        for path in quality_paths:
            item = read(path)
            metrics = item.get("metrics", {})
            rows.append([path.stem, f'{100 * metrics["accuracy"]:.4f}' if metrics else "N/A",
                         f'{100 * metrics["macro_f1"]:.4f}' if metrics else "N/A", item["eligible"],
                         item.get("reference_prediction_disagreements", "N/A"),
                         item.get("error", "").replace("\n", " ").replace("|", "/")])
        text += ["## Backend quality and availability", "",
                 table(["Case", "Accuracy %", "Macro-F1 %", "Eligible", "Full-validation prediction disagreements", "Unavailable reason"], rows), ""]
    paired_path = bench / "paired_accuracy.json"
    if paired_path.exists():
        paired = read(paired_path)
        text += ["## Exploratory paired validation evidence", "", paired["scope"], "",
                 table(["Comparison", "Accuracy difference pp", "Paired 95% interval pp", "MoE only correct", "Baseline only correct"],
                       [[x["comparison"], f'{x["accuracy_difference_pp"]:+.4f}',
                         str(x["paired_stratified_bootstrap_95pct_pp"]), x["moe_only_correct"], x["baseline_only_correct"]]
                        for x in paired["rows"]]), ""]
    diagnostics_path = bench / "diagnostics_summary.json"
    if diagnostics_path.exists():
        diagnostics = read(diagnostics_path)
        rows, flat = [], []
        for item in diagnostics["rows"]:
            profile = item["profile"]
            router = profile["categories"].get("router", {})
            dispatch = profile["categories"].get("expert_dispatch_and_gemm", {})
            forwards = profile["forwards"]
            observed = profile["cuda_events_observed"]
            calls = {x["name"]: x["calls"] / forwards for x in profile["operators"]}
            replay = item.get("router_replay", {}).get("mean_paired_p50_router_difference_ms")
            record = {"model": item["case"]["variant"], "backend": item["case"]["backend"],
                      "batch": item["batch_size"], "router_replay_difference_ms": replay,
                      "router_self_cpu_ms_per_forward": router.get("self_cpu_us", 0) / forwards / 1000,
                      "dispatch_and_gemm_self_cpu_ms_per_forward": dispatch.get("self_cpu_us", 0) / forwards / 1000,
                      "router_self_device_ms_per_forward": router.get("self_device_us", 0) / forwards / 1000 if observed else None,
                      "dispatch_and_gemm_self_device_ms_per_forward": dispatch.get("self_device_us", 0) / forwards / 1000 if observed else None,
                      "dispatch_synchronization_calls_per_forward": dispatch.get("synchronization_calls", 0) / forwards if observed else None,
                      "cpu_local_scalar_calls_per_forward": calls.get("aten::_local_scalar_dense", 0),
                      "cpu_nonzero_calls_per_forward": calls.get("aten::nonzero", 0),
                      "grouped_api_calls_per_forward": calls.get("aten::_grouped_mm", 0),
                      "efficient_attention_api_calls_per_forward": calls.get("aten::_scaled_dot_product_efficient_attention", 0),
                      "individual_mm_under_grouped_per_forward": profile["grouped_mm_child_individual_mm_calls"] / forwards,
                      "cuda_events_observed": observed}
            flat.append(record)
            rows.append([record["model"], record["backend"], record["batch"],
                         f'{replay:.3f}' if replay is not None else "N/A",
                         f'{record["router_self_cpu_ms_per_forward"]:.3f}',
                         f'{record["dispatch_and_gemm_self_cpu_ms_per_forward"]:.3f}',
                         record["dispatch_synchronization_calls_per_forward"] if observed else "N/A",
                         record["cpu_local_scalar_calls_per_forward"],
                         record["cpu_nonzero_calls_per_forward"],
                         record["individual_mm_under_grouped_per_forward"]])
        csv_file(destination / "operator_diagnostics.csv", flat)
        text += ["## Operator diagnostics", "",
                 "Profiler ranges include expert GEMMs within dispatch. CPU self-time is instrumented host activity, not additive model latency. "
                 "Live-minus-cached-route timing is a diagnostic only; cached routing cannot serve new requests. Device timings and CUDA-runtime synchronization counts are unavailable where CUDA events were not observed. "
                 "CPU scalar/nonzero counts remain observable; their host duration can include waiting for preceding GPU computation, so it is not a pure dispatch penalty.", "",
                 table(["Model", "Backend", "Batch", "Live minus route replay ms", "Router CPU self ms/forward", "Dispatch + GEMM CPU self ms/forward", "Dispatch sync calls/forward", "CPU scalar reads/forward", "CPU nonzero calls/forward", "Individual mm within grouped/forward"], rows), ""]
    graphs_path = out / "inference_graphs" / "summary.json"
    graphs = read(graphs_path) if graphs_path.exists() else None
    if graphs is not None:
        rows, flat = [], []
        for item in graphs["aggregate"]:
            reserved = max(r["timing"]["peak_reserved_bytes"] for r in graphs["rows"]
                           if r["case_id"] == item["case_id"] and r["batch_size"] == item["batch_size"])
            flat.append({key: value for key, value in item.items() if not isinstance(value, (dict, list))})
            flat[-1]["peak_reserved_bytes"] = reserved
            rows.append([item["case_id"], item["batch_size"], f'{item["p50_ms_mean"]:.3f}',
                         f'{item["p95_ms_mean"]:.3f}', f'{item["p99_ms_mean"]:.3f}',
                         f'{item["throughput_texts_per_second_mean"]:.1f}',
                         f'{item["peak_allocated_bytes"] / 2**20:.1f}', f'{reserved / 2**20:.1f}'])
        csv_file(destination / "cuda_graphs_aggregate.csv", flat)
        text += ["## Supplemental CUDA Graph baselines", "",
                 "Same checkpoints and live inputs, all compute_all, BF16+SDPA, fixed length 128. "
                 "Input copies into graph buffers are included; graph capture is excluded from steady-state timing. "
                 "Allocated/reserved peaks describe the current benchmark process, including resident inputs, graph pools and library workspace/cache history; they are not isolated model-only minima. "
                 "Per-cell raw records also retain pre-timing allocation, incremental peaks and capture seconds. Capture seconds exclude model loading and side-stream warmup. "
                 "This supplement does not replace the frozen main H2 decision.", "",
                 table(["Case", "Batch", "P50 ms", "P95 ms", "P99 ms", "texts/s", "Peak allocated MiB", "Peak reserved MiB"], rows), ""]
    bulk_path = out / "inference_graphs" / "bulk" / "summary.json"
    if bulk_path.exists():
        bulk = read(bulk_path)
        flat, rows = [], []
        for item in bulk["aggregate"]:
            flat.append({key: val for key, val in item.items() if not isinstance(val, (dict, list))})
            rows.append([item["case_id"], item["batch_size"], f'{item["p50_ms_mean"]:.3f}',
                         f'{item["p95_ms_mean"]:.3f}', f'{item["p99_ms_mean"]:.3f}',
                         f'{item["throughput_texts_per_second_mean"]:.1f}', f'{item["peak_allocated_bytes"] / 2**20:.1f}'])
        csv_file(destination / "bulk_aggregate.csv", flat)
        text += ["## Exploratory larger-batch probe", "",
                 "Three rounds of 64 timed calls at batch 64/128; same checkpoints, validation inputs, compute_all and BF16+SDPA. "
                 "Dense/Narrow use qualified CUDA Graph replay; MoE uses its live selected backend. This is outside the primary H2 gate. "
                 "Tail quantiles from this small probe do not establish stable service tail latency.", "",
                 table(["Case", "Batch", "P50 ms", "P95 ms", "P99 ms", "texts/s", "Peak allocated MiB"], rows), ""]
    environment = inference_environment(out)
    (destination / "inference_environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    csv_file(destination / "inference_environment.csv", environment["rows"])
    if environment["rows"]:
        text += ["## Continuous GPU environment checks", "", environment["scope"], "",
                 "The earlier interrupted confirmation is excluded; its raw measurements and charged time remain archived.", "",
                 table(["Completed phase", "Samples", "Max device MiB", "Mean utilization %", "Max temperature C", "Confirmation samples >1500 MiB"],
                       [[r["phase"], r["samples"], r["sampled_device_memory_max_mib"],
                         f'{r["mean_device_utilization_pct"]:.1f}', r["sampled_temperature_max_c"],
                         r["confirmation_samples_above_1500_mib"]] for r in environment["rows"]]), ""]
    text += ["## Scope", "", "- One device and training seed; repeated timing rounds measure local stability.",
             "- Latency tables average each round's percentile; they are not pooled percentiles. Raw per-call CSV files and all per-round values are retained. Throughput is timed separately.",
             "- GPU-resident inputs and synchronized model wall time; tokenization, transfer and service queues are excluded.",
             "- Padding policies are separate cases. Their gains must not be attributed to MoE routing.",
             "- FLOPs use MAC=2 and executed matrix shapes, including BMM dummy rows. Elementwise and dispatch costs are excluded from FLOPs but included in latency.",
             "- Backend screening diagnostics may contain ineligible implementations; only eligible selected cases can support H2.", ""]
    if plots:
        plot_curves(destination, training, epochs, expert)
        text += ["![Training and validation curves](training_curves.png)", ""]
        if (bench / "confirmation_summary.json").exists():
            plot_inference(destination, read(bench / "confirmation_summary.json"), graphs)
            text += ["![Inference latency; dots show separate timing rounds](inference_latency.png)", ""]
    (destination / "results.md").write_text("\n".join(text), encoding="utf-8")
    compact_evidence(out, destination, resources)
    return destination / "results.md"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    print(report(args.run.resolve(), args.destination.resolve(), args.plots))


if __name__ == "__main__":
    main()
