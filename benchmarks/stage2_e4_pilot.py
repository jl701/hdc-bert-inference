"""Bounded E4T1/N768 pilot reusing D0 assets and unchanged training code.

Run only through the existing Stage 2 GPU entry after its native isolation
verification. This module never generates fresh teacher logits, reads Test for
selection, trains D1 again, or starts a separate GPU budget. The original
train_variant labels A/N1 are retained only inside this experiment's new folder.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.moe_conversion import (balanced_partition, expert_outputs,
    layer_linears, load_variant)
from benchmarks.moe_protocol import (ROOT, autocast, evaluate, file_hash,
    load_data, log, read_json, save_state, seed_all, write_json)
from benchmarks.stage2_common import BASE, OUT, budget, immutable_json, setup
from benchmarks.train_moe import optimizer_for, training_loss, train_variant
from models.fixed_budget_moe import SparseFFN
from models.moe_bert import build_model


PHASE = "stage2_e4_pilot"
DEFAULT_CONFIG = ROOT / "configs/stage2_e4_pilot_20261207.json"


class PilotClock:
    """Cooperative sub-budget over the unchanged cumulative GPU ledger.

Prior attempts count against 600 seconds. Stop new work early to reserve time
for the unchanged trainer's budget-stop checkpoint and the ledger write.
    """
    def __init__(self, clock, maximum, reserve):
        self.clock = clock
        self.previous = sum(j["seconds"] for j in clock.previous["jobs"]
                            if j["phase"] == PHASE)
        self.maximum, self.reserve = maximum, reserve
        self.tick()

    @property
    def elapsed(self):
        return self.previous + time.perf_counter() - self.clock.start

    def tick(self):
        self.clock.tick()
        if self.elapsed >= self.maximum - self.reserve:
            raise RuntimeError("E4 preparation + paired pilot sub-budget reached; "
                               "preserve checkpoints and do not restart the 600-second allowance")


def _copy_identical(source, target):
    digest = file_hash(source)
    if target.exists():
        if file_hash(target) != digest:
            raise RuntimeError("Existing asset differs; preserve and inspect: " + str(target))
    else:
        shutil.copy2(source, target)
    return digest


def _configuration(config_path):
    spec = read_json(config_path)
    base_cfg, base, source = setup()  # Verifies the original immutable manifest.
    if (ROOT / spec["original_config"]).resolve() != ROOT / "configs/moe_agnews_20261205.json":
        raise ValueError("This pilot only reuses the verified original configuration")
    if (ROOT / spec["cache_root"]).resolve() != base:
        raise ValueError("Calibration and teacher must come from the verified original run")
    if (ROOT / spec["budget_ledger"]).resolve() != BASE / "gpu_budget.json":
        raise ValueError("The original cumulative GPU ledger is mandatory")
    out = (ROOT / spec["output_root"]).resolve()
    if not out.is_relative_to(OUT) or out == OUT:
        raise ValueError("Pilot assets must use a separate Stage 2 output directory")
    if (spec["experts"], spec["top_k"], spec["narrow_width"]) != (4, 1, 768):
        raise ValueError("This bounded experiment is E4 Top-1 paired with Narrow-768 only")
    if spec["quality_max_drop"] != .01 or not 0 < spec["max_gpu_seconds"] <= 600:
        raise ValueError("Preserve the 1pp quality criterion and at most 600-second allowance")
    if not 0 < spec["checkpoint_reserve_seconds"] < spec["max_gpu_seconds"]:
        raise ValueError("Checkpoint reserve must fit inside the local allowance")
    if spec["internal_to_external"] != {"A": "E4T1", "N1": "N768"}:
        raise ValueError("Unexpected variant mapping")
    if spec["training_order"] != ["N1", "A"]:
        raise ValueError("Preserve the fixed paired training order")
    if spec["pilot_epochs"] != 1 or spec["pilot_size"] != base_cfg["pilot_size"]:
        raise ValueError("The paired pilot must use the original 16000 examples for one epoch")
    if spec["formal_training"] or spec["test_used"]:
        raise ValueError("No formal training or Test selection belongs in this pilot")
    cfg = dict(base_cfg)
    for key in ("experts", "top_k", "narrow_width", "pilot_size", "pilot_epochs",
                "pilot_validation_size", "router_calibration_steps",
                "router_calibration_batch", "clustering_iterations"):
        cfg[key] = spec[key]
    cfg.update(output_root=spec["output_root"], experiment_id=spec["experiment_id"],
               pilot_max_accuracy_drop=.01, final_max_accuracy_drop=.01)
    return spec, cfg, out, base, source


def _inputs(spec, cfg, out, base, source, config_path, clock):
    out.mkdir(parents=True, exist_ok=True)
    # Cache hashes bind the reused activations; no cache content is overwritten.
    artifacts = [base / n for n in ("manifest.json", "indices.json", "conversion.json",
        "prepare_complete.json", "teacher_train_logits.pt", "teacher_validation_logits.pt",
        "dense_baseline_validation.json", "pilot/D1/complete.json", "selected/D1/complete.json")]
    artifacts += [base / "calibration" / f"{axis}_{i}.npy"
                  for i in cfg["layers"] for axis in ("x", "y")]
    hashes = {}
    for path in artifacts:
        hashes[str(path.relative_to(ROOT))] = file_hash(path)
        clock.tick()
    identity = {"spec": spec, "effective_config": cfg,
        "config_sha256": file_hash(config_path), "module_sha256": file_hash(Path(__file__)),
        "original_assets": hashes,
        "source_checkpoint": str(source / "stage1_best.pt"),
        "source_checkpoint_sha256": cfg["source_checkpoint_sha256"],
        "source_data_sha256": cfg["source_data_sha256"],
        "teacher_identity": "D0, not the formally continued D1",
        "training_source_manifest": read_json(base / "manifest.json")["sources"],
        "importance_caveat": "Recomputed from stored FP16 x, not the unavailable original FP32 activation scores",
        "budget_ledger": str(BASE / "gpu_budget.json"), "test_used": False}
    immutable_json(out / "manifest.json", identity)
    for name in ("indices.json", "teacher_train_logits.pt", "teacher_validation_logits.pt",
                 "dense_baseline_validation.json"):
        _copy_identical(base / name, out / name)
    indices = read_json(out / "indices.json")
    if len(indices["pilot_train"]) != cfg["pilot_size"]:
        raise RuntimeError("Cached pilot subset does not match the original paired training size")
    clock.tick()


def _prepare(cfg, out, base, source, clock):
    completed = out / "prepare_complete.json"
    if completed.exists():
        result = read_json(completed)
        for name, expected in result["asset_sha256"].items():
            if file_hash(out / name) != expected:
                raise RuntimeError("Prepared checkpoint/partition changed: " + name)
        return result
    if any((out / n).exists() for n in ("preparation_started.json", "conversion.json",
                                      "prepared_moe.pt", "prepared_narrow.pt")):
        raise RuntimeError("Partial E4 preparation exists; preserve it and inspect before resuming")
    write_json(out / "preparation_started.json", {"teacher": "D0", "local_seconds_at_start": clock.elapsed})
    prior = read_json(base / "conversion.json")
    state = torch.load(source / "stage1_best.pt", map_location="cpu", weights_only=True, mmap=True)
    cache = base / "calibration"
    info = {"partitions": {}, "narrow_indices": {}, "layers": {},
        "teacher_train_compute": "bfloat16", "teacher_validation_compute": "float32",
        "calibration_storage": "float16", "teacher": "original D0",
        "importance_source": "recomputed from FP16 cached x", "test_used": False}
    router_states = {}
    for i in cfg["layers"]:
        seed_all(cfg["seed"] + i)
        started = time.perf_counter()
        xmap = np.load(cache / f"x_{i}.npy", mmap_mode="r")
        ymap = np.load(cache / f"y_{i}.npy", mmap_mode="r")
        count = prior["layers"][str(i)]["calibration_tokens"]
        if xmap.shape != ymap.shape or xmap.shape[1] != 768 or not 0 < count <= len(xmap):
            raise RuntimeError("Invalid calibration cache dimensions/count")
        if xmap.dtype != np.float16 or ymap.dtype != np.float16:
            raise RuntimeError("Unexpected calibration storage dtype")
        up, down = layer_linears(state, i)
        choices = {"random": torch.randperm(up.out_features).reshape(cfg["experts"], -1),
            "balanced": balanced_partition(up.weight, cfg["experts"], cfg["seed"] + i,
                                           cfg["clustering_iterations"])}
        clock.tick()
        errors = {}
        with torch.inference_mode():
            for name, partition in choices.items():
                ffn = SparseFFN(up, down, partition).cuda().eval()
                sse = norm = 0.
                for start in range(0, min(count, 2048), 256):
                    end = min(start + 256, count, 2048)
                    x = torch.from_numpy(np.array(xmap[start:end])).float().cuda()
                    y = torch.from_numpy(np.array(ymap[start:end])).float().cuda() - ffn.b2
                    outputs = expert_outputs(ffn, x)
                    sse += float((outputs - y[:, None]).square().sum(-1).min(-1).values.sum())
                    norm += float(y.square().sum())
                    clock.tick()
                errors[name] = sse / max(norm, 1e-30)
                del ffn, outputs
        chosen = min(errors, key=errors.get)
        partition = choices[chosen]
        info["partitions"][str(i)] = partition.tolist()
        # The old N1536 indices are sorted neuron IDs, not an importance ranking.
        nu, nd = up.cuda(), down.cuda()
        scores = torch.zeros(up.out_features, device="cuda")
        with torch.inference_mode():
            for start in range(0, count, 512):
                x = torch.from_numpy(np.array(xmap[start:min(start + 512, count)])).float().cuda()
                scores += F.gelu(nu(x), approximate="none").abs().sum(0)
                clock.tick()
            importance = scores / count * nd.weight.norm(dim=0)
            idx = importance.topk(cfg["narrow_width"]).indices.sort().values
            info["narrow_indices"][str(i)] = idx.cpu().tolist()
        ffn = SparseFFN(nu, nd, partition).cuda()
        for p in ffn.parameters():
            p.requires_grad_(False)
        for p in ffn.router.parameters():
            p.requires_grad_(True)
        optimizer = torch.optim.AdamW(ffn.router.parameters(), lr=.001, weight_decay=.01)
        rng = np.random.default_rng(cfg["seed"] + i)
        for step in range(cfg["router_calibration_steps"]):
            selected = rng.integers(0, count, cfg["router_calibration_batch"])
            x = torch.from_numpy(np.array(xmap[selected])).float().cuda()
            y = torch.from_numpy(np.array(ymap[selected])).float().cuda() - ffn.b2
            outputs = expert_outputs(ffn, x)
            target = (outputs - y[:, None]).square().sum(-1).argmin(-1)
            z = ffn.router(x)
            probabilities = z.softmax(-1)
            ids = probabilities.argmax(-1)
            prediction = outputs[torch.arange(len(x), device="cuda"), ids] * (
                ffn.experts * probabilities.gather(1, ids[:, None]))
            reconstruction = (prediction - y).square().mean() / y.square().mean().clamp_min(1e-8)
            loss = F.cross_entropy(z, target) + reconstruction
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite router calibration loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            clock.tick()
        dot = denom = target_norm = narrow_dot = narrow_den = 0.
        selected_counts = torch.zeros(ffn.experts, dtype=torch.long)
        with torch.inference_mode():
            for start in range(0, count, 512):
                end = min(start + 512, count)
                x = torch.from_numpy(np.array(xmap[start:end])).float().cuda()
                y = torch.from_numpy(np.array(ymap[start:end])).float().cuda() - ffn.b2
                ids, gates, _ = ffn.route(x)
                outputs = expert_outputs(ffn, x)
                chosen_outputs = outputs[torch.arange(len(x), device="cuda"), ids[:, 0]] * gates
                dot += float((chosen_outputs * y).sum())
                denom += float(chosen_outputs.square().sum())
                target_norm += float(y.square().sum())
                selected_counts += torch.bincount(ids[:, 0].cpu(), minlength=ffn.experts)
                narrow = F.linear(F.gelu(F.linear(x, nu.weight[idx], nu.bias[idx]),
                                        approximate="none"), nd.weight[:, idx])
                narrow_dot += float((narrow * y).sum())
                narrow_den += float(narrow.square().sum())
                clock.tick()
        scale = max(.25, min(float(ffn.experts), dot / max(denom, 1e-30)))
        narrow_scale = max(.25, min(float(ffn.experts), narrow_dot / max(narrow_den, 1e-30)))
        router_states[str(i)] = {"router": {k: v.detach().cpu() for k, v in ffn.router.state_dict().items()},
                                  "scale": scale}
        info["layers"][str(i)] = {"partition": chosen, "oracle_error_candidates": errors,
            "calibration_tokens": count, "scale": scale, "narrow_scale": narrow_scale,
            "router_load": (selected_counts / count).tolist(),
            "relative_mse_before_scale": (denom - 2 * dot + target_norm) / max(target_norm, 1e-30),
            "relative_mse_after_scale": (scale * scale * denom - 2 * scale * dot + target_norm) / max(target_norm, 1e-30),
            "preparation_seconds": time.perf_counter() - started}
        log(out, "e4_calibrated_layer", layer=i + 1, **info["layers"][str(i)])
        del ffn, optimizer, up, down, nu, nd, outputs, x, y, scores, importance, idx
        del loss, prediction, z, probabilities, chosen_outputs, narrow, xmap, ymap
        gc.collect()
        torch.cuda.empty_cache()
    del state
    gc.collect()
    write_json(out / "conversion.json", info)
    clock.tick()
    model = build_model(cfg["model_path"], source / "stage1_best.pt", "moe", info,
                        cfg["top_k"], cfg["attention"], cfg["layers"]).cuda().eval()
    data = load_data(source)
    validation_logits = torch.load(out / "teacher_validation_logits.pt", map_location="cpu", weights_only=True)
    for i in cfg["layers"]:
        model.bert.encoder.layer[i].ffn.all_experts = True
    with torch.inference_mode():
        actual = model(data["validation"]["input_ids"][:32].cuda(),
                       data["validation"]["attention_mask"][:32].cuda()).cpu()
    torch.testing.assert_close(actual, validation_logits[:32], atol=2e-4, rtol=1e-4)
    check = {"samples": 32, "max_abs_logit_error": float((actual - validation_logits[:32]).abs().max()),
             "predictions_equal": bool(torch.equal(actual.argmax(-1), validation_logits[:32].argmax(-1)))}
    if not check["predictions_equal"]:
        raise RuntimeError("E4 all-expert reconstruction changed predictions")
    for i in cfg["layers"]:
        ffn = model.bert.encoder.layer[i].ffn
        ffn.all_experts = False
        ffn.router.load_state_dict(router_states[str(i)]["router"])
        ffn.scale.fill_(router_states[str(i)]["scale"])
    save_state(model, out / "prepared_moe.pt")
    subset = read_json(out / "indices.json")["pilot_validation"]
    before, _ = evaluate(model, data["validation"], indices=subset, budget=clock)
    moe_parameters = sum(p.numel() for p in model.parameters())
    del model, ffn
    gc.collect()
    torch.cuda.empty_cache()
    model = build_model(cfg["model_path"], source / "stage1_best.pt", "narrow", info,
                        attention=cfg["attention"], layers=cfg["layers"])
    with torch.no_grad():
        for i in cfg["layers"]:
            model.bert.encoder.layer[i].ffn.down.weight.mul_(info["layers"][str(i)]["narrow_scale"])
    save_state(model, out / "prepared_narrow.pt")
    result = {"all_expert_real_checkpoint_check": check, "router_only_pilot_validation": before,
        "moe_total_parameters": moe_parameters,
        "narrow_total_parameters": sum(p.numel() for p in model.parameters()),
        "asset_sha256": {n: file_hash(out / n) for n in ("conversion.json", "prepared_moe.pt", "prepared_narrow.pt")},
        "teacher": "D0", "cached_teacher_recomputed": False, "test_used": False}
    write_json(completed, result)
    log(out, "e4_prepare_complete", **result)
    del model, data
    gc.collect()
    clock.tick()
    return result


def _smoke(spec, cfg, out, source, clock):
    path = out / "smoke_complete.json"
    if path.exists():
        return read_json(path)
    data = load_data(source)
    teacher = torch.load(out / "teacher_train_logits.pt", map_location="cpu", weights_only=True, mmap=True)
    pilot = read_json(out / "indices.json")["pilot_train"]
    records = {}
    for variant in spec["training_order"]:
        seed_all(cfg["seed"])
        model = load_variant(cfg, out, source, variant).cuda()
        model.configure_training()
        optimizer, scheduler = optimizer_for(model, cfg, 20)
        torch.cuda.reset_peak_memory_stats()
        seconds = []
        router_gradient = None
        for step in range(spec["smoke_steps"]):
            idx = pilot[step * cfg["train_batch_size"]:(step + 1) * cfg["train_batch_size"]]
            batch = {k: data["train"][k][idx].cuda() for k in ("input_ids", "attention_mask", "labels")}
            torch.cuda.synchronize()
            started = time.perf_counter()
            with autocast():
                logits, balance, _ = model(batch["input_ids"], batch["attention_mask"], auxiliary=True)
                loss, _, _ = training_loss(logits, batch["labels"], teacher[idx].cuda(), balance, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg["gradient_clip"])
            if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(gradient)):
                raise RuntimeError("Nonfinite new-architecture smoke loss/gradient")
            if variant == "A" and step == 0:
                router_gradient = [float(model.bert.encoder.layer[i].ffn.router.weight.grad.abs().sum())
                                   for i in cfg["layers"]]
                if not all(v > 0 for v in router_gradient):
                    raise RuntimeError("An E4 router received no training gradient")
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - started)
            clock.tick()
        records[spec["internal_to_external"][variant]] = {
            "internal_variant": variant, "steps": spec["smoke_steps"],
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "seconds_per_step": seconds, "router_gradient_l1_per_layer": router_gradient,
            "smoke_updated_weights_discarded": True, "training_backend": "loop"}
        log(out, "e4_resource_smoke", **records[spec["internal_to_external"][variant]])
        del model, optimizer, scheduler, logits, loss, balance
        gc.collect()
        torch.cuda.empty_cache()
    write_json(path, records)
    return records


def _summary(spec, out, base, results, resources, prepared, clock):
    paired = read_json(base / "pilot/D1/complete.json")
    formal = read_json(base / "selected/D1/complete.json")
    d0 = read_json(base / "dense_baseline_validation.json")
    references = {"D0_teacher": d0, "D1_matched_500_update_pilot": paired["best_validation"],
                  "D1_formal_different_training_budget": formal["best_validation"]}
    quality = {}
    for variant, result in results.items():
        accuracy = result["best_validation"]["accuracy"]
        quality[variant] = {"collapse": result["collapse"],
            "accuracy_difference_pp": {name: 100 * (accuracy - metric["accuracy"])
                                       for name, metric in references.items()},
            "passes_matched_pilot_1pp": not result["collapse"] and accuracy >=
                paired["best_validation"]["accuracy"] - spec["quality_max_drop"],
            "passes_formal_D1_1pp_descriptive": not result["collapse"] and accuracy >=
                formal["best_validation"]["accuracy"] - spec["quality_max_drop"]}
    windows = []
    for line in (out / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("event") == "training_progress" and row.get("variant") == "A" and "expert_load" in row:
            windows.append(row["expert_load"])
    result = {"experiment_id": spec["experiment_id"], "results": results, "quality": quality,
        "references": references, "quality_max_drop": .01,
        "selection": "Full original validation only; training-update-matched D1 pilot is the primary comparator",
        "teacher": "Original D0; the formal D1 is an evaluation reference, not a new teacher",
        "prepare": prepared, "training_resources": resources,
        "E4_training_expert_load": {"last_window": windows[-1] if windows else None,
            "minimum_window_fraction": min(v for w in windows for layer in w for v in layer) if windows else None},
        "local_job_seconds_so_far_including_prior_attempts": clock.elapsed,
        "cumulative_budget_ledger": str(BASE / "gpu_budget.json"),
        "formal_training_authorized_by_this_result": False, "test_used": False}
    write_json(out / "pilot_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    # The real native-isolation check is performed by stage2_entry. budget()
    # requires its receipt, and uses the existing job lock and cumulative ledger.
    with budget("e4_pilot") as outer:
        spec, cfg, out, base, source = _configuration(args.config)
        clock = PilotClock(outer, spec["max_gpu_seconds"], spec["checkpoint_reserve_seconds"])
        try:
            _inputs(spec, cfg, out, base, source, args.config, clock)
            if (out / "pilot_summary.json").exists():
                print(json.dumps(read_json(out / "pilot_summary.json"), ensure_ascii=True))
                return
            prepared = _prepare(cfg, out, base, source, clock)
            smoke = _smoke(spec, cfg, out, source, clock)
            results, resources = {}, {}
            for variant in spec["training_order"]:
                clock.tick()
                external = spec["internal_to_external"][variant]
                resource_path = out / (external + "_resource.json")
                complete_path = out / "pilot" / variant / "complete.json"
                if resource_path.exists() and complete_path.exists():
                    result = read_json(complete_path)
                    prior_resource = read_json(resource_path)
                    if file_hash(Path(result["checkpoint"])) != prior_resource["checkpoint_sha256"]:
                        raise RuntimeError("Completed pilot checkpoint changed: " + external)
                    results[external] = dict(result, external_variant=external)
                    resources[external] = prior_resource
                    continue
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                result = train_variant(cfg, out, source, variant, "pilot", clock)
                results[external] = dict(result, external_variant=external)
                resources[external] = {"invocation_seconds": time.perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "checkpoint_sha256": file_hash(Path(result["checkpoint"])),
                    "smoke": smoke[external]}
                immutable_json(resource_path, resources[external])
            report = _summary(spec, out, base, results, resources, prepared, clock)
            log(out, "e4_paired_pilot_complete", quality=report["quality"],
                local_seconds=clock.elapsed, test_used=False)
        except Exception as exc:
            if out.is_dir():
                # Keep every failed invocation distinct; never erase partial assets.
                stamp = time.time_ns()
                write_json(out / f"failure_{stamp}.json", {"error": str(exc),
                    "traceback": traceback.format_exc(), "local_seconds": clock.elapsed,
                    "test_used": False, "retry_policy": "Inspect preserved assets; allowance is cumulative"})
            raise


if __name__ == "__main__":
    main()
