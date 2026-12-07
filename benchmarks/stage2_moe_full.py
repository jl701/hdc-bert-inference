"""Strict live-route qualification for GPU-only dispatch and whole-model graphs."""
import argparse
import gc
import json
import time
import torch
from benchmarks.stage2_common import OUT, BASE, model_for, setup, run_identity, budget, validation
from benchmarks.moe_protocol import write_json, stratified, classification_metrics
from benchmarks.measure_moe import check_backends, input_groups
from benchmarks.moe_flops import executed_matmul_flops, parameter_report
from benchmarks.stage2_moe_kernels import install_triton_dispatch, executed_ffn_flops


class LiveGraph:
    @torch.inference_mode()
    def __init__(self, model, ids, mask):
        self.model = model
        self.ids, self.mask = ids.clone(), mask.clone()
        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3): model(self.ids, self.mask)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(self.graph): self.output = model(self.ids, self.mask)
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter()-start

    @torch.inference_mode()
    def __call__(self, ids, mask):
        if ids.shape != self.ids.shape: raise ValueError("Shape changed")
        self.ids.copy_(ids); self.mask.copy_(mask); self.graph.replay()
        return self.output


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(); p.add_argument("--phase", choices=("quality", "benchmark"), default="quality")
    p.add_argument("--tile", nargs=3, type=int, default=[16,64,32])
    args = p.parse_args()
    folder = run_identity("moe_full_"+args.phase, vars(args))
    with budget("moe_full_"+args.phase) as clock:
        setup(); install_triton_dispatch(args.tile)
        data = validation()
        indices = stratified(data["labels"], 1024, 4042)
        model = model_for("A", torch.bfloat16, "cuda")
        model.set_backend("triton_top1")
        if args.phase=="benchmark":
            chosen=stratified(data["labels"],256,20261207)
            checks=[]
            for batch in (1,8,32):
                checks.append(check_backends(model,data,chosen,batch,budget=clock))
                write_json(folder/"checks.json",checks)
            report={"folder":str(folder),"route_checks":checks,"validation_indices":chosen,
                "tile":args.tile,"matches_engine_timing_inputs":True,"test_used":False}
            write_json(folder/"summary.json",report)
            write_json(OUT/"moe_benchmark_route_latest.json",report)
            return
        result = {"parameters": parameter_report(model), "route_checks": [], "graph_checks": [],
                  "flops": [], "selection_split": "validation", "eligible": True, "tile": args.tile}
        for batch in (32, 1, 8):
            chosen = list(range(6000)) if batch==32 else indices[:128]
            check = check_backends(model, data, chosen, batch, budget=clock)
            result["route_checks"].append(check)
            result["eligible"] &= bool(check["same_semantics_eligible"])
            print(json.dumps({"event": "strict_moe_route_check", **check}), flush=True)
            write_json(folder/"quality.json", result)
        # Preserve failed route results; graph execution can still be assessed as
        # a diagnostic but cannot become a same-routing acceleration claim.
        for batch in (32, 1, 8):
            chosen = list(range(6000)) if batch==32 else indices[:128]
            graph = None; exact = True; maxerr = 0.; predictions = 0; values=[]
            for ids, mask, _ in input_groups(data, chosen, batch):
                if graph is None or graph.ids.shape != ids.shape:
                    del graph
                    graph = LiveGraph(model, ids, mask)
                reference = model(ids, mask)
                actual = graph(ids, mask)
                exact &= bool(torch.equal(actual, reference))
                maxerr = max(maxerr, float((actual.float()-reference.float()).abs().max()))
                predictions += int((actual.argmax(-1)!=reference.argmax(-1)).sum())
                if batch==32: values.append(actual.float().cpu())
                clock.tick()
            row = {"batch": batch, "samples": len(chosen), "bitwise_equal_to_eager": exact,
                   "max_error": maxerr, "prediction_disagreements": predictions}
            result["graph_checks"].append(row); result["eligible"] &= exact and predictions==0
            if batch==32:
                logits = torch.cat(values)
                result["validation"] = classification_metrics(logits, data["labels"])
                torch.save(logits, folder/"validation_logits.pt")
            print(json.dumps({"event": "moe_live_graph", **row}), flush=True)
            del graph
            total, logical, pads, texts = 0, 0, 0, 0
            loads=[]
            for ids, mask, _ in input_groups(data, indices, batch):
                _, _, records = model(ids, mask, collect_routes=True)
                base = executed_matmul_flops(model, ids, mask, records, "loop")
                extra = 0; counts=[]
                for i, (route_ids, gates, valid) in records.items():
                    count = torch.bincount(route_ids[:,0].cpu(), minlength=2)
                    stats = executed_ffn_flops(count, block_m=args.tile[0])
                    extra += stats["expert_padding_flops"]; counts.append(count.tolist())
                logical += base["total"]; total += base["total"]+extra; pads += extra; texts += len(ids)
                loads.append(counts); clock.tick()
            result["flops"].append({"batch": batch, "texts": texts,
                "logical_matmul_flops_per_text": logical/texts, "executed_matmul_flops_per_text": total/texts,
                "expert_tile_padding_flops_per_text": pads/texts, "all_token_expert_counts": loads})
            write_json(folder/"quality.json", result)
        write_json(folder/"summary.json", result)
        write_json(OUT/"moe_full_quality_latest.json", {"folder": str(folder), **result})


if __name__ == "__main__": main()
