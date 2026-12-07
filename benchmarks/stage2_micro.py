"""Bounded GPU microbenchmarks using real E2 weights and explicit E4 shape probes."""
import argparse
import gc
import json
import time
import traceback
import numpy as np
import torch
from benchmarks.stage2_common import (OUT, setup, model_for, run_identity, budget, validation)
from benchmarks.moe_protocol import write_json
from benchmarks.moe_inference_dispatch import dispatch as old_dispatch, install_inference_dispatch
from benchmarks.stage2_moe_kernels import dispatch_top1, make_plan, executed_ffn_flops


@torch.inference_mode()
def measure(fn, calls, warmup=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    wall = []
    for _ in range(calls):
        t = time.perf_counter(); fn(); torch.cuda.synchronize()
        wall.append((time.perf_counter()-t)*1000)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls): fn()
    end.record(); end.synchronize()
    return {"wall_p50_ms": float(np.percentile(wall, 50)),
            "wall_p95_ms": float(np.percentile(wall, 95)),
            "wall_p99_ms": float(np.percentile(wall, 99)),
            "stream_ms_per_call": start.elapsed_time(end)/calls, "calls": calls}


@torch.inference_mode()
def tune(folder, clock):
    setup(); install_inference_dispatch()
    model = model_for("A", torch.bfloat16, "cuda"); model.set_backend("packed_top1")
    data = validation(); f = model.bert.encoder.layer[6].ffn
    rows=[]
    for batch in (8,32):
        captured={}
        model(data["input_ids"][:batch].cuda(), data["attention_mask"][:batch].cuda(),
              captures={6:lambda f,x,v:captured.update(x=x.clone())})
        x=captured["x"]; route,gates,_=f.route(x)
        for experts in (2,4):
            if experts==2:
                w1,b1,w2,ids=f.w1,f.b1,f.w2,route
            else:
                w1=f.w1.reshape(4,768,768).contiguous(); b1=f.b1.reshape(4,768).contiguous()
                w2=f.w2.reshape(2,768,2,768).permute(0,2,1,3).reshape(4,768,768).contiguous()
                ids=route*2+(torch.arange(len(x),device=x.device)[:,None]%2)
            ref=old_dispatch(x,ids,gates,w1,b1,w2,"loop")
            tiles=[(16,64,32),(32,64,32),(32,128,32),(32,128,64),(64,64,32),(64,128,32)]
            np.random.default_rng(20261207+batch+experts).shuffle(tiles)
            for bm,bn,bk in tiles:
                fn=lambda:dispatch_top1(x,ids,gates,w1,b1,w2,block_m=bm,block_n=bn,block_k=bk)
                actual=fn(); torch.cuda.synchronize()
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):fn()
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):out=fn()
                row={"batch":batch,"experts":experts,"tile":[bm,bn,bk],
                     "max_error":float((actual.float()-ref.float()).abs().max()),
                     "bitwise_equal":bool(torch.equal(actual,ref)),
                     "eager":measure(fn,60),"graph":measure(graph.replay,60)}
                rows.append(row);write_json(folder/"summary.json",rows)
                print(json.dumps(row),flush=True); del graph;clock.tick()
    write_json(OUT/"moe_micro_tune_latest.json",{"folder":str(folder),"rows":rows})


@torch.inference_mode()
def components(folder, clock):
    setup(); install_inference_dispatch()
    model=model_for("A",torch.bfloat16,"cuda");model.set_backend("packed_top1")
    data=validation();f=model.bert.encoder.layer[6].ffn
    tile=json.loads((OUT/"moe_selected_tile.json").read_text())["tile"]
    rows=[]
    for batch in (1,8,32):
        captured={}
        model(data["input_ids"][:batch].cuda(),data["attention_mask"][:batch].cuda(),
              captures={6:lambda f,x,v:captured.update(x=x.clone())})
        x=captured["x"];ids,gates,_=f.route(x)
        functions={"router":lambda:f.route(x),
            "packing":lambda:make_plan(ids,2,block_m=tile[0]),
            "packing_and_expert_ffn":lambda:dispatch_top1(x,ids,gates,f.w1,f.b1,f.w2,
                 block_m=tile[0],block_n=tile[1],block_k=tile[2])}
        row={"batch":batch,"tokens":len(x),"tile":tile}
        for name,fn in functions.items():
            eager=measure(fn,100)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):fn()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):output=fn()
            row[name]={"eager":eager,"graph":measure(graph.replay,100)}
            del graph,output
        rows.append(row);write_json(folder/"measurements.json",rows);clock.tick()
    result={"folder":str(folder),"rows":rows,"scope":"Real layer 7; isolated components are not additive. CUDA event spans include host launch gaps. Full-model timing uses live routing separately."}
    write_json(folder/"summary.json",result);write_json(OUT/"moe_components_latest.json",result)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("probe", "matrix", "tune", "components"), default="probe")
    args = p.parse_args()
    folder = run_identity("moe_micro_"+args.phase, vars(args))
    with budget("moe_micro_"+args.phase) as clock:
        if args.phase=="components":
            components(folder,clock)
            return
        if args.phase=="tune":
            tune(folder,clock)
            return
        records = []
        try:
            setup()
            install_inference_dispatch()
            model = model_for("A", torch.bfloat16, "cuda")
            model.set_backend("packed_top1")
            data = validation()
            f = model.bert.encoder.layer[6].ffn
            weights = (f.w1.detach(), f.b1.detach(), f.w2.detach())
            captures = {}
            def capture(ffn, x, valid): captures["x"] = x.clone()
            batches = (1,) if args.phase == "probe" else (1, 8, 32)
            for batch in batches:
                ids = data["input_ids"][:batch].cuda()
                mask = data["attention_mask"][:batch].cuda()
                model(ids, mask, captures={6: capture})
                x = captures.pop("x")
                route_ids, gates, _ = f.route(x)
                for experts in ((2,) if args.phase == "probe" else (2, 4)):
                    if experts == 2:
                        w1, b1, w2 = weights
                        rr, gg = route_ids, gates
                    else:
                        # Shape/dispatch experiment only. Not trained E4 weights/quality.
                        w1 = weights[0].reshape(4, 768, 768).contiguous()
                        b1 = weights[1].reshape(4, 768).contiguous()
                        w2 = weights[2].reshape(2, 768, 2, 768).permute(0, 2, 1, 3).reshape(4, 768, 768).contiguous()
                        rr = route_ids*2 + (torch.arange(len(x), device=x.device)[:, None] % 2)
                        gg = gates
                    patterns = ("real_or_split",) if args.phase == "probe" else ("real_or_split", "single_expert")
                    for pattern in patterns:
                        routing = rr if pattern == "real_or_split" else torch.zeros_like(rr)
                        reference = old_dispatch(x, routing, gg, w1, b1, w2, "loop")
                        start = time.perf_counter()
                        actual, plan = dispatch_top1(x, routing, gg, w1, b1, w2, return_plan=True)
                        torch.cuda.synchronize()
                        compile_sec = time.perf_counter()-start
                        abs_error = (actual.float()-reference.float()).abs()
                        result = {"batch": batch, "tokens": len(x), "experts": experts,
                            "pattern": pattern, "e4_scope": "shape feasibility only; not a trained model" if experts==4 else None,
                            "max_abs_error": float(abs_error.max()), "rms_error": float(abs_error.square().mean().sqrt()),
                            "bitwise_equal": bool(torch.equal(actual, reference)),
                            "finite": bool(torch.isfinite(actual).all()),
                            "within_tolerance": bool(torch.allclose(actual, reference, atol=.05, rtol=.02)),
                            "first_call_seconds": compile_sec,
                            "counts": plan.counts.cpu().tolist(),
                            "flops": executed_ffn_flops(plan.counts.cpu(), width=w1.shape[1])}
                        if not result["finite"] or not result["within_tolerance"]:
                            records.append(result)
                            write_json(folder/"summary.json", records)
                            raise RuntimeError("Triton FFN numerical contract failed")
                        calls = 30 if args.phase == "probe" else 100
                        for backend in (("loop", "triton") if experts==4 else ("loop", "packed_top1", "triton")):
                            fn = ((lambda: dispatch_top1(x, routing, gg, w1, b1, w2)) if backend=="triton"
                                  else (lambda b=backend: old_dispatch(x, routing, gg, w1, b1, w2, b)))
                            result[backend] = measure(fn, calls)
                        # A captured dispatch still consumes new live GPU IDs/gates each replay.
                        static_ids, static_gates = routing.clone(), gg.clone()
                        fn = lambda: dispatch_top1(x, static_ids, static_gates, w1, b1, w2)
                        stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(3): fn()
                        torch.cuda.current_stream().wait_stream(stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph): graph_output = fn()
                        def replay():
                            static_ids.copy_(routing); static_gates.copy_(gg); graph.replay()
                            return graph_output
                        torch.testing.assert_close(replay(), actual, atol=0, rtol=0)
                        result["triton_graph"] = measure(replay, calls)
                        result["align_only"] = measure(lambda: make_plan(routing, experts), calls)
                        records.append(result)
                        print(json.dumps(result), flush=True)
                        write_json(folder/"summary.json", records)
                        del graph
                        clock.tick()
                del x, ids, mask
            write_json(OUT/("moe_micro_"+args.phase+"_latest.json"), {"folder": str(folder), "records": records})
        except Exception as exc:
            write_json(folder/"failure.json", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
