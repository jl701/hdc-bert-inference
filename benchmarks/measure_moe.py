"""Paired validation-only deployment-backend screening and confirmation."""
import argparse
import csv
import gc
import platform
import sys
import ctypes
from pathlib import Path
import time
import numpy as np
import torch
from benchmarks.moe_protocol import (context,load_data,read_json,write_json,log,
    GpuBudget,file_hash,stratified,classification_metrics,ROOT)
from benchmarks.moe_conversion import load_variant
from benchmarks.moe_flops import executed_matmul_flops,parameter_report
from benchmarks.measure_latency import telemetry
from benchmarks.profile_moe import backend_evidence, run_diagnostics
from benchmarks.moe_inference_dispatch import install_inference_dispatch


def case_name(case):
    return "_".join(str(case[k]) for k in ["variant","backend","precision","attention","pad_policy","trim"])


def load_case(cfg,out,source,case):
    install_inference_dispatch()
    checkpoint=None if case["variant"]=="D0" else out/"selected"/case["variant"]/"best.pt"
    model=load_variant(cfg,out,source,case["variant"],checkpoint,case["attention"])
    model.pad_policy=case["pad_policy"];model.set_backend(case["backend"])
    dtype=torch.bfloat16 if case["precision"]=="bfloat16" else torch.float32
    model.cuda().inference_dtype(dtype).eval()
    return model


def input_groups(data,indices,batch_size,trim=False):
    batches=[]
    for start in range(0,len(indices),batch_size):
        idx=indices[start:start+batch_size]
        ids=data["input_ids"][idx];mask=data["attention_mask"][idx]
        if trim:
            length=int(mask.sum(1).max());ids=ids[:,:length];mask=mask[:,:length]
        batches.append((ids.cuda(),mask.cuda(),idx))
    return batches


@torch.inference_mode()
def check_backends(model,data,indices,batch_size,trim=False,budget=None):
    if model.kind!="moe":return {"applicable":False}
    original=model.bert.encoder.layer[model.changed_layers[0]].ffn.backend
    atol,rtol=(.05,.02) if next(model.parameters()).dtype==torch.bfloat16 else (2e-4,1e-4)
    result={"applicable":True,"batch_size":batch_size,"samples":len(indices),"atol":atol,"rtol":rtol,
        "replay_max_abs_error":0.,"live_max_abs_error":0.,"replay_prediction_disagreements":0,
        "live_prediction_disagreements":0,"route_disagreements":0,"route_assignments":0,
        "replay_within_tolerance":True}
    squared=0.;entries=0
    for ids,mask,_ in input_groups(data,indices,batch_size,trim):
        model.set_backend("loop");ref,_,records=model(ids,mask,collect_routes=True)
        routes={i:(v[0],v[1]) for i,v in records.items()}
        model.set_backend(original);replay=model(ids,mask,routes=routes)
        live,_,actual=model(ids,mask,collect_routes=True)
        error=(replay.float()-ref.float()).abs();live_error=(live.float()-ref.float()).abs()
        result["replay_max_abs_error"]=max(result["replay_max_abs_error"],float(error.max()))
        result["live_max_abs_error"]=max(result["live_max_abs_error"],float(live_error.max()))
        result["replay_prediction_disagreements"]+=int((replay.argmax(-1)!=ref.argmax(-1)).sum())
        result["live_prediction_disagreements"]+=int((live.argmax(-1)!=ref.argmax(-1)).sum())
        result["route_disagreements"]+=sum(int((records[i][0]!=actual[i][0]).sum()) for i in records)
        result["route_assignments"]+=sum(records[i][0].numel() for i in records)
        result["replay_within_tolerance"] &= bool(torch.allclose(replay,ref,atol=atol,rtol=rtol))
        squared+=float(error.square().sum());entries+=error.numel()
        if budget is not None:budget.tick()
    result["replay_rmse"]=(squared/entries)**.5
    result["same_semantics_eligible"]=result["replay_within_tolerance"] and not (
        result["replay_prediction_disagreements"] or result["live_prediction_disagreements"]
        or result["route_disagreements"])
    return result


@torch.inference_mode()
def time_case(model,groups,calls,warmup,budget):
    for j in range(warmup):model(groups[j%len(groups)][0],groups[j%len(groups)][1])
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();baseline=torch.cuda.memory_allocated()
    values=[]
    for j in range(calls):
        ids,mask,_=groups[j%len(groups)]
        torch.cuda.synchronize();start=time.perf_counter()
        model(ids,mask);torch.cuda.synchronize()
        values.append((time.perf_counter()-start)*1000)
        budget.tick()
    torch.cuda.synchronize();start=time.perf_counter();texts=0
    for j in range(max(64,len(groups))):
        ids,mask,_=groups[j%len(groups)];model(ids,mask);texts+=len(ids)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    q=np.quantile(values,[.5,.95,.99])
    return {"p50_ms":float(q[0]),"p95_ms":float(q[1]),"p99_ms":float(q[2]),
        "mean_ms":float(np.mean(values)),"calls":calls,"throughput_texts_per_second":texts/elapsed,
        "throughput_texts":texts,"throughput_seconds":elapsed,
        "peak_allocated_bytes":peak,"peak_reserved_bytes":reserved,
        "allocated_before_timing_bytes":baseline,"incremental_peak_bytes":peak-baseline},values


@torch.inference_mode()
def count_case(model,groups,backend):
    total=0;texts=0;layer_counts={}
    for ids,mask,_ in groups:
        _,_,records=model(ids,mask,collect_routes=True)
        cost=executed_matmul_flops(model,ids,mask,records,backend)
        total+=cost["total"];texts+=len(ids)
        for row in cost["layers"]:
            if row.get("valid_assignment_counts") is None:continue
            counts=layer_counts.setdefault(str(row["layer"]),{"valid":np.zeros(len(row["valid_assignment_counts"]),dtype=np.int64),
                "all":np.zeros(len(row["executed_assignment_counts"]),dtype=np.int64),"executed_rows":0,"ideal_rows":0})
            counts["valid"]+=row["valid_assignment_counts"];counts["all"]+=row["executed_assignment_counts"]
            counts["executed_rows"]+=row["executed_expert_token_rows"];counts["ideal_rows"]+=row["ideal_assignment_rows"]
    for row in layer_counts.values():
        valid=row["valid"];row["valid_fraction"]=(valid/max(1,valid.sum())).tolist()
        row["valid_cv"]=float(valid.std()/max(1e-12,valid.mean()))
        row["valid_max_over_mean"]=float(valid.max()/max(1e-12,valid.mean()))
        row["packing_efficiency"]=row["ideal_rows"]/max(1,row["executed_rows"])
        row["valid"]=valid.tolist();row["all"]=row["all"].tolist()
    return {"matmul_flops_per_text":total/texts,"texts":texts,"expert_utilisation":layer_counts}


def aggregate(rows):
    buckets={}
    for row in rows:
        key=(row["case_id"],row["batch_size"]);buckets.setdefault(key,[]).append(row)
    result=[]
    for (name,batch),group in buckets.items():
        record={"case_id":name,"batch_size":batch,"case":group[0]["case"],"repeats":len(group),
            "matmul_flops_per_text":group[0]["compute"]["matmul_flops_per_text"]}
        for key in ["p50_ms","p95_ms","p99_ms","throughput_texts_per_second"]:
            values=[r["timing"][key] for r in group]
            record[key+"_mean"]=float(np.mean(values));record[key+"_by_repeat"]=values
        record["peak_allocated_bytes"]=max(r["timing"]["peak_allocated_bytes"] for r in group)
        result.append(record)
    return result


def make_case(variant,backend="loop",pad="compute_all",precision="bfloat16",attention="sdpa",trim=False):
    return {"variant":variant,"backend":backend,"precision":precision,"attention":attention,
            "pad_policy":pad,"trim":trim}


def screening_cases():
    return [make_case(v,b,p) for p in ["compute_all","valid_only"]
            for v,b in [("D1","loop"),("N1","loop"),("A","loop"),("A","packed_loop"),("A","packed_top1"),("A","bmm"),("A","grouped")]]


def environment_snapshot():
    import importlib.metadata as metadata
    class Power(ctypes.Structure):
        _fields_=[("ACLineStatus",ctypes.c_ubyte),("BatteryFlag",ctypes.c_ubyte),
            ("BatteryLifePercent",ctypes.c_ubyte),("SystemStatusFlag",ctypes.c_ubyte),
            ("BatteryLifeTime",ctypes.c_ulong),("BatteryFullLifeTime",ctypes.c_ulong)]
    power=Power();ok=ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) if sys.platform=="win32" else False
    return {"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,
        "cuda_build":torch.version.cuda,"gpu":torch.cuda.get_device_name(),
        "compute_capability":list(torch.cuda.get_device_capability()),
        "packages":{x:metadata.version(x) for x in ["transformers","numpy","huggingface_hub"]},
        "threads":torch.get_num_threads(),"tf32":torch.backends.cuda.matmul.allow_tf32,
        "local_gpu_telemetry":telemetry(),"ac_line_status":power.ACLineStatus if ok else None,
        "battery_percent":power.BatteryLifePercent if ok else None,
        "model_latency_scope":"GPU-resident inputs, sync wall clock, no tokenization/H2D/queue; throughput separately timed",
        "pad_scope":"valid_only removes FFN PAD rows in layers 7-12 only; attention and first six FFNs stay padded"}


def benchmark_context(cfg,out,source):
    selected=read_json(out/"selected_summary.json")
    if not selected["moe_quality_goal_met"]:
        raise RuntimeError("MoE did not pass formal validation quality gate; do not expand inference screening")
    bench=out/"inference";bench.mkdir(exist_ok=True)
    data=load_data(source)["validation"]
    indices=stratified(data["labels"],cfg["benchmark_samples"],cfg["seed"]+4000)
    identity={"train_manifest_sha256":file_hash(out/"manifest.json"),
        "sources":{p:file_hash(ROOT/p) for p in ["benchmarks/measure_moe.py","benchmarks/moe_flops.py","benchmarks/run_offline.py","benchmarks/profile_moe.py","benchmarks/moe_inference_dispatch.py"]},
        "checkpoints":{v:file_hash(out/"selected"/v/"best.pt") for v in ["D1","N1","A"]},
        "validation_indices":indices,"screen_cases":screening_cases(),"batch_sizes":cfg["benchmark_batches"],
        "selection_rule":"Dense pad policy then MoE backend minimize geometric mean B1/B32 p50; full validation prediction equality and replay tolerance required",
        "h2_rule":"5 repeats; >=5% mean paired P50 reduction OR throughput improvement, all five directions agree; P95 and P99 <=5% worse; B1 or B32; same pad policy",
        "no_test_selection":True}
    path=bench/"manifest.json"
    if path.exists() and read_json(path)!=identity:raise RuntimeError("Benchmark identity changed: preserve prior experiment")
    if not path.exists():write_json(path,identity)
    if not (bench/"environment.json").exists():write_json(bench/"environment.json",environment_snapshot())
    return bench,data,indices


@torch.inference_mode()
def quality_values(model,data,batch_size,budget,trim=False):
    groups=input_groups(data,list(range(len(data["labels"]))),batch_size,trim)
    values=[]
    for ids,mask,_ in groups:
        values.append(model(ids,mask).float().cpu());budget.tick()
    values=torch.cat(values)
    return classification_metrics(values,data["labels"]),values


def screen_quality(cfg,out,source,bench,data,indices,cases,budget):
    quality={}
    for case in cases:
        name=case_name(case);folder=bench/"quality";folder.mkdir(exist_ok=True)
        path=folder/(name+".json")
        if path.exists():quality[name]=read_json(path);continue
        model=None
        try:
            model=load_case(cfg,out,source,case)
            metrics,values=quality_values(model,data,32,budget,case["trim"])
            torch.save(values,folder/(name+".pt"))
            checks=[check_backends(model,data,indices,32,case["trim"],budget)]
            if case["variant"]=="A":
                checks += [check_backends(model,data,indices[:128],b,case["trim"],budget) for b in [1,8]]
                reference=dict(case,backend="loop")
                ref=torch.load(folder/(case_name(reference)+".pt"),weights_only=True)
                differences=int((values.argmax(-1)!=ref.argmax(-1)).sum())
            else:differences=0
            quality_floor=read_json(out/"dense_baseline_validation.json")["accuracy"]-cfg["final_max_accuracy_drop"]
            quality[name]={"case":case,"metrics":metrics,"reference_prediction_disagreements":differences,
                "correctness":checks,"parameters":parameter_report(model),
                "backend_execution":backend_evidence(case["backend"]),
                "quality_floor":quality_floor,"quality_goal_met":metrics["accuracy"]>=quality_floor,
                "eligible":metrics["accuracy"]>=quality_floor and differences==0 and all(c.get("same_semantics_eligible",True) for c in checks)}
        except (RuntimeError,ValueError,NotImplementedError) as exc:
            optional_unsupported=isinstance(exc,NotImplementedError) or (case["backend"]=="grouped" and
                any(s in str(exc).lower() for s in ["not supported","not implemented","requires cuda bf16"]))
            if not optional_unsupported:
                # In particular, never swallow budget exhaustion, OOM or an unknown kernel failure.
                raise
            quality[name]={"case":case,"eligible":False,"error":str(exc),"scope":"backend explicitly rejected; no fallback"}
        finally:
            del model;gc.collect();torch.cuda.empty_cache()
        write_json(path,quality[name]);log(out,"backend_quality",case_id=name,**{k:v for k,v in quality[name].items() if k!="parameters"})
    return quality


def run_matrix(cfg,out,source,bench,data,indices,cases,phase,budget,repeats=None,min_calls=None):
    confirmation=phase=="confirmation"
    repeats=repeats or cfg["confirmation_repeats" if confirmation else "benchmark_repeats"]
    min_calls=min_calls or cfg["confirmation_min_calls" if confirmation else "benchmark_min_calls"]
    warmup=50 if confirmation else 30
    folder=bench/phase;folder.mkdir(exist_ok=True);rows=[]
    for repeat in range(repeats):
        order=np.random.default_rng(cfg["seed"]+repeat+7000).permutation(len(cases)).tolist()
        for pos in order:
            case=cases[pos];name=case_name(case);model=None
            pending=[b for b in cfg["benchmark_batches"] if not (folder/f"{name}_b{b}_r{repeat}.json").exists()]
            if pending:model=load_case(cfg,out,source,case)
            for batch in np.roll(cfg["benchmark_batches"],repeat).tolist():
                path=folder/f"{name}_b{batch}_r{repeat}.json"
                if path.exists():rows.append(read_json(path));continue
                groups=input_groups(data,indices,batch,case["trim"])
                correctness=None
                if confirmation and repeat==0:
                    correctness=check_backends(model,data,indices,batch,case["trim"],budget)
                compute=count_case(model,groups,case["backend"])
                before=telemetry();timing,raw=time_case(model,groups,max(min_calls,len(groups)),warmup,budget)
                after=telemetry()
                row={"case_id":name,"case":case,"batch_size":batch,"repeat":repeat,"timing":timing,
                    "compute":compute,"correctness":correctness,"telemetry_before":before,"telemetry_after":after,
                    "sequence_lengths":sorted(set(int(x[0].shape[1]) for x in groups))}
                with path.with_suffix(".csv").open("w",newline="",encoding="utf-8") as f:
                    writer=csv.writer(f);writer.writerow(["call","batch_size","sequence_length","latency_ms"])
                    writer.writerows((i,batch,groups[i%len(groups)][0].shape[1],v) for i,v in enumerate(raw))
                write_json(path,row);rows.append(row)
                log(out,"inference_cell",phase=phase,case_id=name,batch_size=batch,repeat=repeat,**timing)
                del groups;budget.tick()
            del model;gc.collect();torch.cuda.empty_cache()
    summary={"phase":phase,"aggregate":aggregate(rows),"rows":rows,
        "inputs":"fixed 1024 validation examples, repeated calls not independent texts"}
    write_json(bench/(phase+"_summary.json"),summary)
    return summary


def choose_confirmation(screen,quality):
    scores={}
    for row in screen["aggregate"]:
        if row["batch_size"] in [1,32]:scores.setdefault(row["case_id"],[]).append(row["p50_ms_mean"])
    score=lambda case:float(np.exp(np.log(scores[case_name(case)]).mean()))
    dense=min([make_case("D1",pad=p) for p in ["compute_all","valid_only"]],key=score)
    pad=dense["pad_policy"]
    candidates=[make_case("A",b,pad) for b in ["loop","packed_loop","packed_top1","bmm","grouped"]
                if quality.get(case_name(make_case("A",b,pad)),{}).get("eligible",False)]
    if not candidates:raise RuntimeError("No semantics-preserving MoE backend passed validation")
    best=min(candidates,key=score)
    cases=[dense,make_case("N1",pad=pad),make_case("A",pad=pad)]
    if best not in cases:cases.append(best)
    return {"cases":cases,"best_moe":best,"same_padding_policy":pad,"selection_split":"validation",
        "rationale":"Dense chooses padding policy first; all models inherit it; MoE backend chosen using B1/B32 geometric mean P50"}


def h2_decision(summary,selection):
    cases=selection["cases"];best=case_name(selection["best_moe"])
    dense=case_name(next(c for c in cases if c["variant"]=="D1"));results=[]
    for batch in [1,8,32]:
        d=next(r for r in summary["aggregate"] if r["case_id"]==dense and r["batch_size"]==batch)
        m=next(r for r in summary["aggregate"] if r["case_id"]==best and r["batch_size"]==batch)
        latency=np.array(m["p50_ms_by_repeat"])/d["p50_ms_by_repeat"]
        throughput=np.array(m["throughput_texts_per_second_by_repeat"])/d["throughput_texts_per_second_by_repeat"]
        tail={q:m[q+"_mean"]/d[q+"_mean"] for q in ["p95_ms","p99_ms"]}
        correctness=[r["correctness"] for r in summary["rows"] if r["case_id"]==best and r["batch_size"]==batch and r["correctness"]]
        eligible=bool(correctness) and all(x.get("same_semantics_eligible",False) for x in correctness)
        eligible &= len(latency)==5 and len(throughput)==5
        gain=(latency.mean()<=.95 and bool((latency<1).all())) or (throughput.mean()>=1.05 and bool((throughput>1).all()))
        results.append({"batch_size":batch,"latency_ratio_by_repeat":latency.tolist(),
            "throughput_ratio_by_repeat":throughput.tolist(),"mean_latency_reduction":float(1-latency.mean()),
            "mean_throughput_improvement":float(throughput.mean()-1),"tail_ratios":tail,
            "same_semantics_eligible":eligible,"passes":bool(eligible and gain and max(tail.values())<=1.05)})
    return {"moe_case":best,"dense_case":dense,"results":results,
        "h2_supported_in_this_run":any(x["passes"] for x in results if x["batch_size"] in [1,32]),
        "scope":"single device/seed; repeated rounds measure local stability, not cross-hardware generality"}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/moe_agnews_20261205.json")
    parser.add_argument("--phase",choices=["screen","confirmation","sensitivity","diagnostics"],required=True);args=parser.parse_args()
    cfg,out,source=context(args.config)
    with GpuBudget(out,cfg["gpu_budget_seconds"],"inference_"+args.phase) as budget:
        bench,data,indices=benchmark_context(cfg,out,source)
        if args.phase=="screen":
            cases=screening_cases()
            baseline_cases=[make_case("D0",pad=p) for p in ["compute_all","valid_only"]]
            quality=screen_quality(cfg,out,source,bench,data,indices,baseline_cases+cases,budget)
            # Numerically non-equivalent but executable kernels are timed only as explicit diagnostics.
            runnable=[c for c in cases if "error" not in quality[case_name(c)]]
            screen=run_matrix(cfg,out,source,bench,data,indices,runnable,"screen",budget)
            selection=choose_confirmation(screen,quality);selection["benchmark_manifest_sha256"]=file_hash(bench/"manifest.json")
            path=bench/"inference_selection.json"
            if path.exists() and read_json(path)!=selection:raise RuntimeError("Selection already frozen")
            write_json(path,selection);log(out,"inference_selection",**selection)
        else:
            selection=read_json(bench/"inference_selection.json")
            if selection["benchmark_manifest_sha256"]!=file_hash(bench/"manifest.json"):raise RuntimeError("Selection identity mismatch")
            if args.phase=="confirmation":
                result=run_matrix(cfg,out,source,bench,data,indices,selection["cases"],"confirmation",budget)
                decision=h2_decision(result,selection);write_json(bench/"h2_decision.json",decision);log(out,"h2_decision",**decision)
            elif args.phase=="diagnostics":
                run_diagnostics(cfg,out,source,bench,data,indices,selection,budget,load_case,input_groups)
            else:
                cases=[dict(c,trim=True) for c in selection["cases"] if c["variant"]!="A" or c==selection["best_moe"]]
                ref=dict(selection["best_moe"],backend="loop",trim=True)
                if ref not in cases:cases.insert(2,ref)
                cases += [make_case(v,precision="float32",attention="eager") for v in ["D1","N1","A"]]
                quality=screen_quality(cfg,out,source,bench,data,indices,cases,budget)
                runnable=[c for c in cases if "error" not in quality[case_name(c)]]
                run_matrix(cfg,out,source,bench,data,indices,runnable,"sensitivity",budget,repeats=1,min_calls=256)


if __name__=="__main__":main()
