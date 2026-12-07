"""Build compact, versioned evidence from the preserved local raw experiments."""
import csv
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import statistics as stats

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/stage2_20261207"
DOC=ROOT/"docs"


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def mean(values):return stats.mean(values) if values else None


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:groups[(row["case"],row["batch_size"],row["length"])].append(row)
    result=[]
    for (case,batch,length),items in sorted(groups.items()):
        entry={"case":case,"batch":batch,"length":length,"rounds":len(items),
            "calls_per_round":[len(x["timing"]["latencies_ms"]) for x in items],
            "same_route_eligible":all(x.get("same_route_eligible",True) for x in items)}
        for key in ("p50_ms","p95_ms","p99_ms","throughput_texts_per_second"):
            values=[x["timing"][key] for x in items]
            entry[key]=mean(values)
            entry[key+"_range"]=[min(values),max(values)]
        entry["max_torch_peak_MiB"]=max(x["timing"]["torch_peak_allocated_bytes"] for x in items)/2**20
        entry["max_device_used_MiB"]=max(x["timing"]["device_used_bytes"] for x in items)/2**20
        result.append(entry)
    return result


def compare(rows,baseline,candidate):
    result=[]
    for batch in (1,8,32):
        left={x["repeat"]:x for x in rows if x["case"]==baseline and x["batch_size"]==batch}
        right={x["repeat"]:x for x in rows if x["case"]==candidate and x["batch_size"]==batch}
        pairs=[(left[i],right[i]) for i in sorted(left.keys()&right.keys())]
        ratios={key:[b["timing"][key]/a["timing"][key] for a,b in pairs]
                for key in ("p50_ms","p95_ms","p99_ms","throughput_texts_per_second")}
        avg={k:mean(v) for k,v in ratios.items()}
        latency=avg["p50_ms"]<=.95 and all(x<1 for x in ratios["p50_ms"])
        throughput=avg["throughput_texts_per_second"]>=1.05 and all(x>1 for x in ratios["throughput_texts_per_second"])
        tails=avg["p95_ms"]<=1.05 and avg["p99_ms"]<=1.05
        semantics=all(b.get("same_route_eligible",True) for a,b in pairs)
        result.append({"baseline":baseline,"candidate":candidate,"batch":batch,
            "paired_ratio_means":avg,"per_round_ratios":ratios,
            "passes_5pct_performance_and_tails":(latency or throughput) and tails,
            "same_route_eligible":semantics,
            "eligible_improvement":(latency or throughput) and tails and semantics,
            "primary_batch":batch in (1,32)})
    return result


def gpu_samples():
    rows=[]
    with (OUT/"gpu_monitor.csv").open(encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            try:
                stamp=datetime.strptime(row[0].strip(),"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone(timedelta(hours=8))).timestamp()
                rows.append({"time":stamp,"util":float(row[1].strip().split()[0]),
                    "memory_MiB":float(row[2].strip().split()[0]),"power_W":float(row[3].strip().split()[0]),
                    "temperature_C":float(row[4].strip()),"clock_MHz":float(row[5].strip().split()[0])})
            except (ValueError,IndexError):pass
    return rows


def service_results(latest, gpu):
    grouped=defaultdict(list); qualifications=[]
    reference=read(OUT/"bucket_validation_latest.json")
    # Loading tensor files is deferred to the CPU-only reporting process.
    import torch
    from benchmarks.moe_protocol import classification_metrics
    refs=torch.load(Path(reference["folder"])/"logits.pt",weights_only=True,map_location="cpu")
    for mode in latest["modes"]:
        folder=Path(mode["folder"])
        q=read(folder/"http_qualification.json")
        actual=torch.tensor([x["logits"] for x in q])
        indices=[x["input"]["index"] for x in q]
        expected=refs["fixed"][indices]
        metrics=classification_metrics(actual,torch.tensor([x["input"]["label"] for x in q]))
        qualifications.append({"mode":mode["mode"],"samples":len(q),
            "accuracy":metrics["accuracy"],"metrics":metrics,
            "prediction_disagreements":int((actual.argmax(-1)!=expected.argmax(-1)).sum()),
            "max_abs_logit_error":float((actual-expected).abs().max()),
            "numerical_check":bool(torch.allclose(actual,expected,atol=.02,rtol=.01)),
            "startup":read(folder/"startup.json")})
        for cell in read(folder/"measurements.json"):
            grouped[(mode["mode"],cell["concurrency"],cell["texts_per_request"])].append(cell)
    results=[]
    for (mode,concurrency,texts),cells in sorted(grouped.items()):
        selected=[x for x in gpu if any(c.get("started_unix",0)<=x["time"]<=c.get("ended_unix",0) for c in cells)]
        batch_records=[v for c in cells for call in c["calls"] for v in call.get("batches",{}).values()]
        row={"mode":mode,"concurrency":concurrency,"texts_per_request":texts,"rounds":len(cells),
            "requests_per_round":[c["requests"] for c in cells],
            "p50_ms":mean([c["end_to_end_ms"]["p50"] for c in cells]),
            "p95_ms":mean([c["end_to_end_ms"]["p95"] for c in cells]),
            "p99_ms":mean([c["end_to_end_ms"]["p99"] for c in cells]),
            "requests_s":mean([c["requests_per_second"] for c in cells]),
            "texts_s":mean([c["texts_per_second"] for c in cells]),
            "error_rate":mean([c["error_rate"] for c in cells]),
            "queue_p50_ms":mean([c["timings"]["queue_ms"]["p50"] for c in cells]),
            "model_p50_ms":mean([c["timings"]["model_ms"]["p50"] for c in cells]),
            "tokenize_p50_ms":mean([c["timings"]["tokenize_ms"]["p50"] for c in cells]),
            "h2d_p50_ms":mean([c["timings"]["h2d_ms"]["p50"] for c in cells]),
            "d2h_p50_ms":mean([c["timings"]["d2h_ms"]["p50"] for c in cells]),
            "executed_tokens_per_text":sum(c["unique_batch_accounting"]["executed_tokens"] for c in cells)/sum(c["completed_texts"] for c in cells),
            "observed_batch_sizes":sorted(set(x["batch_size"] for x in batch_records)),
            "gpu_samples":len(selected),"gpu_util_mean_pct":mean([x["util"] for x in selected]),
            "gpu_memory_peak_MiB":max((x["memory_MiB"] for x in selected),default=None)}
        for key, values in (("p50_ms",[c["end_to_end_ms"]["p50"] for c in cells]),
                            ("texts_s",[c["texts_per_second"] for c in cells])):
            row[key+"_range"]=[min(values),max(values)]
        results.append(row)
    return results,qualifications


def saved_test_agreement(test):
    """Analyze the already-saved final logits; do not reopen data or tune models."""
    import torch
    folder=Path(test["folder"])
    pairs=[("A:packed_eager:bf16","A:cuda_graph:bf16","same_precision"),
           ("D1:cuda_graph:bf16","D1:tensorrt_rtx:fp16","cross_precision"),
           ("N1:cuda_graph:bf16","N1:tensorrt_rtx:fp16","cross_precision")]
    if "N1:tensorrt_rtx:fp16:bucketed" in test["results"]:
        pairs.append(("N1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16:bucketed","padding_shape"))
    reports=[]
    for left,right,kind in pairs:
        if left not in test["results"] or right not in test["results"]:continue
        def values(case):
            filename="deployment_bucketed.pt" if case.endswith(":bucketed") else case.replace(":","_")+".pt"
            return torch.load(folder/filename,weights_only=True,map_location="cpu")
        a,b=values(left),values(right)
        close=None if kind=="cross_precision" else torch.isclose(a,b,
            atol=.02 if kind=="padding_shape" else .05,
            rtol=.01 if kind=="padding_shape" else .02)
        reports.append({"baseline":left,"candidate":right,"comparison":kind,
            "samples":len(a),"max_abs_logit_error":float((a-b).abs().max()),
            "prediction_disagreements":int((a.argmax(-1)!=b.argmax(-1)).sum()),
            "bitwise_logits_equal":torch.equal(a,b),
            "same_precision_numerical_check":None if close is None else bool(close.all()),
            "logit_tolerance_violations":None if close is None else int((~close).sum()),
            "sample_tolerance_violations":None if close is None else int((~close.all(-1)).sum()),
            "note":"Post-freeze description only; MoE route equality was audited on Validation, not separately on Test."})
    return reports


def table(headers,rows):
    return "| "+" | ".join(headers)+" |\n| "+" | ".join("---" for _ in headers)+" |\n"+"\n".join("| "+" | ".join(map(str,row))+" |" for row in rows)+"\n"


def main():
    import torch
    if torch.cuda.is_available():raise RuntimeError("Reporting must use CPU-only entry")
    if (ROOT/"outputs/moe_agnews_20261205/gpu_job_active.json").exists():raise RuntimeError("Finish GPU jobs before final accounting")
    confirm=read(OUT/"engines_confirm_latest.json")
    route_audit=read(OUT/"moe_benchmark_route_latest.json")
    eligible={x["batch_size"]:x["same_semantics_eligible"] for x in route_audit["route_checks"]}
    for row in confirm["rows"]:
        if row["case"]=="A:cuda_graph:bf16":
            row["same_route_eligible"]=row["same_route_eligible"] and eligible[row["batch_size"]]
        elif row["case"]=="A:packed_eager:bf16":
            row["same_route_eligible"]=True
    screen=read(OUT/"engines_screen_latest.json")
    probe=read(OUT/"engines_probe_latest.json")
    strict=read(OUT/"moe_full_quality_latest.json")
    pilot=read(OUT/"e4_pilot/pilot_summary.json")
    test=read(OUT/"heldout_test_final.json")
    freeze=read(OUT/"final_configuration_freeze.json")
    services,service_quality=service_results(read(OUT/"service_latest.json"),gpu_samples())
    engine=aggregate(confirm["rows"])
    lengths=[]
    for length in (32,64):
        lengths.extend(aggregate(read(OUT/f"engines_lengths_T{length}_latest.json")["rows"]))
    components=read(OUT/"moe_components_latest.json")
    micro_tune=read(OUT/"moe_micro_tune_latest.json")
    micro_matrix=read(OUT/"moe_micro_matrix_latest.json")
    launcher=read(OUT/"frozen_launcher_verified.json")
    if launcher["error_rate"]!=0 or launcher["completed_requests"]!=256:
        raise RuntimeError("Frozen launcher smoke check did not pass")
    comparisons=[]
    for left,right in (("D1:cuda_graph:bf16","A:cuda_graph:bf16"),
                       ("A:packed_eager:bf16","A:cuda_graph:bf16"),
                       ("N1:cuda_graph:bf16","A:cuda_graph:bf16"),
                       ("D1:cuda_graph:fp16","D1:tensorrt_rtx:fp16"),
                       ("N1:cuda_graph:fp16","N1:tensorrt_rtx:fp16"),
                       ("D1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16")):
        comparisons.extend(compare(confirm["rows"],left,right))
    quality={**screen["quality"],**probe["quality"],**confirm["quality"]}
    builds=[]
    for path in sorted((OUT/"runs").glob("*engines*/quality.json")):
        for case,value in read(path).items():
            meta=value.get("metadata",{})
            if meta.get("build_seconds",0)>0:
                builds.append({"case":case,"source":str(path),
                    **{k:meta.get(k) for k in ("build_seconds","engine_load_seconds","first_call_seconds","engine_bytes","engine_path")}})
    budget=read(ROOT/"outputs/moe_agnews_20261205/gpu_budget.json")
    flops=[{k:v for k,v in x.items() if k!="all_token_expert_counts"} for x in strict["flops"]]
    executed_loads=next(x["all_token_expert_counts"] for x in strict["flops"] if x["batch"]==32)
    counts=[[sum(batch[layer][expert] for batch in executed_loads) for expert in (0,1)] for layer in range(6)]
    utilization=[[v/sum(layer) for v in layer] for layer in counts]
    result={"engine_confirmation":engine,"engine_screening":aggregate(screen["rows"]),
        "length_screening":lengths,"moe_components":components,
        "moe_micro_tune":micro_tune,"moe_micro_matrix":micro_matrix,
        "frozen_launcher_smoke":{k:launcher[k] for k in ("requests","completed_requests","error_rate")},
        "quality":quality,"engine_builds":builds,"comparisons":comparisons,"service":services,"service_quality":service_quality,
        "moe_parameters":strict["parameters"],"moe_executed_flops":flops,
        "moe_utilization_all_tokens_including_padding":utilization,
        "moe_strict_checks":strict["route_checks"],"moe_graph_checks":strict["graph_checks"],
        "moe_timing_input_route_checks":route_audit["route_checks"],
        "pilot":{v:{"accuracy":x["best_validation"]["accuracy"],"macro_f1":x["best_validation"]["macro_f1"],
                    "updates":x["updates"],"collapse":x["collapse"]} for v,x in pilot["results"].items()},
        "heldout_test":test,"saved_test_agreement":saved_test_agreement(test),
        "budget":budget,"remaining_seconds":21600-budget["charged_seconds"],
        "stage2_charged_seconds":budget["charged_seconds"]-12763.999961335514,
        "freeze":freeze,"raw_sources":{k:x["folder"] for k,x in (("confirm",confirm),("screen",screen),("probe",probe),("moe",strict))}}
    write(DOC/"stage2_results_20261207.json",result)
    with (DOC/"stage2_engine_results_20261207.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(engine[0]));writer.writeheader();writer.writerows(engine)
    with (DOC/"stage2_service_results_20261207.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(services[0]));writer.writeheader();writer.writerows(services)
    with (DOC/"stage2_length_results_20261207.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(lengths[0]));writer.writeheader();writer.writerows(lengths)
    plots(result)
    markdown_reports(result)
    print(json.dumps({"report_data":str(DOC/"stage2_results_20261207.json"),
        "stage2_seconds":result["stage2_charged_seconds"],"remaining_seconds":result["remaining_seconds"]}))


def plots(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=DOC/"stage2_figures";figures.mkdir(exist_ok=True)
    rows=result["engine_confirmation"]
    selected=[("D1:cuda_graph:bf16","Dense / PyTorch graph BF16"),
        ("N1:cuda_graph:bf16","Narrow / PyTorch graph BF16"),
        ("A:packed_eager:bf16","MoE / packed BF16"),
        ("A:cuda_graph:bf16","MoE / Triton + graph BF16"),
        ("D1:cuda_graph:fp16","Dense / PyTorch graph FP16"),
        ("N1:cuda_graph:fp16","Narrow / PyTorch graph FP16"),
        ("D1:tensorrt_rtx:fp16","Dense / TensorRT-RTX FP16"),
        ("N1:tensorrt_rtx:fp16","Narrow / TensorRT-RTX FP16")]
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(13,5.4),constrained_layout=True)
    for ax,batch in zip(axes,(1,8,32)):
        values=[next(x["p50_ms"] for x in rows if x["case"]==case and x["batch"]==batch) for case,_ in selected]
        bars=ax.barh(range(len(values)),values,color=["#446280","#528c8e","#b9a17b","#a86a56","#829eb7","#8cb8b9","#67957e","#3c8660"])
        ax.set_yticks(range(len(values)),[label for _,label in selected] if batch==1 else [])
        ax.invert_yaxis();ax.set_xlabel("P50 latency (ms)");ax.set_title(f"Batch {batch}, length 128")
        for bar,value in zip(bars,values):ax.text(value,bar.get_y()+bar.get_height()/2,f" {value:.2f}",va="center",fontsize=8)
        ax.set_xlim(0,max(values)*1.2)
    fig.suptitle("Five repeated measurements; BF16 and FP16 are separate comparisons\nMoE B1 is diagnostic: live routing differs")
    fig.savefig(figures/"engine_latency.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for mode in ("direct128","direct_bucket","dynamic128","dynamic_bucket","dynamic_bucket0"):
        items=sorted((x for x in result["service"] if x["mode"]==mode and x["texts_per_request"]==1),key=lambda x:x["concurrency"])
        axes[0].plot([x["concurrency"] for x in items],[x["texts_s"] for x in items],marker="o",label=mode)
        axes[1].plot([x["concurrency"] for x in items],[x["p95_ms"] for x in items],marker="o",label=mode)
    for ax in axes:ax.set_xlabel("Concurrent clients (closed loop)");ax.set_xticks([1,8,32]);ax.grid(alpha=.2)
    axes[0].set_ylabel("Texts / second");axes[1].set_ylabel("HTTP end-to-end P95 (ms)");axes[0].legend(fontsize=8)
    fig.suptitle("Same Narrow weights and TensorRT-RTX FP16; scheduling and padding separated")
    fig.savefig(figures/"service_scaling.png",dpi=180);plt.close(fig)


def markdown_reports(r):
    rows=r["engine_confirmation"]
    def engine(case,batch):return next(x for x in rows if x["case"]==case and x["batch"]==batch)
    def cmp(left,right,batch):return next(x for x in r["comparisons"] if x["baseline"]==left and x["candidate"]==right and x["batch"]==batch)
    def elapsed(seconds):
        seconds=round(seconds)
        return f"{seconds//3600} 小时 {(seconds%3600)//60} 分 {seconds%60} 秒"
    selected_mode=r["freeze"]["service_mode"]
    def service_row(mode,concurrency):
        return next(x for x in r["service"] if x["mode"]==mode and x["concurrency"]==concurrency and x["texts_per_request"]==1)
    deployment=service_row(selected_mode,32)
    direct=service_row("direct128",32)
    single=service_row(selected_mode,1)
    selected_test=r["freeze"]["deployment_case"]+(":bucketed" if r["freeze"]["buckets"] != [128] else "")
    final_accuracy=r["heldout_test"]["results"][selected_test]["metrics"]["accuracy"]
    bucket_check=next((x for x in r["saved_test_agreement"] if x["comparison"]=="padding_shape"),None)
    bucket_limit=(f"冻结的分桶方案在独立Test上有 **{bucket_check['sample_tolerance_violations']} 条样本、{bucket_check['logit_tolerance_violations']} 个logits** 超出原FP16容差（共7,600条、30,400个logits），最大绝对误差 {bucket_check['max_abs_logit_error']:.6f}；与固定长度方案有 {bucket_check['prediction_disagreements']} 条预测分歧。准确率门槛通过不等于数值门槛通过。因此分桶服务仍是候选，不能宣称所有输入均通过数值合同。保留冻结配置与失败结果，没有据此修改长度、精度、引擎或重选模型。后续若继续排查，应预先定义独立验证数据和数值评估流程。"
        if bucket_check and bucket_check["same_precision_numerical_check"] is False else "分桶与固定长度的同精度检查结果见下表。")
    main_moe=cmp("D1:cuda_graph:bf16","A:cuda_graph:bf16",32)
    moe_status="通过" if main_moe["eligible_improvement"] else "未通过"
    narrow_gain=cmp("N1:cuda_graph:fp16","N1:tensorrt_rtx:fp16",32)
    moe_self=cmp("A:packed_eager:bf16","A:cuda_graph:bf16",32)
    order=["D1:cuda_graph:bf16","N1:cuda_graph:bf16","A:packed_eager:bf16","A:cuda_graph:bf16",
           "D1:cuda_graph:fp16","N1:cuda_graph:fp16","D1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16"]
    tab=table(["模型／后端／精度","Validation Acc","B1 P50 ms","B8 P50 ms","B32 P50 ms","B32 texts/s"],
        [[case,f'{r["quality"][case]["metrics"]["accuracy"]*100:.4f}%',
          *[f'{engine(case,b)["p50_ms"]:.3f}' for b in (1,8,32)],
          f'{engine(case,32)["throughput_texts_per_second"]:.1f}'] for case in order])
    tail=table(["配置","B32 P95 ms","B32 P99 ms","Torch peak MiB","设备 used 峰值 MiB"],
        [[case,f'{engine(case,32)["p95_ms"]:.3f}',f'{engine(case,32)["p99_ms"]:.3f}',
          f'{engine(case,32)["max_torch_peak_MiB"]:.1f}',f'{engine(case,32)["max_device_used_MiB"]:.1f}'] for case in order])
    screening=table(["配置（仅 2 轮筛选）","B1 P50 ms","B32 P50 ms","Validation Acc"],
        [[case,*[f'{next(x["p50_ms"] for x in r["engine_screening"] if x["case"]==case and x["batch"]==b):.3f}' for b in (1,32)],
          f'{r["quality"][case]["metrics"]["accuracy"]*100:.4f}%']
         for case in ("D1:eager:fp16","N1:eager:fp16","N1:ort_cuda:fp16","N1:compile:fp16")])
    numeric=table(["配置","Max abs logits error","Prediction agreement","同精度 tolerance"],
        [[case,f'{r["quality"][case]["max_abs_logit_error"]:.6f}',f'{r["quality"][case]["prediction_agreement"]*100:.4f}%',
          str(r["quality"][case]["same_precision_numerical_check"])] for case in
          ("D1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16","N1:ort_cuda:fp16","N1:compile:fp16",
           "D1:tensorrt_rtx:bf16","N1:tensorrt_rtx:bf16","N1:tensorrt_rtx:int8")])
    builds=table(["本轮建造记录","Build 秒","Load 秒","首次推理秒","Engine MiB"],
        [[x["case"],f'{x["build_seconds"]:.3f}',f'{x["engine_load_seconds"]:.3f}',
          f'{x["first_call_seconds"]:.3f}',f'{x["engine_bytes"]/2**20:.2f}'] for x in r["engine_builds"]])
    shape_table=table(["长度","配置","B1 P50 ms","B8 P50 ms","B32 P50 ms"],
        [[length,case,*[f'{next(x["p50_ms"] for x in r["length_screening"] if x["case"]==case and x["length"]==length and x["batch"]==b):.3f}'
                       for b in (1,8,32)]] for length in (32,64) for case in
         ("D1:cuda_graph:bf16","N1:cuda_graph:bf16","D1:tensorrt_rtx:fp16","N1:tensorrt_rtx:fp16")])
    component_table=table(["B（T128，layer 7）","Router eager ms","Router graph ms","Packing graph ms","Packing+expert FFN graph ms"],
        [[x["batch"],f'{x["router"]["eager"]["wall_p50_ms"]:.4f}',
          f'{x["router"]["graph"]["wall_p50_ms"]:.4f}',f'{x["packing"]["graph"]["wall_p50_ms"]:.4f}',
          f'{x["packing_and_expert_ffn"]["graph"]["wall_p50_ms"]:.4f}'] for x in r["moe_components"]["rows"]])
    micro_table=table(["Batch","Experts","选定tile","FFN eager P50 ms","FFN graph P50 ms","Logits逐位相等"],
        [[x["batch"],x["experts"],"64x128x32",f'{x["eager"]["wall_p50_ms"]:.4f}',
          f'{x["graph"]["wall_p50_ms"]:.4f}',x["bitwise_equal"]]
         for x in r["moe_micro_tune"]["rows"] if x["tile"]==[64,128,32]])
    route=table(["检查集","Batch","样本","路由分歧／总路由","Replay max error","Live max error","资格"],
        [[name,x["batch_size"],x["samples"],f'{x["route_disagreements"]}/{x["route_assignments"]}',
          f'{x["replay_max_abs_error"]:.6f}',f'{x["live_max_abs_error"]:.6f}',x["same_semantics_eligible"]]
         for name,checks in (("质量验证",r["moe_strict_checks"]),("实际测速输入",r["moe_timing_input_route_checks"])) for x in checks])
    flop=table(["Batch","理想 GFLOPs/text","含专家 tile 补齐的 GFLOPs/text","补齐 GFLOPs/text"],
        [[x["batch"],f'{x["logical_matmul_flops_per_text"]/1e9:.6f}',f'{x["executed_matmul_flops_per_text"]/1e9:.6f}',
          f'{x["expert_tile_padding_flops_per_text"]/1e9:.6f}'] for x in r["moe_executed_flops"]])
    service=table(["调度","并发","texts/request","P50/P95/P99 ms","requests/s","texts/s","错误率"],
        [[x["mode"],x["concurrency"],x["texts_per_request"],f'{x["p50_ms"]:.2f}/{x["p95_ms"]:.2f}/{x["p99_ms"]:.2f}',
          f'{x["requests_s"]:.1f}',f'{x["texts_s"]:.1f}',f'{x["error_rate"]:.2%}'] for x in r["service"]])
    components=table(["调度","并发","Queue P50","Model P50","Tokenizer P50","H2D P50","D2H P50","tokens/text"],
        [[x["mode"],x["concurrency"],*[f'{x[k]:.3f}' for k in ("queue_p50_ms","model_p50_ms","tokenize_p50_ms","h2d_p50_ms","d2h_p50_ms")],
          f'{x["executed_tokens_per_text"]:.2f}'] for x in r["service"] if x["texts_per_request"]==1])
    http_quality=table(["调度","Validation 样本","Accuracy","预测分歧 vs 固定 B32/T128","Max logits error"],
        [[x["mode"],x["samples"],f'{x["accuracy"]*100:.4f}%',x["prediction_disagreements"],f'{x["max_abs_logit_error"]:.6f}'] for x in r["service_quality"]])
    test=table(["冻结配置","Test Accuracy","Macro-F1","样本数"],
        [[case,f'{x["metrics"]["accuracy"]*100:.4f}%',f'{x["metrics"]["macro_f1"]:.6f}',x["metrics"]["samples"]]
         for case,x in r["heldout_test"]["results"].items()])
    test_agreement=table(["Test 比较","口径","预测分歧","Max logits error","Logits 逐位相等","同精度 tolerance"],
        [[x["candidate"]+" vs "+x["baseline"],x["comparison"],x["prediction_disagreements"],
          f'{x["max_abs_logit_error"]:.6f}',x["bitwise_logits_equal"],x["same_precision_numerical_check"]]
         for x in r["saved_test_agreement"]])
    pilot=table(["Pilot","实际更新步数","Validation Acc","Macro-F1","专家塌缩"],
        [[v,"/".join(map(str,x["updates"])),f'{x["accuracy"]*100:.4f}%',f'{x["macro_f1"]:.6f}',x["collapse"]] for v,x in r["pilot"].items()])
    text=f'''# HDC-BERT 第二阶段实验报告

日期：2026-12-07（上海）。工作目录 `C:/Msc_DSML/NLP/hdc-moe-20261205`，分支 `codex/hdc-moe-20261205`，承接 `a995e68`。本报告记录实际执行证据；未部署的技术不计成果。原始训练、权重、实验记录均保留，未修改简历。

## 1. 结果与推荐

推荐部署候选为 **Narrow N1 + TensorRT-RTX FP16**，服务配置冻结为 `{selected_mode}`。在相同 N1 权重、FP16、B32/T128 下，相对 PyTorch CUDA Graph，五轮平均配对 P50 降低 **{(1-narrow_gain['paired_ratio_means']['p50_ms'])*100:.2f}%**，吞吐提高 **{(narrow_gain['paired_ratio_means']['throughput_texts_per_second']-1)*100:.2f}%**。这是后端收益，另有独立的结构压缩、Padding 与调度对照。

MoE 的 GPU 端 dispatch + Triton grouped GEMM + CUDA Graph，在 B32 相对原 Packed MoE 的 P50 降低 **{(1-moe_self['paired_ratio_means']['p50_ms'])*100:.2f}%**。相对 Dense BF16 CUDA Graph，P50 降低 **{(1-main_moe['paired_ratio_means']['p50_ms'])*100:.2f}%**、吞吐提高 **{(main_moe['paired_ratio_means']['throughput_texts_per_second']-1)*100:.2f}%**，预设综合加速门槛 **{moe_status}**。B1 实时路由不一致，不能作为同语义加速成果。即使局部场景通过门槛，MoE 仍需与更快的 Narrow/TensorRT 部署路线区分，不能宣称工业部署总体最优。

最终本机服务在并发32、每请求一条文本时，端到端 P50/P95/P99 为 **{deployment['p50_ms']:.2f}/{deployment['p95_ms']:.2f}/{deployment['p99_ms']:.2f} ms**、吞吐 **{deployment['texts_s']:.1f} texts/s**；相对相同引擎的固定长度逐请求服务，三轮均值吞吐为 **{deployment['texts_s']/direct['texts_s']:.2f} 倍**。单请求 P50 **{single['p50_ms']:.2f} ms**，最终部署配置 Test Accuracy **{final_accuracy*100:.4f}%**。服务收益来自调度及 Padding，不能计入 MoE 算法收益。

注意：分桶在独立Test上的逐logit数值门槛未全通过，详见第8节。保留服务候选及所有结果，不将验证集选型成功写成生产验收完成。

四专家 pilot 因专家塌缩早停；INT8 W8A8 因准确率损失超标淘汰。vLLM/Linux 路线受 WSL 权限阻塞，已交付适配器和 CPU 合约测试，但未实际运行 vLLM 服务。未新增 D1/N1/A 正式训练。

## 2. 数据、模型与公平性

- AG News：原 train 114,000 / validation 6,000 / test 7,600；训练、校准、超参数和后端选择仅用 train/validation。最后配置冻结后才打开 Test，未根据 Test 重新调参。
- RTX 5050 Laptop 8 GB，SM120，Windows/WDDM；driver 610.74，PyTorch 2.10.0+cu128，Python 3.13.11。所有 GPU 作业串行，同一累计六小时账本。
- 复用三组 3 epoch / 10,689 update 的正式权重，D1/N1/A 的原始源码和 checkpoint hash 保持不变。N1 仅后六层 FFN 为 1536，前六层仍为 3072。
- 分类头为 **最后一层 CLS 直接进入 linear**，没有标准 Hugging Face BERT pooler 的 dense+tanh。ONNX 保留逐层异构 FFN；vLLM 需要独立的 direct-CLS 适配器。
- Eager/Graph 使用 SDPA；ONNX 表达相同 masked attention 数学语义。FP16 与 BF16 分组对照，不能将精度差异当作单一引擎收益。
- 主模型计时：GPU resident input、长度 128、compute_all、包含同步后的 wall latency，排除 tokenizer/H2D/HTTP；每次构建单独报告，warmup 30，正式 5 轮×1,000 次，配置顺序按固定随机种子轮换。Throughput 另行连续提交测量，未用 Batch/P50 代替。
- 5% 门槛：同轮 P50 至少改善 5% 或 throughput 至少改善 5%，各轮改善方向一致，平均配对 P95/P99 比不超过 1.05；B1/B32 为主，B8 为补充。MoE 还必须通过原有路由和数值门槛。

## 3. 完整模型正式测速

表内为五轮统计量的均值；每轮范围、全部 P95/P99、显存和门槛判断见 [JSON](stage2_results_20261207.json) 与 [CSV](stage2_engine_results_20261207.csv)。A/Graph 的 B1 数字仅供诊断。

{tab}

![推理引擎对照](stage2_figures/engine_latency.png)

{tail}

Torch allocator 峰值不包含 ORT/TensorRT 的全部分配；设备 used 是进程上下文中的全设备观测，不能当作纯模型权重。RTX 笔记本会变频，原始记录包含功耗、温度、时钟与 GPU 占用；未锁频、未宣称数据中心性能。

以下框架完成兼容性和两轮筛选，性能不支持继续投入，因此未消耗正式五轮预算：

{screening}

另做两轮×256次的长度筛选，记录短输入的真实成本。这里固定截取相同 token 前缀，只研究执行形状，不据此选择新的截断策略或报告短序列准确率；服务长度分桶另有保持原有效 token 的完整验证。

{shape_table}

## 4. 转换、量化与数值正确性

CPU ONNX FP32 在 B1/T32、B2/T64、B4/T128 与原 PyTorch logits 误差小于 4e-6，预测一致；D1 HF 权重重映射 round-trip 零误差。FP16 ONNX 用于实际 CUDA 引擎，完整 Validation 检查如下。

{numeric}

FP16 tolerance 为 atol=0.02、rtol=0.01；BF16 为 0.05/0.02，FP32 为 2e-4/1e-4。跨后端不能承诺逐位相等；Prediction Agreement 与 Accuracy 分别报告。TensorRT BF16 的 tolerance 未通过，保留为诊断，未改门槛或用其取代 FP16 主方案。

INT8：仅用 **128 条分层抽样训练样本** MinMax 校准，MatMul/Gemm QDQ、对称 INT8 activation、per-channel INT8 weight。N1 FP32 ONNX 379,078,964 bytes，FP16 189,681,588 bytes，原 QDQ 167,452,838 bytes；embedding 等未全量化，因此不能称整模型 4 倍压缩。TensorRT 不接受 INT32 bias DequantizeLinear，CPU 将 13 个常量 DQ 精确折叠为 FP32 initializer；至少三种形状新旧 logits 逐位一致，没有重新校准或改变数学语义。TensorRT 成功执行后 Validation Accuracy **93.5167%**，相对 95.05% 基线损失 1.5333 pp，超出 1 pp 门槛。ORT INT8 出现浮点模型算子 CPU fallback，按 GPU 对照协议拒绝计入主测速。未验证纯 weight-only INT8/FP8 的部署收益。

ORT 的首次试验暴露了 PyTorch/ORT stream 互操作错误；修复为明确的非零 stream、producer/consumer wait_stream 和 tensor lifetime 后重新通过全验证。失败记录保留。TensorRT 采用非默认 stream，并记录 build/load/first-call 成本；不把引擎构建或 warmup 混入稳定延迟。引擎文件绑定 ONNX hash、GPU、版本及动态 profile。

{builds}

这里是本轮首次引擎建造的观测，不代表已清空系统/驱动所有缓存；之后复用 engine 的 build 时间为0，实际载入时间继续单独记录。TensorRT-RTX 还可能在首次遇到 shape 时编译，服务因此预热所有允许 shape。

## 5. Sparse MoE 执行优化

改编 vLLM Apache-2.0 的对齐与 grouped GEMM Triton 源码，按本项目非门控 exact GELU、输入 bias、共享输出 bias、`E*p_top1` 路由缩放与原 BF16 舍入顺序适配。Residual/LayerNorm 保留原实现。**没有运行 vLLM 服务，也不是直接调用未经修改的 vLLM Fused MoE API。**

GPU 生成 expert counts、prefix offsets、token packing 和 tile metadata；GEMM 在 GPU 按 expert 分组，并将输出写回原 token 位置。无 capacity token dropping，无主机 `.item()` 决定 expert shape。全模型 CUDA Graph 每次接收新输入、实时计算 Router 和路由；没有固定住验证数据的路由来测速。两次 GEMM、GELU 等仍是多个 kernel，未冒称单一完全融合 kernel。

选定 tile 为 64×128×32；六个 tile 只在 Validation 真实 layer-7 输入及 E4 形状微基准上筛选。E2/E4 微基准覆盖 B1/8/32、现实或拆分负载、全部 token 指向同一专家，均 dropless；E4 形状实验本身不是训练后的 E4 准确率证据。

{micro_table}

上表是每项60次调用的单层FFN tile筛选，E4使用拆分专家及构造路由，未包含整模型质量结论。B32下E4单层显示了进一步减少计算的潜力，因此才投入后面的有限pilot。初始tile、所有专家集中负载、loop/packed/Triton与图执行的完整微基准保存在结果JSON；它们不是最终tile下的正式整模型速度。

{component_table}

分量测试各100次、warmup20，使用真实 layer-7 输入；Router 包含线性投影、softmax、Top-1 和 gate 生成，packing 单独测 GPU 分组。组件独立调用和图捕获不是可直接相加的整模型分解；CUDA event span 也包含 host launch gaps，不等同于每个 kernel 的纯执行时间。大 Batch 时 Router 和专家 GEMM 仍有成本，GPU packing 改善并不会使 MoE 自动快于同计算预算 Narrow。

{route}

B1 的微小数值差异会改变后续专家选择，即使最终预测未变，也不满足原主实验门槛。全 Validation B32 路由检查和实际测速输入重排检查分别保存，避免用一个输入集合的正确性代替另一个。Graph replay 与同一 Triton eager 的 logits 逐位一致，但这不自动证明它与原 loop 路由一致。

| 模型 | Total Parameters | 激活的 Transformer 矩阵参数/token | T128 理想矩阵 GFLOPs/text |
| --- | ---: | ---: | ---: |
| D1 | 108,894,724 | 84,934,656 | 22.347258 |
| N1 | 94,729,732 | 70,778,880 | 18.723379 |
| A E2 Top-1 | 108,903,952 | 70,788,096 | 18.725738 |
| N768（pilot） | 87,647,236 | 63,700,992 | 16.911440 |
| E4 Top-1（早停 pilot） | 108,913,180 | 63,719,424 | 16.916158 |

A 总参数增加 9,228（约 0.0085%）；激活参数指标包含 attention/FFN/router 矩阵，不含共享 embedding 表全部参数、LN 和 attention bias。A 另有每 token 激活 FFN/router bias 36,876；CLS 分类头按样本计算。所有专家权重均驻留，激活更少不等于存储模型更小；一个 Batch 的不同 token 合起来仍可使用所有专家。

{flop}

矩阵 FLOPs 不包含 softmax、GELU、归一化、索引、拷贝或同步。上表执行 FLOPs 进一步计入 expert tile 补齐；这是矩阵形状统计，**不是硬件指令计数器**。padding token 仍参与本项 MoE 实验，服务的长度分桶节省另行统计。原 PyTorch grouped_mm 的 fallback、BMM 容量浪费未包装成原生 grouped GEMM 成果；这里的真正分组执行来自已实际运行的 Triton kernels。

## 6. 四专家与 Narrow-768 pilot

{pilot}

两者复用 D0、原训练子集、teacher logits、冻结范围和学习率等；E4 重新分区、router 校准并使用原负载均衡策略。E4 在连续四个 50-step 窗口存在 expert fraction < 0.1/E=2.5% 后，在 **200 步**触发原停止条件；部分 expert 为零负载。N768 完成 500 步。因此二者以及原 D1 500-step pilot 的准确率只可作描述，**不能作为更新预算匹配的质量优劣结论**。原 pilot_summary 中名为 matched-500-update 的参考仅适用于完成 500 步的模型，本报告明确更正其适用范围，原始文件保留。

不开展 E4 正式训练，也未训练 E4 Top-2。原因是塌缩和当前最佳部署路线已明显优于 MoE，而非断言 E4 表达能力不足。后续可独立研究 router 初始化、均衡系数和 warmup，但应新建实验，继续沿用停止条件。

## 7. 本机推理服务

FastAPI HTTP 前端仅监听 `127.0.0.1`，使用本地 tokenizer；通过 JSON stdin/stdout 交给保持原 WFP 网络阻断的独立 GPU worker。单 GPU worker 串行执行，服务负责有界请求队列、动态合批、length buckets 32/64/128、最大 Batch 32、0/2 ms 等待上限；包含 422/429/503/504、health/metrics、日志、超时和 EOF 关闭账本。

每个服务启动先预热 B1..32 × T32/64/128 共 96 个 shape，并将首请求/构建成本单独保存。服务测试是 **本机 closed-loop**，并发 1/8/32、每配置 3 轮×1,024 请求；静态 Batch 的 `texts/request` 为 8/32，requests/s 与 texts/s 不混用。各配置使用相同文本索引和随机种子，完整 Validation HTTP 路径准确率如下：

{http_quality}

{service}

![服务吞吐与尾延迟](stage2_figures/service_scaling.png)

{components}

以上分量单位均为 ms。不同请求可共享同一 GPU Batch；原始 benchmark 按唯一 batch_id 去重累计 model time、H2D/D2H 和执行 token，不能把每个请求的共享 model time 相加作为 GPU 利用率。max_wait 设置的是主动等批的目标截止时间，不是实际墙钟等待的硬保证：线程唤醒、OS 调度和 GPU 积压会另加延迟。2ms 配置在并发1时仍观察到约5ms的 Queue P50；这与线程等待超时后的调度开销相符，但没有用内核调度跟踪单独证实原因。零等待配置消除了这项人为等批。静态 Batch 比较有客户端一次提交多条文本的假设，不能冒充每个请求一条文本的同一体验。

可归因的同引擎并发32对照：只加入动态合批（仍固定T128），吞吐从 {direct['texts_s']:.1f} 提高到 {service_row('dynamic128',32)['texts_s']:.1f} texts/s；同样2ms等待下再加入长度分桶，达到 {service_row('dynamic_bucket',32)['texts_s']:.1f} texts/s，执行token从128降到 {deployment['executed_tokens_per_text']:.2f}/text。零等待与2ms分桶方案的吞吐均值差距仅约 {(deployment['texts_s']/service_row('dynamic_bucket',32)['texts_s']-1)*100:.2f}%，不宣称统计显著；选择规则是验证合格后并发32均值吞吐最大，并另外报告单请求取舍。三轮范围保存在CSV/JSON。各模式依次启动，模式内轮换并发顺序，未做跨模式随机交错，笔记本变频和时间漂移仍是限制。

GPU 利用率和显存由外部 nvidia-smi 每 2 秒采样，逐配置观测值与样本数见 service CSV/JSON；短 cell 的采样稀疏，不能据此给出精确 kernel utilization。该服务具备可复现部署实验所需的基本工程能力，未验证认证、多机、长期运行、开放流量或生产 SLA。

交付前另用冻结后的 `scripts/serve_stage2.ps1` 实际启动服务，完成256次本机请求、零错误，并验证限时自动关闭和账本释放；该启动检查不加入正式性能统计。客户端参数校验失败和早期短时服务到期后的连接失败日志也保留，没有重跑Test或修改模型。

## 8. 冻结后的独立 Test

冻结文件为 `outputs/stage2_20261207/final_configuration_freeze.json`，包含权重、ONNX、代码 hash、选定服务模式及所有 Test 对照。读取 Test 前写入独占启动标记；本轮只有一次 Test 评测，结果后不重新选择超参数。

{test}

以下仅分析该次评测保存的logits，没有重新读取Test数据或重新选择配置；跨精度行不是同精度数值门槛。MoE的Test logits逐位相等也不能代替路由轨迹检查，本轮严格路由检查覆盖的是Validation与实际测速输入。

{test_agreement}

{bucket_limit}

逐类 precision/recall、混淆矩阵和 Macro-F1 在结果 JSON。单 seed、同一台笔记本、单数据集的结论不能直接外推为跨硬件/跨任务优势；验证集小幅准确率差异也不能当作统计显著提升。

## 9. 兼容性、失败记录与未完成事项

| 路线 | 实际状态 | 原因／限制 |
| --- | --- | --- |
| TensorRT-RTX FP16 | 已运行、全验证、正式测速与服务 | Windows/SM120 可用；具体 CUDA DLL/版本见环境文档 |
| ONNX Runtime CUDA | 已运行并核实 GPU placement | FP16 比候选慢；INT8 CPU fallback 淘汰 |
| torch.compile | 已运行 fullgraph/固定 shape | 比最佳图执行与 TRT 慢；没有宣称动态 MoE 编译成功 |
| CUDA Graph | Dense/Narrow/MoE 均实际运行 | MoE B1 原路由门槛失败，固定 shape 需各自图 |
| vLLM Serving | 未运行；有 local direct-CLS adapter 与 CPU tests | Windows 原生官方不支持，WSL 列表被权限拒绝；未绕过 |
| Triton Windows | 实际 GPU kernels 与 grouped dispatch | TinyCC DLL relocation 失败，隔离 LLVM-MinGW 修复 |
| FlashInfer/CUTLASS/CuTe | 调研，未运行 | 平台/语义/成本不适合作为本轮首选 |
| INT8 | 实际校准、转换与 GPU 验证；未选 | 准确率 93.5167%，超门槛 |
| E4 formal / HDC 融合 | 未做 | E4 collapse；当前证据更支持 Narrow 工业推理路线 |

没有改动安全审批或放行未知遥测。管理员配置的专用 Python 网络阻断继续生效；普通 HTTP 前端仅使用 loopback。此前未知遥测拒绝没有足够日志确定目标/载荷，本轮不能声称已找出那个历史外联组件。官方 opt-out、本地缓存、独立进程隔离和实际离线运行解决了当前可执行性。

## 10. 预算、复现与下一步

上一阶段 {elapsed(12763.999961335514)}；本阶段实际累计 **{elapsed(r['stage2_charged_seconds'])}**；总计 **{elapsed(r['budget']['charged_seconds'])}**；六小时预算剩余 **{elapsed(r['remaining_seconds'])}**。失败、构建、warmup、服务 worker 空闲等 GPU 作业生命周期均按原账本保守计费，没有重置预算或购买算力。CPU 调研/转换不计 GPU 作业时间。

工程提交：`46ebebb`（引擎、MoE kernel、服务、测试及隔离环境），`80ec538`（真实服务验证与客户端修复），`e2c5a76`（重复评测、有界服务及配置冻结），`5b04990`（启动和输入形状说明，也是冻结时commit）。报告提交见 `git log`。本报告及 CSV/JSON/图表入 Git，原始每次运行的 identity、hash、latencies、checkpoint、日志留在本工作目录 `outputs/stage2_20261207`，历史实验未覆盖。

复现入口见 [操作说明](stage2_reproduction_20261207.md)、[环境说明](stage2_environment_20261207.md)、[服务说明](../serving_stage2/README.md)。离线安装缓存的复建脚本已做静态/元数据检查，未宣称在全新系统完成重新安装验证。

CPU验证共40项：MoE kernel合约、调度/HTTP、worker截止时间、vLLM adapter合约32项，加INT8图折叠与等价性8项；实际GPU正确性和HTTP全Validation验证另行记录。保护的原六个训练/模型源文件相对上一阶段提交无改动。

建议优先保留 N1 + TensorRT-RTX + 本机批处理服务作为部署成果；MoE 作为独立的 GPU 执行研究成果。下一步若研究 HDC，先做 Early Exit + Narrow，并把端到端调度及动态 batch compaction 的成本纳入；不要直接叠加 Attention Routing。只有 MoE 的质量、同路由门槛及相对强引擎基线的收益进一步成立，才投入 Early Exit + MoE。vLLM 的下一条件是用户环境能正常访问获准的 Linux/WSL 与 GPU，届时使用已交付 adapter 验证，不能把当前准备工作写成部署成功。
'''
    (DOC/"stage2_results_20261207.md").write_text(text,encoding="utf-8")
    interview=f'''# 技术成果与面试证据清单

本清单截至 2026-12-07；不直接修改简历。每项量化结论以 [完整报告](stage2_results_20261207.md)、[机器可读结果](stage2_results_20261207.json) 和原始运行记录为依据。

## 可以使用的真实成果

| 技术 | 实际完成 | 可核验证据／限制 |
| --- | --- | --- |
| TensorRT-RTX | 异构 Narrow BERT ONNX 转换、强类型 FP16、动态 profile、非默认 CUDA stream、引擎缓存、分类服务 | 同权重 N1 B32/T128 相对 FP16 CUDA Graph，P50 下降 {(1-narrow_gain['paired_ratio_means']['p50_ms'])*100:.2f}%，吞吐提升 {(narrow_gain['paired_ratio_means']['throughput_texts_per_second']-1)*100:.2f}%；不是对比低效 Eager 得到的数字 |
| ONNX Runtime CUDA | CUDA EP、GPU IOBinding、stream ordering、operator placement 核验 | 完整 Validation 准确率与误差记录；有真实运行，但性能未胜出 |
| Quantization | 训练集校准 INT8 W8A8、QDQ、per-channel weight、INT32 bias 常量折叠 | CPU 等价性和 GPU 验证成功；准确率不合格，不能写成量化上线收益 |
| CUDA Graph | Dense/Narrow 固定 shape，MoE 图内实时路由与 GPU packing | MoE B32 路由证据见报告；B1 不满足原路由门槛 |
| Triton Kernel / grouped GEMM | 从成熟 vLLM 源码适配非门控 GELU MoE，GPU counts/offsets/packing，避免主机读取计数 | 相对原 Packed MoE，B32 P50 下降 {(1-moe_self['paired_ratio_means']['p50_ms'])*100:.2f}%；准确标注源码改编，不称从零设计工业 kernel |
| torch.compile | 在当前 Windows/SM120 上实际运行固定 shape fullgraph | 已评测但不是最佳后端；不能泛称编译一定加速 |
| Dynamic Batching / Inference Serving | FastAPI、限长/限队列、length buckets、0/2ms coalescing、单 GPU worker、loopback HTTP 基准 | 3×1024 请求、多并发、纯模型与端到端延迟分别统计；不是互联网生产部署 |
| 性能诊断 | Router/dispatch 微基准、CPU-GPU 同步分析、框架 placement、显存/功耗/温度采样 | 未取得完整 CUPTI/Nsight kernel trace；不能写成已完成 Nsight 优化 |

## 候选简历表述（选择后再使用）

- 将已训练的逐层异构 BERT 分类器转换为 TensorRT-RTX FP16 引擎，保持约 95% Validation Accuracy；在 RTX 5050 Laptop、Batch 32、长度 128 下，相对同权重同精度 CUDA Graph，P50 降低 {(1-narrow_gain['paired_ratio_means']['p50_ms'])*100:.2f}%，通过五轮重复评测。
- 在固定总参数预算 MoE 中改编成熟 Triton grouped GEMM 与 GPU token packing，消除主机 expert-count 读取，使整模型支持实时路由 CUDA Graph；相对原 Packed MoE，Batch 32 P50 降低 {(1-moe_self['paired_ratio_means']['p50_ms'])*100:.2f}%。B1 路由不一致，不作为同语义成果。
- 构建本地 FastAPI 分类推理服务，支持有界队列、动态合批和长度分桶，分离 HTTP、排队、tokenizer、数据传输与 GPU 时间；在并发32、每请求一条文本的三轮评测中达到 **{deployment['texts_s']:.0f} texts/s**，相对同引擎固定长度逐请求服务吞吐为 **{deployment['texts_s']/direct['texts_s']:.2f} 倍**、P50 从 **{direct['p50_ms']:.2f}ms 降至 {deployment['p50_ms']:.2f}ms**，测压零错误。单请求 P50 {single['p50_ms']:.2f}ms，冻结后的 Test Accuracy {final_accuracy*100:.2f}%。限定为该本机负载，不能混用静态多文本请求或声称生产SLA。

## 面试追问与回答要点

1. **为什么没有直接换成标准 BertForSequenceClassification？** 原项目分类器使用 final CLS→linear，标准 pooler 会增加 dense+tanh；N1 还存在前后层 FFN width 不同。必须严格加载权重并检查数值，不能只改 config 名称。
2. **怎样保证引擎真正跑 GPU？** ORT 读取 profiler 的 provider placement，拒绝浮点模型算子 CPU fallback；用 CUDA IOBinding，处理 producer/consumer streams 和 tensor 生命周期。GPU 可见、加载 CUDA provider，不等于全部计算就在 GPU。
3. **为什么低 FLOPs 的 MoE 以前更慢？** 主机读取 expert counts 导致同步，dynamic gather/scatter 和小 GEMM 效率不足。新实现保留 counts/offsets 在 GPU，按专家分组执行，并用 CUDA Graph 减少逐 kernel 的 CPU 提交开销。
4. **为什么要检查路由而不只比较预测？** 上游浮点差异可能改变下游 argmax 专家。B1 预测一致却发生路由分歧，按预定门槛排除，不能为速度结果放宽要求。
5. **CUDA Graph 如何支持动态路由？** 图的最大缓冲区和启动网格固定，GPU 数据中的 counts/offsets/ids 每次重算；kernel 在设备端按有效 tile 执行。图不是缓存某批样本的 expert 选择。
6. **和 vLLM 有什么关系？** 实际复用了并适配 vLLM 的 Apache-2.0 Triton 算子源码；vLLM Pooling/分类服务只完成 adapter 和 CPU 合约测试，Linux/WSL 环境未打通。没有 PagedAttention、KV cache 或 speculative decoding 成果。
7. **等参数的定义是什么？** 保留专家总 FFN 矩阵权重，加 Router 后 A 增加 9,228 参数、约 0.0085%；给出实际参数总量。每 token 激活矩阵参数减少，不代表 GPU 不需要存储所有 experts。
8. **为什么 INT8 没上线？** 从训练数据校准，真实 GPU 验证 Accuracy 93.5167%，违反 1pp 门槛；保留转换与性能限制证据，FP16 是本轮更可靠方案。
9. **动态合批为什么可能增加延迟？** 需要等待更多请求，还存在 GPU backlog；2ms 是调度器的目标截止时间，不是墙钟硬上限，线程唤醒也会超时。并发和服务分布决定收益，分别比较 0ms、2ms、direct 和 static batch。
10. **如何避免把 padding 收益归于 MoE？** MoE 主实验固定 T128/compute_all；服务单独对比无分桶与分桶，并统计执行 token 数。tile 补齐 FLOPs 又独立记录。
11. **如何防止数据泄露或 Test 调参？** 权重和数据全部本地；GPU worker 网络阻断，HTTP 前端仅 loopback；校准 train、选型 validation、冻结 hash 后一次 Test。日志不记录原始请求文本。
12. **为什么没有直接叠加 HDC 所有机制？** 更复杂的路由会破坏静态图和引擎融合，并增加调度成本。先确认独立机制的质量与强基线性能；当前部署证据支持 Narrow，后续优先 Early Exit + Narrow。

## 暂时不适合写入简历的说法

- “已部署 vLLM 分类服务”“用 PagedAttention 加速 BERT 分类”。
- “FlashInfer/CUTLASS 已优化”“自研完整 CUDA 推理框架”。
- “INT8 在保持精度下成功上线”“四专家比同预算 Narrow 更准确”。E4 200 步早停，N768 500 步，不能这么比较。
- “MoE 所有 Batch 均同语义加速”“严格零额外参数”“FLOPs 减少等于实际延迟减少”。
- “生产级高可用服务”“满足外网 SLA”“跨硬件普遍优于 Dense”。本轮是受控本机部署验证。
- “长度分桶在所有输入上均通过数值容差”。它在Validation通过，但独立Test出现容差超界；质量门槛通过、性能结果真实，不等于数值合同已经完全满足。
'''
    (DOC/"stage2_interview_evidence_20261207.md").write_text(interview,encoding="utf-8")


if __name__=="__main__":main()
