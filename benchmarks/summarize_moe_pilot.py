"""Recompute completed pilot evidence on CPU; never train or inspect test labels."""
import json
from pathlib import Path
import numpy as np
import torch
from benchmarks.moe_protocol import ROOT,read_json,write_json,file_hash,classification_metrics,load_data


def paired_bootstrap(a,b,labels,seed=42,repeats=10000):
    delta=(a.argmax(-1)==labels).to(torch.int8)-(b.argmax(-1)==labels).to(torch.int8)
    counts=torch.bincount(delta.long()+1,minlength=3).numpy()
    samples=np.random.default_rng(seed).multinomial(len(delta),counts/len(delta),size=repeats)
    changes=(samples[:,2]-samples[:,0])/len(delta)*100
    return {"difference_pp":float(delta.float().mean())*100,
        "paired_bootstrap_95_percentile_ci_pp":np.quantile(changes,[.025,.975]).tolist(),
        "correct_to_incorrect":int(counts[0]),"incorrect_to_correct":int(counts[2]),
        "resamples":repeats,"scope":"fixed validation predictions; not training-seed uncertainty"}


def main():
    torch.set_num_threads(4)
    cfg=read_json(ROOT/"configs/moe_agnews_20261205.json");out=ROOT/cfg["output_root"]
    source=Path(cfg["source_run"])
    labels=load_data(source)["validation"]["labels"]
    logits={"D0":torch.load(out/"teacher_validation_logits.pt",weights_only=True,map_location="cpu")}
    results={"D0":classification_metrics(logits["D0"],labels)}
    checkpoints={}
    for variant in ["D1","N1","A"]:
        logits[variant]=torch.load(out/"pilot"/variant/"best_validation_logits.pt",weights_only=True,map_location="cpu")
        results[variant]=classification_metrics(logits[variant],labels)
        saved=read_json(out/"pilot"/variant/"complete.json")
        assert results[variant]["correct"]==saved["best_validation"]["correct"]
        checkpoints[variant]={"path":saved["checkpoint"],"sha256":file_hash(saved["checkpoint"])}
    progress=[json.loads(line) for line in (out/"progress.jsonl").read_text().splitlines()]
    windows=[r for r in progress if r["event"]=="training_progress" and r.get("phase")=="pilot" and r.get("variant")=="A"]
    h,i,t=768,3072,128
    dense=12*(8*t*h*h+4*t*t*h+4*t*h*i)+2*h*4
    moe=dense-6*4*t*h*i*.5+6*2*t*h*2
    narrow=dense-6*4*t*h*i*.5
    summary={"status":read_json(out/"execution_blocked.json"),
        "experiment":"completed pilot only; no formal selected epoch or inference result",
        "split":"validation","samples":len(labels),"train_examples_per_variant":16000,
        "optimizer_updates_per_variant":500,"seed":42,"test_used":False,
        "validation_metrics":results,"paired_accuracy_comparisons":{"A_minus_"+v:paired_bootstrap(logits["A"],logits[v],labels) for v in ["D0","D1","N1"]},
        "prepare":read_json(out/"prepare_complete.json"),"smoke":read_json(out/"smoke_complete.json"),
        "pilot_gate":read_json(out/"pilot_gate.json"),"checkpoints":checkpoints,
        "last_training_50_step_load":windows[-1]["expert_load"],
        "minimum_50_step_expert_fraction":min(x for r in windows for layer in r["expert_load"] for x in layer),
        "flops_formula":{"dense":dense,"moe":moe,"narrow":narrow,"moe_reduction":1-moe/dense,
            "scope":"T128 fixed padding; MAC=2; loop ideal actual matrix shapes; NOT measured runtime/GPU profiler; dispatch elementwise excluded"},
        "budget":read_json(out/"gpu_budget.json"),
        "identities":{"source_checkpoint_sha256":file_hash(source/"stage1_best.pt"),"source_data_sha256":file_hash(source/"data.pt"),
            "train_manifest_sha256":file_hash(out/"manifest.json")}}
    assert summary["identities"]["source_checkpoint_sha256"]==cfg["source_checkpoint_sha256"]
    assert summary["identities"]["source_data_sha256"]==cfg["source_data_sha256"]
    target=ROOT/"docs/moe_pilot_results_20261206.json";write_json(target,summary)
    print(json.dumps({"saved":str(target),"metrics":{k:v["accuracy"] for k,v in results.items()},
        "comparisons":summary["paired_accuracy_comparisons"],"flops":summary["flops_formula"],
        "minimum_50_step_expert_fraction":summary["minimum_50_step_expert_fraction"],"last_load":summary["last_training_50_step_load"]},indent=2))


if __name__=="__main__":main()
