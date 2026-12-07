"""Padding-only validation, and a single held-out evaluation after a file freeze."""
import argparse
import gc
import json
from pathlib import Path
import torch
from benchmarks.stage2_common import OUT, BASE, setup, run_identity, budget, validation
from benchmarks.stage2_backends import create_backend
from benchmarks.moe_protocol import read_json, write_json, file_hash, classification_metrics


@torch.inference_mode()
def infer(case, data, clock, buckets=False):
    variant, engine, precision = case.split(":")
    ids, mask = data["input_ids"], data["attention_mask"]
    outputs=torch.empty((len(ids),4), dtype=torch.float32)
    first_ids, first_mask = ids[:32].contiguous().cuda(), mask[:32].contiguous().cuda()
    backend=create_backend(variant,engine,precision,first_ids,first_mask,OUT/"artifacts")
    shapes={}
    if buckets:
        lengths=mask.sum(-1)
        groups=[torch.where((lengths>low)&(lengths<=high))[0] for low,high in ((0,32),(32,64),(64,128))]
    else:
        groups=[torch.arange(len(ids))]
    for group_idx, group in enumerate(groups):
        length=(32,64,128)[group_idx] if buckets else 128
        for start in range(0,len(group),32):
            index=group[start:start+32]
            x=ids[index,:length].contiguous().cuda()
            m=mask[index,:length].contiguous().cuda()
            actual=len(x)
            if actual<32:
                x=torch.cat([x,x[:1].expand(32-actual,-1)])
                m=torch.cat([m,m[:1].expand(32-actual,-1)])
            outputs[index]=backend(x,m)[:actual].float().cpu()
            key=f"32x{length}"
            shapes[key]=shapes.get(key,0)+1
            clock.tick()
    metadata=dict(backend.metadata)
    backend.close(); del backend
    gc.collect();torch.cuda.empty_cache()
    return outputs,{"metrics":classification_metrics(outputs,data["labels"]),
        "finite":bool(torch.isfinite(outputs).all()),"shapes":shapes,"metadata":metadata}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("buckets","test"),required=True)
    p.add_argument("--case",default="N1:tensorrt_rtx:fp16")
    args=p.parse_args()
    folder=run_identity("evaluate_"+args.phase,vars(args))
    with budget("evaluate_"+args.phase) as clock:
        cfg,base,source=setup()
        if args.phase=="buckets":
            data=validation()
            fixed,fixed_report=infer(args.case,data,clock)
            bucketed,bucket_report=infer(args.case,data,clock,buckets=True)
            result={"case":args.case,"fixed":fixed_report,"bucketed":bucket_report,
                "max_abs_error":float((bucketed-fixed).abs().max()),
                "prediction_disagreements":int((fixed.argmax(-1)!=bucketed.argmax(-1)).sum()),
                "prediction_agreement":float((fixed.argmax(-1)==bucketed.argmax(-1)).float().mean()),
                "same_precision_numerical_check":bool(torch.allclose(fixed,bucketed,atol=.02,rtol=.01)),
                "quality_gate":bucket_report["finite"] and bucket_report["metrics"]["accuracy"]>=.9405,
                "folder":str(folder),"test_used":False}
            torch.save({"fixed":fixed,"bucketed":bucketed},folder/"logits.pt")
            write_json(folder/"summary.json",result)
            write_json(OUT/"bucket_validation_latest.json",result)
        else:
            freeze_path=OUT/"final_configuration_freeze.json"
            freeze=read_json(freeze_path)
            if freeze["selection_split"]!="validation":raise RuntimeError("Invalid freeze")
            for name,digest in freeze["asset_sha256"].items():
                if file_hash(Path(name))!=digest:raise RuntimeError("Frozen asset changed: "+name)
            # Exclusive marker created BEFORE accessing Test; a failed attempt is
            # visible and must be inspected, not silently rerun or tuned away.
            with (OUT/"test_evaluation_started.json").open("x",encoding="utf-8") as f:
                json.dump({"folder":str(folder),"freeze_sha256":file_hash(freeze_path)},f)
            raw=torch.load(source/"data.pt",map_location="cpu",mmap=True,weights_only=True)
            data={k:v for k,v in raw["test"].items() if torch.is_tensor(v)}
            results={}
            for case in freeze["test_cases"]:
                values,report=infer(case,data,clock)
                torch.save(values,folder/(case.replace(":","_")+".pt"))
                results[case]=report
                write_json(folder/"results.json",results)
            case=freeze["deployment_case"]
            if freeze["buckets"] != [128]:
                values,report=infer(case,data,clock,buckets=True)
                torch.save(values,folder/"deployment_bucketed.pt")
                results[case+":bucketed"]=report
            write_json(folder/"results.json",results)
            result={"folder":str(folder),"freeze_sha256":file_hash(freeze_path),
                "samples":len(data["labels"]),"results":results,"test_used":True,
                "post_test_tuning":False}
            write_json(OUT/"heldout_test_final.json",result)
            write_json(folder/"summary.json",result)
        print(json.dumps({"phase":args.phase,"folder":str(folder)}),flush=True)


if __name__=="__main__":main()
