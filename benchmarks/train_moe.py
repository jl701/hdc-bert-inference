"""Bounded paired fine-tuning; official test data is never used for selection."""
import argparse
import gc
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from benchmarks.moe_conversion import load_variant
from benchmarks.moe_protocol import (context,load_data,read_json,write_json,log,
    minibatches,autocast,GpuBudget,save_state,evaluate,seed_all)


def optimizer_for(model,cfg,total_steps):
    groups={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        router=".router." in name
        decay=not (name.endswith((".bias",".b1",".b2")) or ".norm." in name)
        key=(router,decay)
        groups.setdefault(key,[]).append(p)
    optimizer=torch.optim.AdamW([{"params":p,"lr":cfg["router_learning_rate"] if router else cfg["learning_rate"],
        "weight_decay":cfg["weight_decay"] if decay else 0.} for (router,decay),p in groups.items()])
    warmup=max(1,int(total_steps*cfg["warmup_ratio"]))
    def schedule(step):
        return step/warmup if step<warmup else max(0.,(total_steps-step)/max(1,total_steps-warmup))
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)


def training_loss(logits,labels,teacher,balance,cfg):
    ce=F.cross_entropy(logits.float(),labels)
    t=cfg["temperature"]
    kd=F.kl_div(F.log_softmax(logits.float()/t,dim=-1),F.softmax(teacher.float()/t,dim=-1),reduction="batchmean")*t*t
    return ce+cfg["distillation_weight"]*kd+cfg["balance_weight"]*balance,ce,kd


def resource_smoke(cfg,out,source,budget):
    if (out/"smoke_complete.json").exists():return
    data=load_data(source);teacher=torch.load(out/"teacher_train_logits.pt",weights_only=True)
    results=[]
    for variant in ["D1","N1","A"]:
        seed_all(cfg["seed"]);model=load_variant(cfg,out,source,variant).cuda()
        model.configure_training();optimizer,scheduler=optimizer_for(model,cfg,20)
        torch.cuda.reset_peak_memory_stats();times=[]
        for step in range(12):
            idx=list(range(step*32,(step+1)*32));batch={k:data["train"][k][idx].cuda() for k in ["input_ids","attention_mask","labels"]}
            torch.cuda.synchronize();start=time.perf_counter()
            with autocast():
                logits,aux,_=model(batch["input_ids"],batch["attention_mask"],auxiliary=True)
                loss,_,_=training_loss(logits,batch["labels"],teacher[idx].cuda(),aux,cfg)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg["gradient_clip"])
            if variant=="A" and step==0:
                assert all(model.bert.encoder.layer[i].ffn.router.weight.grad.abs().sum()>0 for i in cfg["layers"])
            optimizer.step();scheduler.step();torch.cuda.synchronize();times.append(time.perf_counter()-start);budget.tick()
        record={"variant":variant,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
                "total_parameters":sum(p.numel() for p in model.parameters()),"steady_seconds_per_step":float(np.mean(times[3:])),
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"finite_loss":bool(torch.isfinite(loss))}
        results.append(record);log(out,"resource_smoke",**record)
        del model,optimizer,scheduler,logits,loss,aux;gc.collect();torch.cuda.empty_cache()
    write_json(out/"smoke_complete.json",{"batch_size":32,"training_precision":"bfloat16 autocast / FP32 master", "records":results,
        "scope":"resource/gradient smoke; updated smoke weights discarded"})


def train_variant(cfg,out,source,variant,phase,budget):
    folder=out/phase/variant;folder.mkdir(parents=True,exist_ok=True)
    complete=folder/"complete.json"
    if complete.exists():return read_json(complete)
    data=load_data(source);indices_info=read_json(out/"indices.json")
    train_indices=indices_info["pilot_train"] if phase=="pilot" else list(range(len(data["train"]["labels"])))
    epochs=cfg["pilot_epochs"] if phase=="pilot" else cfg["full_epochs"]
    steps_per_epoch=(len(train_indices)+cfg["train_batch_size"]-1)//cfg["train_batch_size"]
    teacher=torch.load(out/"teacher_train_logits.pt",weights_only=True,mmap=True)
    seed_all(cfg["seed"]);model=load_variant(cfg,out,source,variant).cuda();model.configure_training()
    optimizer,scheduler=optimizer_for(model,cfg,epochs*steps_per_epoch)
    start_epoch=0;history=[];best=None;best_epoch=None
    resume=folder/"resume.pt"
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"])
        start_epoch=state["next_epoch"];history=state["history"];best=state["best"];best_epoch=state["best_epoch"]
        torch.set_rng_state(state["rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state;log(out,"epoch_resume",variant=variant,phase=phase,next_epoch=start_epoch+1)
    log(out,"training_start",variant=variant,phase=phase,examples=len(train_indices),epochs=epochs,
        total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    collapse_windows=0;collapse_flag=False
    for epoch in range(start_epoch,epochs):
        model.configure_training();rng=np.random.default_rng(cfg["seed"]+1000+epoch)
        order=np.asarray(train_indices)[rng.permutation(len(train_indices))].tolist()
        start=time.perf_counter();running=torch.zeros(4,device="cuda");load_window=None
        if variant=="A":load_window=torch.zeros(len(cfg["layers"]),cfg["experts"],device="cuda")
        for step,(idx,batch) in enumerate(minibatches(data["train"],order,cfg["train_batch_size"])):
            with autocast():
                logits,balance,_=model(batch["input_ids"],batch["attention_mask"],auxiliary=True)
                loss,ce,kd=training_loss(logits,batch["labels"],teacher[idx].cuda(),balance,cfg)
            if not bool(torch.isfinite(loss)):raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg["gradient_clip"])
            if not bool(torch.isfinite(grad)):raise RuntimeError("Nonfinite gradient")
            optimizer.step();scheduler.step()
            try:
                budget.tick()
            except RuntimeError:
                save_state(model,folder/"budget_stop.pt")
                write_json(folder/"budget_stop.json",{"epoch":epoch+1,"step":step+1,
                    "resume_policy":"inspection required; previous epoch resume remains unchanged"})
                raise
            running+=torch.stack([loss.detach(),ce.detach(),kd.detach(),balance.detach()])
            if load_window is not None:
                load_window+=torch.stack([model.bert.encoder.layer[i].ffn.last_load for i in cfg["layers"]])
            if (step+1)%50==0 or step+1==steps_per_epoch:
                record={"variant":variant,"phase":phase,"epoch":epoch+1,"step":step+1,"steps":steps_per_epoch,
                        "mean_losses":(running/(step+1)).tolist(),"seconds":time.perf_counter()-start}
                if load_window is not None:
                    window_steps=50 if (step+1)%50==0 else (step+1)%50
                    fractions=(load_window/window_steps).cpu();record["expert_load"]=fractions.tolist()
                    starved=bool((fractions<.1/cfg["experts"]).any())
                    collapse_windows=collapse_windows+1 if starved else 0
                    load_window.zero_()
                    if collapse_windows>=4:
                        collapse_flag=True
                        save_state(model,folder/"collapse_checkpoint.pt")
                        write_json(folder/"collapse.json",record)
                        log(out,"persistent_expert_starvation",**record)
                        break
                log(out,"training_progress",**record)
        validation,values=evaluate(model,data["validation"],batch_size=cfg["train_batch_size"],budget=budget)
        epoch_record={"epoch":epoch+1,"steps":step+1,"training_seconds":time.perf_counter()-start,
                      "mean_losses":(running/(step+1)).tolist(),"validation":validation,"collapse":collapse_flag}
        history.append(epoch_record)
        if best is None or (validation["accuracy"],-validation["ce"])>(best["accuracy"],-best["ce"]):
            best=validation;best_epoch=epoch+1;save_state(model,folder/"best.pt")
            torch.save(values,folder/"best_validation_logits.pt")
        write_json(folder/"history.json",history)
        tmp=resume.with_suffix(".tmp")
        torch.save({"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"next_epoch":epoch+1,
            "history":history,"best":best,"best_epoch":best_epoch,"rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all()},tmp)
        tmp.replace(resume)
        log(out,"epoch_complete",variant=variant,phase=phase,**epoch_record)
        if collapse_flag:break
    result={"variant":variant,"phase":phase,"best_validation":best,"selected_epoch":best_epoch,
            "epochs_completed":len(history),"collapse":collapse_flag,"checkpoint":str(folder/"best.pt"),
            "test_used":False,"updates":[x["steps"] for x in history]}
    write_json(complete,result)
    del model,optimizer,scheduler,teacher;gc.collect();torch.cuda.empty_cache()
    return result


def run_phase(cfg,out,source,phase,budget):
    if not (out/"prepare_complete.json").exists():raise RuntimeError("Run conversion preparation first")
    if phase=="smoke":return resource_smoke(cfg,out,source,budget)
    if not (out/"smoke_complete.json").exists():raise RuntimeError("Run resource smoke before training")
    if phase=="selected":
        gate=read_json(out/"pilot_gate.json")
        if not gate["moe_promoted"]:raise RuntimeError("Pilot did not meet promotion criterion; no full training")
    results={v:train_variant(cfg,out,source,v,phase,budget) for v in ["D1","N1","A"]}
    dense=read_json(out/"dense_baseline_validation.json")["accuracy"]
    if phase=="pilot":
        a=results["A"];promoted=(not a["collapse"] and a["best_validation"]["accuracy"]>=dense-cfg["pilot_max_accuracy_drop"])
        gate={"moe_promoted":promoted,"threshold":dense-cfg["pilot_max_accuracy_drop"],"results":results}
        write_json(out/"pilot_gate.json",gate);log(out,"pilot_gate",**gate)
    else:
        result={"threshold":dense-cfg["final_max_accuracy_drop"],"results":results,
                "moe_quality_goal_met":not results["A"]["collapse"] and results["A"]["best_validation"]["accuracy"]>=dense-cfg["final_max_accuracy_drop"]}
        write_json(out/"selected_summary.json",result);log(out,"selected_complete",**result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/moe_agnews_20261205.json")
    parser.add_argument("--phase",choices=["smoke","pilot","selected"],required=True);args=parser.parse_args()
    cfg,out,source=context(args.config)
    with GpuBudget(out,cfg["gpu_budget_seconds"],args.phase) as budget:run_phase(cfg,out,source,args.phase,budget)


if __name__=="__main__":main()
