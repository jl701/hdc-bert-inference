"""Training-only partition selection, expert initialization and router calibration."""
import argparse
import gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from models.moe_bert import build_model
from models.fixed_budget_moe import SparseFFN
from benchmarks.moe_protocol import (context,load_data,stratified,minibatches,autocast,
    GpuBudget,write_json,read_json,log,save_state,evaluate,seed_all)


def balanced_partition(weight, experts, seed, iterations=12):
    vectors=F.normalize(weight.float().cpu(),dim=1)
    n=len(vectors); capacity=n//experts
    if n%experts: raise ValueError("Expert widths must be equal")
    g=torch.Generator().manual_seed(seed)
    centers=vectors[torch.randperm(n,generator=g)[:experts]].clone()
    for _ in range(iterations):
        scores=vectors@centers.T
        order=scores.flatten().argsort(descending=True).tolist()
        assigned=[-1]*n; counts=[0]*experts
        for pair in order:
            row,e=divmod(pair,experts)
            if assigned[row]<0 and counts[e]<capacity:
                assigned[row]=e; counts[e]+=1
        assignment=torch.tensor(assigned)
        centers=F.normalize(torch.stack([vectors[assignment==e].mean(0) for e in range(experts)]),dim=1)
    return torch.stack([torch.where(assignment==e)[0] for e in range(experts)])


def layer_linears(state, layer):
    prefix=f"bert.encoder.layer.{layer}."
    w1=state[prefix+"intermediate.dense.weight"]
    w2=state[prefix+"output.dense.weight"]
    up=nn.Linear(w1.shape[1],w1.shape[0]);down=nn.Linear(w2.shape[1],w2.shape[0])
    with torch.no_grad():
        up.weight.copy_(w1);up.bias.copy_(state[prefix+"intermediate.dense.bias"])
        down.weight.copy_(w2);down.bias.copy_(state[prefix+"output.dense.bias"])
    return up,down


def dense_model(cfg,source):
    return build_model(cfg["model_path"],source/"stage1_best.pt",layers=cfg["layers"],attention=cfg["attention"])


def load_variant(cfg,out,source,variant,checkpoint=None,attention=None):
    kind={"D0":"dense","D1":"dense","N1":"narrow","A":"moe"}[variant]
    info=read_json(out/"conversion.json") if kind!="dense" else None
    model=build_model(cfg["model_path"],source/"stage1_best.pt",kind,info,cfg["top_k"],
                      attention or cfg["attention"],cfg["layers"])
    path=checkpoint
    if path is None and kind!="dense": path=out/f"prepared_{kind}.pt"
    if path is not None:
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True,mmap=True),strict=True)
    model.pad_policy=cfg["pad_policy"]
    return model


@torch.no_grad()
def expert_outputs(ffn,x):
    return torch.stack([F.linear(F.gelu(F.linear(x,ffn.w1[e],ffn.b1[e])),ffn.w2[e])
                        for e in range(ffn.experts)],dim=1)


def prepare(cfg,out,source,budget):
    if (out/"prepare_complete.json").exists():
        log(out,"prepare_already_complete");return
    if (out/"conversion.json").exists():
        raise RuntimeError("Partial conversion exists; inspect before rerunning")
    if cfg["experts"]!=2 or cfg["top_k"]!=1:
        raise ValueError("First authorized implementation calibrates E2/k1 only")
    data=load_data(source)
    pilot=stratified(data["train"]["labels"],cfg["pilot_size"],cfg["seed"])
    inside=stratified(data["train"]["labels"][pilot],cfg["calibration_size"],cfg["seed"]+1)
    calibration=[pilot[j] for j in inside]
    valid=stratified(data["validation"]["labels"],cfg["pilot_validation_size"],cfg["seed"]+2)
    write_json(out/"indices.json",{"pilot_train":pilot,"calibration_train":calibration,"pilot_validation":valid})
    model=dense_model(cfg,source).cuda().eval()
    baseline,validation_logits=evaluate(model,data["validation"],budget=budget)
    torch.save(validation_logits,out/"teacher_validation_logits.pt")
    write_json(out/"dense_baseline_validation.json",baseline)
    log(out,"dense_baseline",**baseline)
    if abs(baseline["accuracy"]-.95)>1e-6:
        raise RuntimeError("Dense validation differs from verified 95%; investigate before selection")
    logits=torch.empty(len(data["train"]["labels"]),4)
    with torch.inference_mode():
        for idx,batch in minibatches(data["train"],list(range(len(logits))),cfg["train_batch_size"]):
            with autocast():
                logits[idx]=model(batch["input_ids"],batch["attention_mask"]).float().cpu()
            budget.tick()
            if idx[0]%16000==0:log(out,"teacher_logits",done=idx[-1]+1,total=len(logits))
    torch.save(logits,out/"teacher_train_logits.pt");del logits
    cache=out/"calibration";cache.mkdir(exist_ok=True)
    h=model.bert.config.hidden_size;limit=cfg["calibration_tokens_per_layer"]
    xs={i:np.lib.format.open_memmap(cache/f"x_{i}.npy",mode="w+",dtype="float16",shape=(limit,h)) for i in cfg["layers"]}
    ys={i:np.lib.format.open_memmap(cache/f"y_{i}.npy",mode="w+",dtype="float16",shape=(limit,h)) for i in cfg["layers"]}
    counts={i:0 for i in cfg["layers"]};scores={i:torch.zeros(3072,device="cuda") for i in cfg["layers"]}
    def capture(i):
        def collect(ffn,x,valid):
            n=min(int(valid.sum()),limit-counts[i])
            if n<=0:return
            values=x[valid][:n];activation=F.gelu(ffn.up(values));target=ffn.down(activation)
            start=counts[i];xs[i][start:start+n]=values.cpu().numpy();ys[i][start:start+n]=target.cpu().numpy()
            scores[i]+=activation.abs().sum(0);counts[i]+=n
        return collect
    with torch.inference_mode():
        for _,batch in minibatches(data["train"],calibration,32):
            model(batch["input_ids"],batch["attention_mask"],captures={i:capture(i) for i in cfg["layers"]})
            budget.tick()
    importance={i:(scores[i]/counts[i]*model.bert.encoder.layer[i].ffn.down.weight.norm(dim=0)).cpu() for i in cfg["layers"]}
    for arr in list(xs.values())+list(ys.values()):arr.flush()
    del xs,ys,scores,model;gc.collect();torch.cuda.empty_cache()
    state=torch.load(source/"stage1_best.pt",weights_only=True,mmap=True,map_location="cpu")
    info={"partitions":{},"narrow_indices":{},"layers":{},"teacher_train_compute":"bfloat16",
          "teacher_validation_compute":"float32","calibration_storage":"float16","test_used":False}
    router_states={}
    for i in cfg["layers"]:
        seed_all(cfg["seed"]+i)
        xmap=np.load(cache/f"x_{i}.npy",mmap_mode="r");ymap=np.load(cache/f"y_{i}.npy",mmap_mode="r")
        count=counts[i];up,down=layer_linears(state,i)
        choices={"random":torch.randperm(up.out_features).reshape(cfg["experts"],-1),
                 "balanced":balanced_partition(up.weight,cfg["experts"],cfg["seed"]+i,cfg["clustering_iterations"])}
        errors={}
        with torch.inference_mode():
            for name,part in choices.items():
                f=SparseFFN(up,down,part).cuda().eval();sse=norm=0.
                for start in range(0,min(count,2048),256):
                    x=torch.from_numpy(np.array(xmap[start:start+256])).float().cuda()
                    y=torch.from_numpy(np.array(ymap[start:start+256])).float().cuda()-f.b2
                    outputs=expert_outputs(f,x)
                    sse+=float((outputs-y[:,None]).square().sum(-1).min(-1).values.sum())
                    norm+=float(y.square().sum())
                errors[name]=sse/max(norm,1e-30);del f
        chosen=min(errors,key=errors.get);part=choices[chosen]
        info["partitions"][str(i)]=part.tolist()
        info["narrow_indices"][str(i)]=importance[i].topk(cfg["narrow_width"]).indices.sort().values.tolist()
        f=SparseFFN(up,down,part).cuda()
        for p in f.parameters():p.requires_grad_(False)
        for p in f.router.parameters():p.requires_grad_(True)
        optimizer=torch.optim.AdamW(f.router.parameters(),lr=.001,weight_decay=.01)
        rng=np.random.default_rng(cfg["seed"]+i)
        for step in range(cfg["router_calibration_steps"]):
            idx=rng.integers(0,count,cfg["router_calibration_batch"])
            x=torch.from_numpy(np.array(xmap[idx])).float().cuda()
            y=torch.from_numpy(np.array(ymap[idx])).float().cuda()-f.b2
            outputs=expert_outputs(f,x)
            target=(outputs-y[:,None]).square().sum(-1).argmin(-1)
            z=f.router(x);p=z.softmax(-1);ids=p.argmax(-1)
            prediction=outputs[torch.arange(len(x),device="cuda"),ids]*(f.experts*p.gather(1,ids[:,None]))
            reconstruction=(prediction-y).square().mean()/y.square().mean().clamp_min(1e-8)
            loss=F.cross_entropy(z,target)+reconstruction
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();budget.tick()
        dot=denom=target_norm=0.;selected_counts=torch.zeros(f.experts,dtype=torch.long)
        narrow_dot=narrow_den=0.
        idx=info["narrow_indices"][str(i)]
        nu=up.cuda();nd=down.cuda()
        with torch.inference_mode():
            for start in range(0,count,512):
                end=min(start+512,count)
                x=torch.from_numpy(np.array(xmap[start:end])).float().cuda()
                y=torch.from_numpy(np.array(ymap[start:end])).float().cuda()-f.b2
                ids,gates,_=f.route(x);outs=expert_outputs(f,x)
                u=outs[torch.arange(len(x),device="cuda"),ids[:,0]]*gates
                dot+=float((u*y).sum());denom+=float(u.square().sum());target_norm+=float(y.square().sum())
                selected_counts+=torch.bincount(ids[:,0].cpu(),minlength=f.experts)
                n=F.linear(F.gelu(F.linear(x,nu.weight[idx],nu.bias[idx])),nd.weight[:,idx])
                narrow_dot+=float((n*y).sum());narrow_den+=float(n.square().sum());budget.tick()
        scale=max(.25,min(float(f.experts),dot/max(denom,1e-30)))
        narrow_scale=max(.25,min(float(f.experts),narrow_dot/max(narrow_den,1e-30)))
        f.scale.fill_(scale)
        router_states[str(i)]={"router":{k:v.detach().cpu() for k,v in f.router.state_dict().items()},"scale":scale}
        info["layers"][str(i)]={"partition":chosen,"oracle_error_candidates":errors,
            "calibration_tokens":count,"scale":scale,"narrow_scale":narrow_scale,
            "router_load":(selected_counts/count).tolist(),
            "relative_mse_before_scale":(denom-2*dot+target_norm)/target_norm,
            "relative_mse_after_scale":(scale*scale*denom-2*scale*dot+target_norm)/target_norm}
        log(out,"calibrated_layer",layer=i+1,**info["layers"][str(i)])
        del f,optimizer,up,down,nu,nd,outs,outputs,x,y;gc.collect();torch.cuda.empty_cache()
    del state;gc.collect()
    write_json(out/"conversion.json",info)
    # Check the exact, unscaled all-expert reconstruction before adaptation.
    model=build_model(cfg["model_path"],source/"stage1_best.pt","moe",info,cfg["top_k"],cfg["attention"],cfg["layers"]).cuda().eval()
    for i in cfg["layers"]:model.bert.encoder.layer[i].ffn.all_experts=True
    ids=data["validation"]["input_ids"][:32].cuda();mask=data["validation"]["attention_mask"][:32].cuda()
    with torch.inference_mode():actual=model(ids,mask).cpu()
    torch.testing.assert_close(actual,validation_logits[:32],atol=2e-4,rtol=1e-4)
    real_check={"samples":32,"max_abs_logit_error":float((actual-validation_logits[:32]).abs().max()),
                "predictions_equal":bool(torch.equal(actual.argmax(-1),validation_logits[:32].argmax(-1)))}
    for i in cfg["layers"]:
        f=model.bert.encoder.layer[i].ffn;f.all_experts=False
        f.router.load_state_dict(router_states[str(i)]["router"]);f.scale.fill_(router_states[str(i)]["scale"])
    save_state(model,out/"prepared_moe.pt")
    router_only,_=evaluate(model,data["validation"],indices=valid,budget=budget)
    moe_params=sum(p.numel() for p in model.parameters());del model;gc.collect();torch.cuda.empty_cache()
    model=build_model(cfg["model_path"],source/"stage1_best.pt","narrow",info,attention=cfg["attention"],layers=cfg["layers"])
    with torch.no_grad():
        for i in cfg["layers"]:model.bert.encoder.layer[i].ffn.down.weight.mul_(info["layers"][str(i)]["narrow_scale"])
    save_state(model,out/"prepared_narrow.pt")
    result={"all_expert_real_checkpoint_check":real_check,"router_only_pilot_validation":router_only,
            "moe_total_parameters":moe_params,"narrow_total_parameters":sum(p.numel() for p in model.parameters()),
            "calibration_train_examples":len(calibration),"teacher_cache_train_examples":len(data["train"]["labels"])}
    write_json(out/"prepare_complete.json",result);log(out,"prepare_complete",**result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/moe_agnews_20261205.json")
    parser.add_argument("--phase",choices=["prepare"],default="prepare");args=parser.parse_args()
    cfg,out,source=context(args.config)
    with GpuBudget(out,cfg["gpu_budget_seconds"],"prepare") as budget:prepare(cfg,out,source,budget)


if __name__=="__main__":main()
