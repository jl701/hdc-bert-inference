"""Count executed matrix shapes, not theoretical activation percentages."""
import torch
from models.moe_bert import BudgetLayer
from models.fixed_budget_moe import SparseFFN


def executed_matmul_flops(model, input_ids, mask, records, backend):
    batch,length=input_ids.shape;h=model.bert.config.hidden_size
    attention=model.bert.config.num_hidden_layers*(8*batch*length*h*h+4*batch*length*length*h)
    total=attention+2*batch*h*model.classifier.out_features
    layers=[]
    for i,layer in enumerate(model.bert.encoder.layer):
        valid_only=isinstance(layer,BudgetLayer) and model.pad_policy=="valid_only"
        tokens=int(mask.sum()) if valid_only else batch*length
        if isinstance(layer,BudgetLayer) and isinstance(layer.ffn,SparseFFN):
            f=layer.ffn
            if f.all_experts:
                matrix_tokens=tokens*f.experts;router=0;counts=None;valid_counts=None
            else:
                ids,gates,valid=records[i]
                counts=torch.bincount(ids.flatten().cpu(),minlength=f.experts)
                valid_ids=ids if valid is None else ids[valid.bool()]
                valid_counts=torch.bincount(valid_ids.flatten().cpu(),minlength=f.experts)
                matrix_tokens=f.experts*int(counts.max()) if backend=="bmm" else int(counts.sum())
                router=2*tokens*h*f.experts
            ffn=4*matrix_tokens*h*f.width
            total+=ffn+router
            layers.append({"layer":i+1,"tokens":tokens,"executed_expert_token_rows":matrix_tokens,
                "ideal_assignment_rows":tokens*f.top_k,"ffn_matmul_flops":ffn,"router_matmul_flops":router,
                "executed_assignment_counts":None if counts is None else counts.tolist(),
                "valid_assignment_counts":None if valid_counts is None else valid_counts.tolist()})
        else:
            width=layer.ffn.up.out_features if isinstance(layer,BudgetLayer) else layer.intermediate.dense.out_features
            ffn=4*tokens*h*width;total+=ffn
            layers.append({"layer":i+1,"tokens":tokens,"ffn_matmul_flops":ffn,"router_matmul_flops":0})
    return {"total":int(total),"attention":attention,"layers":layers,
            "convention":"MAC=2; executed matmuls incl dummy expert rows; excludes elementwise and dispatch"}


def parameter_report(model):
    h=model.bert.config.hidden_size
    matrix_active=model.bert.config.num_hidden_layers*4*h*h
    selected_bias=0;router_params=0;ffn_details=[]
    for i,layer in enumerate(model.bert.encoder.layer):
        if isinstance(layer,BudgetLayer) and isinstance(layer.ffn,SparseFFN):
            f=layer.ffn;active=2*h*f.width*f.top_k
            router_params+=sum(p.numel() for p in f.router.parameters())
            matrix_active+=active+h*f.experts
            selected_bias+=f.width*f.top_k+h+f.experts
            ffn_details.append({"layer":i+1,"activated_ffn_matrix_parameters_per_valid_token":active})
        else:
            width=layer.ffn.up.out_features if isinstance(layer,BudgetLayer) else layer.intermediate.dense.out_features
            matrix_active+=2*h*width;selected_bias+=width+h
    return {"total_parameters":sum(p.numel() for p in model.parameters()),
        "resident_parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
        "router_parameters":router_params,"activated_transformer_matrix_parameters_per_valid_token":matrix_active,
        "activated_ffn_and_router_bias_per_valid_token":selected_bias,
        "other_shared_parameters":"attention biases/LN and embedding lookup rows excluded from matrix-only metric; CLS head per sample",
        "moe_layers":ffn_details}
