"""BERT classifiers sharing attention and differing only in selected FFNs."""
import torch
from torch import nn
from transformers import BertConfig, BertModel
from models.fixed_budget_moe import DenseFFN, SparseFFN


class BudgetLayer(nn.Module):
    def __init__(self, original, kind, partition=None, top_k=1, narrow_indices=None):
        super().__init__()
        self.attention = original.attention
        self.dropout = original.output.dropout
        self.norm = original.output.LayerNorm
        up, down = original.intermediate.dense, original.output.dense
        if kind == "moe":
            self.ffn = SparseFFN(up, down, partition, top_k)
        elif kind == "narrow":
            idx = torch.as_tensor(narrow_indices, dtype=torch.long)
            if len(set(idx.tolist())) != len(idx):
                raise ValueError("Narrow indices must be distinct")
            new_up = nn.Linear(up.in_features, len(idx))
            new_down = nn.Linear(len(idx), down.out_features)
            with torch.no_grad():
                new_up.weight.copy_(up.weight[idx]); new_up.bias.copy_(up.bias[idx])
                new_down.weight.copy_(down.weight[:, idx]); new_down.bias.copy_(down.bias)
            self.ffn = DenseFFN(new_up, new_down)
        else:
            self.ffn = DenseFFN(up, down)

    def forward(self, hidden, extended_mask, mask, pad_policy, auxiliary=False,
                route=None, recorder=None, capture=None):
        h = self.attention(hidden, attention_mask=extended_mask)[0]
        flat, valid = h.flatten(0, 1), mask.flatten().bool()
        if capture is not None:
            capture(self.ffn, flat, valid)
        if pad_policy == "valid_only":
            positions = valid.nonzero(as_tuple=True)[0]
            chosen = flat[positions]
            y, loss = self.ffn(chosen, valid[positions], auxiliary=auxiliary,
                               route=route, recorder=recorder)
            restored = torch.zeros_like(flat, dtype=y.dtype)
            restored[positions] = y
            y = restored
        elif pad_policy == "compute_all":
            y, loss = self.ffn(flat, valid, auxiliary=auxiliary, route=route, recorder=recorder)
        else:
            raise ValueError("Invalid pad policy")
        return self.norm(h + self.dropout(y.reshape_as(h))), loss


class MoEBert(nn.Module):
    def __init__(self, config, num_labels=4, layers=None):
        super().__init__()
        self.bert = BertModel(config, add_pooling_layer=False)
        self.classifier = nn.Linear(config.hidden_size, num_labels)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.changed_layers = list(layers if layers is not None else range(6, 12))
        self.pad_policy = "compute_all"
        self.kind = "dense"

    def convert(self, kind, partitions=None, top_k=1, narrow_indices=None):
        self.kind = kind
        for i in self.changed_layers:
            old = self.bert.encoder.layer[i]
            self.bert.encoder.layer[i] = BudgetLayer(
                old, kind, None if partitions is None else partitions[str(i)], top_k,
                None if narrow_indices is None else narrow_indices[str(i)])
        return self

    def set_backend(self, name):
        for i in self.changed_layers:
            ffn = self.bert.encoder.layer[i].ffn
            if isinstance(ffn, SparseFFN):
                ffn.backend = name

    def configure_training(self):
        self.train()
        self.bert.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        for i in self.changed_layers:
            layer = self.bert.encoder.layer[i]
            layer.ffn.train(); layer.dropout.train(); layer.norm.train()
            for part in (layer.ffn, layer.norm):
                for p in part.parameters():
                    p.requires_grad_(True)
        for p in self.classifier.parameters():
            p.requires_grad_(True)
        self.dropout.train()

    def inference_dtype(self, dtype):
        self.to(dtype=dtype)
        for i in self.changed_layers:
            f = self.bert.encoder.layer[i].ffn
            if isinstance(f, SparseFFN):
                f.router.float()
        return self

    def forward(self, input_ids, attention_mask, auxiliary=False, routes=None,
                collect_routes=False, captures=None):
        h = self.bert.embeddings(input_ids=input_ids)
        extended = self.bert.get_extended_attention_mask(attention_mask, input_ids.shape)
        losses, records = [], {}
        for i, layer in enumerate(self.bert.encoder.layer):
            if isinstance(layer, BudgetLayer):
                rec = [] if collect_routes and isinstance(layer.ffn, SparseFFN) else None
                h, loss = layer(h, extended, attention_mask, self.pad_policy,
                    auxiliary=auxiliary, route=None if routes is None else routes.get(i),
                    recorder=rec, capture=None if captures is None else captures.get(i))
                if isinstance(layer.ffn, SparseFFN):
                    losses.append(loss)
                    if rec is not None:
                        records[i] = rec[0]
            else:
                h = layer(h, extended)[0]
        logits = self.classifier(self.dropout(h[:, 0]))
        if auxiliary or collect_routes:
            loss = torch.stack(losses).mean() if losses else logits.new_zeros(())
            return logits, loss, records
        return logits


def build_model(config_path, checkpoint, kind="dense", partition_info=None, top_k=1,
                attention="eager", layers=None):
    config = BertConfig.from_pretrained(config_path, local_files_only=True)
    config._attn_implementation = attention
    model = MoEBert(config, layers=layers)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    selected = {k: v for k, v in state.items()
                if (k.startswith("bert.") and not k.startswith("bert.pooler.")) or k.startswith("classifier.")}
    model.load_state_dict(selected, strict=True)
    del selected, state
    info = partition_info or {}
    return model.convert(kind, info.get("partitions"), top_k, info.get("narrow_indices"))
