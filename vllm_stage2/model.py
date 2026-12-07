"""Direct-CLS BERT adapter for the source-checked vLLM 0.33.0 API.

Not GPU-validated in this Windows worktree. The public BERT encoder and weight
loader are reused; no dense+tanh pooler is added to the trained classifier.
Reference: vllm-project/vllm, tag v0.33.0, model_executor/models/bert.py.
"""
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.models.bert import BertForSequenceClassification, BertModel
from vllm.model_executor.models.interfaces_base import attn_type, default_pooling_type
from vllm.model_executor.models.utils import maybe_prefix

from vllm_stage2.contract import validate_config


@attn_type("encoder_only")
@default_pooling_type(seq_pooling_type="CLS")
class HdcBertForSequenceClassification(BertForSequenceClassification):
    def __init__(self, *, vllm_config, prefix=""):
        # Intentionally do not call the parent's initializer: it adds a learned
        # BertPooler projection and tanh, which do not exist in Dense D1.
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        validate_config(self.config.to_dict())
        self.num_labels = self.config.num_labels
        self.bert = BertModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "bert"),
            embedding_class=self.embedding_class,
        )
        self.classifier = ReplicatedLinear(
            self.config.hidden_size,
            self.num_labels,
            bias=True,
            params_dtype=vllm_config.model_config.head_dtype,
            return_bias=False,
            prefix=maybe_prefix(prefix, "classifier"),
        )
        pooling = vllm_config.model_config.pooler_config
        if pooling is None or pooling.get_seq_pooling_type() != "CLS":
            raise ValueError("Dense D1 requires CLS pooling")
        if pooling.logit_mean is not None or pooling.logit_sigma is not None:
            raise ValueError("Affine score calibration would change D1 logits")
        self.pooler = DispatchPooler.for_seq_cls(pooling, classifier=self.classifier)

    def load_weights(self, weights):
        def checked():
            found = set()
            for name, value in weights:
                if ".pooler." in name or ".ffn." in name or ".router." in name:
                    raise ValueError("Only a standard-key Dense D1 export is supported")
                if name in {"classifier.weight", "classifier.bias"}:
                    found.add(name)
                yield name, value
            if found != {"classifier.weight", "classifier.bias"}:
                raise ValueError("The trained classifier weight and bias are required")

        return super().load_weights(checked())
