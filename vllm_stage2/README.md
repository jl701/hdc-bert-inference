# vLLM direct-CLS BERT staging

**Status: source compatibility and CPU contracts checked; vLLM model loading,
GPU inference, accuracy and serving throughput have not been validated.** Native
Windows is not an officially supported vLLM GPU platform. This worktree's WSL
query returned `Wsl/E_ACCESSDENIED`; no Linux installation or system change was
attempted. Do not include this adapter as a successful vLLM deployment result.

The optional plugin targets the inspected **vLLM 0.33.0** source/API. It uses
vLLM's BERT encoder and its classification API, but omits the dense+tanh pooler
that is absent from the trained D1 model. It supports Dense D1 only. Narrow N1's
last six heterogeneous FFNs, MoE, and HDC are not represented by this adapter.

## Local export contract

Provide a directory containing `model.safetensors`, `config.json`, and the local
BERT tokenizer. The checkpoint must retain all D1 weights, using ordinary HF
names such as `bert.encoder.layer.6.intermediate.dense.weight`,
`bert.encoder.layer.6.output.dense.weight`, `classifier.weight` and
`classifier.bias`. Do not add `bert.pooler.*`. D1's previous custom `.ffn.up`,
`.ffn.down` and `.norm` names must be remapped at export, without transposition or
numerical alteration. Keep the source checkpoint SHA-256 in the export manifest.

Use the original BERT config and these explicit fields:

```json
{
  "architectures": ["HdcBertForSequenceClassification"],
  "model_type": "bert",
  "hdc_direct_cls": true,
  "head_dtype": "model",
  "problem_type": "single_label_classification",
  "id2label": {"0":"World","1":"Sports","2":"Business","3":"Sci/Tech"},
  "label2id": {"World":0,"Sports":1,"Business":2,"Sci/Tech":3}
}
```

`head_dtype="model"` is intentional: vLLM pooling normally uses an FP32 head,
while the existing BF16 comparison casts the classifier to BF16. Do not report
these modes as the same precision unless this override has been verified.

## Future Linux execution

An accessible Linux/WSL CUDA environment and separately resolved, pinned Linux
dependencies are prerequisites. The existing Windows training environment must
remain unchanged. Install this local plugin into the isolated Linux environment
with `python -m pip install --no-deps --no-build-isolation ./vllm_stage2` after the
reviewed dependencies are available. No package download is performed by this
project's scripts.

`launch.py` defaults to a dry run and checks only local files and the original
budget ledger:

```bash
python -m vllm_stage2.launch --model /local/export/d1 \
  --budget-dir /local/project/outputs/moe_agnews_20261205
```

Actual execution additionally requires a **separate native Linux network
namespace containing only loopback**. Where unprivileged user/network namespaces
and `ip` are available, the operator can create one using `unshare -Urn bash`,
then `ip link set lo up`. These commands are conditional instructions, not actions
performed in this experiment. If namespace creation is denied, stop and resolve
the environment permission; do not remove the check or substitute opt-out flags
for native isolation. The original Windows isolation receipt does not protect a
Linux interpreter.

In that same namespace and the project directory, run the server and benchmark
client. The server stops after the bounded job window; its full wall time is
charged to the existing aggregate six-hour ledger:

```bash
python -m vllm_stage2.launch --model /local/export/d1 \
  --budget-dir /local/project/outputs/moe_agnews_20261205 \
  --max-seconds 600 --max-num-seqs 32 --execute
```

The wrapper binds only `127.0.0.1:8100`, uses one GPU, disables usage reporting,
keeps all HF assets offline, disables request-body logging, and starts with eager
execution to qualify the model before adding compilation variables. The plugin
is loaded in subprocesses via `vllm.general_plugins`. It does not patch vLLM or
enable `trust_remote_code`.

The server and client must share the namespace. Pre-tokenized validation fixture
JSONL uses one row per original validation example:

```json
{"input_ids":[101,2023,2003,1037,3231,102],"label":0,"reference_logits":[0.1,0.2,0.3,0.4]}
```

The displayed numbers are schema examples, not experimental logits. Use real D1
reference logits at the same precision, saved on the full 6,000-item validation
split. Remove PAD tokens according to the original attention mask, keeping CLS
and SEP. Never feed padded token IDs as real tokens to vLLM. The client sends
`add_special_tokens=false` to avoid adding them a second time.

```bash
python -m vllm_stage2.client --fixture /local/validation_bf16.jsonl \
  --output /local/results/vllm_validation_and_http.json
```

`POST /classify` accepts `input` as text, token IDs, or batches. With four labels
and `use_activation=true`, `data[i].probs` contains softmax class probabilities.
With `use_activation=false`, that field retains the name `probs` but contains raw
logits. The client first checks raw logit tolerance and prediction agreement,
then verifies the probability contract. A failed correctness gate stops timing.

The future benchmark covers concurrency 1/8/32 and 1/8 texts per request, with
warmup and at least 256 measured calls. It uses persistent HTTP connections and
reports raw latencies, P50/P95/P99, requests/s, texts/s and errors. Because its
inputs are token IDs, it **does not include tokenization cost**. Queue and model
time are `null`: the classification response does not provide them. Add validated
server metrics/tracing before making per-stage latency claims. The generic
project service benchmark is responsible for the separate text/tokenizer test.

Padding-free variable-length encoder execution is an additional difference from
the fixed-T128 PyTorch baseline. Compare it with an equally bucketed/trimmed
PyTorch control and report padded versus valid-token FLOPs separately.

## Validation status

CPU-only contract test command:

```bash
python -m unittest vllm_stage2.test_contract
```

It checks local configuration constraints, native-Windows refusal, launch
arguments, raw-logit response handling, numeric helpers, and Python syntax.
These tests do **not** instantiate vLLM or establish numerical equivalence of the
GPU model. Check full validation agreement, mask semantics, weight loading,
model startup time, memory and concurrency before promoting this route.
