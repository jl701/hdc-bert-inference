# Local classification service

This service accepts local HTTP text requests and sends token tensors to an isolated GPU worker over stdin/stdout pipes. The model worker keeps its existing native network block; it does not need loopback or external socket access. The separate front end binds only `127.0.0.1`, disables known telemetry before dependency imports, and rejects non-loopback Python socket operations. This application guard is not a replacement for Windows policy or the managed approval system.

The implementation uses FastAPI, Uvicorn, and the existing local `tokenizers` tokenizer. The worker and front end have separate process environments. No weights, texts, or predictions are sent to third parties. Logs do not include request text. The GPU worker must retain the project's isolation preflight and shared GPU budget accounting.

`entry.py` bootstraps the front end from the original ordinary Python with `-I -S`, adding the isolated Stage 2 package directory without installing into the training environment. It verifies the inherited PowerShell telemetry opt-out. Do not launch the HTTP front end through the GPU worker's fully blocked interpreter or through `stage2_entry cpu`, whose all-network prohibition deliberately includes loopback. Do not set `CUDA_VISIBLE_DEVICES=-1` on the front end's environment: its GPU child inherits this setting, although the front end itself never imports PyTorch.

## Files and contracts

- `scheduler.py`: single backend thread, bounded queues, direct and dynamic batching, FIFO choice across length buckets, cancellation and metrics.
- `ipc.py`: JSON lines over child-process pipes; no shell command interpolation. Worker diagnostic lines are ignored; replies must match request IDs.
- `tokenization.py`: local `tokenizer.json`, special tokens, truncation, no tokenizer padding. The scheduler pads to its bucket and supplies an explicit attention mask.
- `app.py`: `/health`, `/classify`, and `/metrics`; four-class softmax probabilities in World/Sports/Business/SciTech order.
- `loadtest.py`: closed-loop HTTP benchmark with per-call records, rotating concurrency order and independent warmup.
- `security.py`: official library opt-outs and front-end loopback restriction.
- `make_corpus.py`: a deterministic, stratified validation text corpus and all-validation tokenization contract. It exports original unpadded token IDs and selected D1 FP32 reference logits for framework checks, preserving original data and refusing to overwrite existing outputs.

Worker input (illustrative 4-token example; actual requests must pad to one of the supported lengths 32, 64 or 128):

```json
{"id":"unique-id","op":"predict","input_ids":[[101,100,102,0]],"attention_mask":[[1,1,1,0]]}
```

Worker output:

```json
{"id":"unique-id","logits":[[1.0,0.0,-1.0,-2.0]],"model_ms":2.0,"h2d_ms":0.1,"d2h_ms":0.05}
```

The worker may print JSON diagnostics without an `id`. It should exit cleanly on stdin EOF so that its GPU budget context can finish. Worker load time is excluded from model latency and exposed by the main experiment harness. Transport timeout does not forcibly kill the worker or silently erase a GPU budget marker.

## Running

For the validation-selected, frozen configuration, use the checked launcher from the repository root: `./scripts/serve_stage2.ps1`. It checks frozen asset hashes and the remaining original GPU budget, uses the local tokenizer and protected worker, and stops after 600 seconds by default. See [the reproduction guide](../docs/stage2_reproduction_20261207.md) for the full experiment commands. The examples below describe the lower-level interface and require replacing placeholder paths.

Use the isolated front-end dependency environment selected by the Stage 2 harness. Create a JSON file containing the complete argv array for the guarded model worker; the first entry must be an absolute executable path. This file is operator configuration, never supplied by HTTP clients.

```powershell
& ../hdc-latency-20261108/.venv/Scripts/python.exe -I -S serving_stage2/entry.py serve --worker-command-json outputs/stage2/worker-command.json --tokenizer-dir C:/path/to/local/bert --mode dynamic --max-batch-size 32 --max-wait-ms 2 --buckets 32 64 128 --duration-seconds 1800 --metrics-output outputs/stage2/service-metrics.json --worker-stderr outputs/stage2/worker-stderr.log
```

`--mode direct --max-batch-size 1 --buckets 128` is the single-request fixed-length control. `--mode direct --max-batch-size 32 --buckets 128`, with 32 texts in each request, is a static-batch control. Compare `--mode dynamic --buckets 128` against `--mode dynamic --buckets 32 64 128` separately to attribute padding/bucketing improvements. Do not credit bucketing savings to MoE. Direct mode never merges HTTP requests.

```powershell
& ../hdc-latency-20261108/.venv/Scripts/python.exe -I -S serving_stage2/entry.py loadtest --corpus outputs/stage2/validation-texts.jsonl --output outputs/stage2/service-benchmark.json --concurrency 1 8 32 --requests 1024 --rounds 3
```

The corpus is JSONL with either one text string per row or objects containing `text`. Use the same validation examples, request indices and seed for every service configuration. Do not change models or serving configurations using test-set results. The load generator refuses non-loopback URLs and existing output files. `--texts-per-request 8` or `32` supplies static client batches when the server's configured maximum permits them.

The prepared `outputs/stage2_20261207/service_corpus.jsonl` contains 256 validation texts, selected with seed 20261207 and 64 examples per class. `tokenizer_contract.json` records zero token-ID or attention-mask mismatches across all 6,000 validation texts when using the exported D1 local tokenizer. `validation_fixture.jsonl` contains all 6,000 original unpadded token sequences, class labels and D1 FP32 validation reference logits. The selected D1 reference predicts 5,703 examples correctly. These fixtures are for validation and interoperability checks, not held-out final evaluation.

## Timing and fairness

- End-to-end latency is measured by the HTTP client and includes request/response handling and serialization.
- Tokenization time includes CPU thread scheduling. Queue time starts after tokenization and includes waiting for GPU availability and intentional batch coalescing.
- `max_wait_ms` caps intentional coalescing; it cannot bound total queue time during overload.
- `model_ms` and `h2d_ms` are supplied by the GPU worker. The main experiment must specify whether device synchronization and D2H are included. They are not interchangeable with HTTP latency.
- Batch GPU time is shared by multiple requests. Do not add per-request model times to infer GPU utilization. Use the GPU monitor and unique batch metrics instead.
- The load-test result's `unique_batch_accounting` deduplicates batch IDs across requests before summing model time, H2D time, and executed tokens. It excludes batches visible only through failed requests; the server's cumulative metrics remain the authoritative completed-work counter.
- Each request can contain multiple texts and span several buckets; prediction order remains the input order. The response's model time sums unique batches involved in that request, and its queue time is the maximum text queue time.
- Queues are bounded in texts. Rejection is atomic per HTTP request and returns 429; timeouts return 504. Waiting work is cancelled on timeout; already running GPU work completes normally.
- Closed-loop concurrency benchmarks do not establish open-loop capacity or a production SLA. P99 from 256 requests is exploratory; use at least 1,000 requests and repeated rounds for the selected configuration.
- `recent_batches` is bounded (default 4,096); cumulative text/token counters cover the full service lifetime.

The scheduler tests use fake workers and do not import PyTorch or execute GPU work:

```powershell
python -m unittest tests.test_stage2_serving
```

The HTTP contract tests use `httpx.ASGITransport` and an in-memory test event loop. On Windows, ordinary asyncio allocates a TCP socketpair even for in-process tests; the event-loop test helper replaces this wakeup mechanism with `threading.Event`. No socket or firewall change is involved. The real Uvicorn service uses its standard event loop in the separate front-end process.

The HTTP service is only a local deployment experiment. No authentication, remote exposure, or production availability claim is implied.
