"""Reproducible localhost closed-loop HTTP benchmark; never sends data remotely."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import random
import threading
import time
from urllib.parse import urlparse

from serving_stage2.scheduler import percentile


def summaries(values):
    return {"p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99),
            "mean": sum(values) / len(values) if values else None}


def request(connection, texts):
    encoded = json.dumps({"texts": texts}, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    begin = time.perf_counter()
    try:
        connection.request("POST", "/classify", body=encoded,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        elapsed = (time.perf_counter() - begin) * 1000
        payload = json.loads(data)
        predictions = payload.get("predictions", [])
        if response.status == 200 and (not isinstance(predictions, list)
                or len(predictions) != len(texts)
                or any(x.get("label_id") not in (0, 1, 2, 3) for x in predictions)):
            raise ValueError("Successful HTTP response has invalid prediction count or labels")
        return dict(latency_ms=elapsed, status=response.status,
                    timings=payload.get("timings", {}),
                    predictions=[x["label_id"] for x in predictions],
                    batches={str(x["batch_id"]): {key: x[key] for key in
                             ("batch_size", "sequence_length", "model_ms", "h2d_ms", "d2h_ms")}
                             for x in predictions},
                    texts=len(texts))
    except Exception as exc:
        connection.close()
        return dict(latency_ms=(time.perf_counter() - begin) * 1000, status=0,
                    error=type(exc).__name__, texts=len(texts), timings={})


def run_cell(host, port, corpus, *, concurrency, requests, texts_per_request,
             seed=42, timeout=60, warmup=24):
    if requests < 256:
        raise ValueError("Formal service cells require at least 256 requests")
    if concurrency < 1 or texts_per_request < 1 or not corpus:
        raise ValueError("Invalid load configuration")
    rng = random.Random(seed)
    indices = [rng.randrange(len(corpus)) for _ in range((requests + warmup) * texts_per_request)]
    warm = http.client.HTTPConnection(host, port, timeout=timeout)
    for i in range(warmup):
        texts = [corpus[indices[i * texts_per_request + j]] for j in range(texts_per_request)]
        result = request(warm, texts)
        if result["status"] != 200:
            raise RuntimeError("Service warmup failed: " + str(result))
    warm.close()
    index = 0
    lock = threading.Lock()
    barrier = threading.Barrier(concurrency + 1)

    def client():
        nonlocal index
        connection = http.client.HTTPConnection(host, port, timeout=timeout)
        results = []
        barrier.wait()
        while True:
            with lock:
                current = index
                index += 1
            if current >= requests:
                break
            start = (warmup + current) * texts_per_request
            texts = [corpus[indices[start + j]] for j in range(texts_per_request)]
            result = request(connection, texts)
            result["request_index"] = current
            result["corpus_indices"] = indices[start:start + texts_per_request]
            results.append(result)
        connection.close()
        return results

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(client) for _ in range(concurrency)]
        start = time.perf_counter()
        started_unix = time.time()
        barrier.wait()
        values = [x for future in futures for x in future.result()]
        elapsed = time.perf_counter() - start
        ended_unix = time.time()
    values.sort(key=lambda value: value["request_index"])
    success = [x for x in values if x["status"] == 200]
    good_texts = sum(x["texts"] for x in success)
    observed_batches = {}
    for call in success:
        for batch_id, batch in call["batches"].items():
            if batch_id in observed_batches and observed_batches[batch_id] != batch:
                raise RuntimeError("Inconsistent shared batch timings in service replies")
            observed_batches[batch_id] = batch
    return dict(concurrency=concurrency, requests=requests, texts_per_request=texts_per_request,
        started_unix=started_unix, ended_unix=ended_unix,
        seed=seed, warmup_requests=warmup, elapsed_seconds=elapsed,
        completed_requests=len(success), completed_texts=good_texts,
        requests_per_second=len(success) / elapsed, texts_per_second=good_texts / elapsed,
        error_rate=1 - len(success) / len(values),
        end_to_end_ms=summaries([x["latency_ms"] for x in success]),
        all_response_ms=summaries([x["latency_ms"] for x in values]),
        timings={key: summaries([x["timings"][key] for x in success if key in x["timings"]])
                 for key in ("server_ms", "tokenize_ms", "queue_ms", "model_ms", "h2d_ms", "d2h_ms", "construction_ms")},
        unique_batch_accounting=dict(observed_batches=len(observed_batches),
            model_ms_sum=sum(x["model_ms"] for x in observed_batches.values()),
            h2d_ms_sum=sum(x["h2d_ms"] for x in observed_batches.values()),
            d2h_ms_sum=sum(x["d2h_ms"] for x in observed_batches.values()),
            executed_tokens=sum(x["batch_size"] * x["sequence_length"] for x in observed_batches.values()),
            note="Each batch ID is counted once across all successful HTTP requests; failed requests can leave unobserved batches."),
        calls=values,
        limitations=["Closed-loop load measures bounded concurrency, not fixed-rate saturation.",
                     "256 requests provide limited precision for p99; confirm selected configurations with >=1000.",
                     "Per-request model_ms may share a GPU batch with other requests; do not sum it as GPU utilization."])


def main():
    from serving_stage2.security import configure_local_frontend
    configure_local_frontend()
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--corpus", required=True, type=Path, help="Local JSONL with a text string per row")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--requests", type=int, default=1024)
    parser.add_argument("--texts-per-request", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=9042)
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.path not in ("", "/"):
        parser.error("Only an http://127.0.0.1:PORT service is accepted")
    if args.output.exists():
        parser.error("Output already exists; preserve previous benchmark records")
    corpus = []
    for line in args.corpus.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        text = item if isinstance(item, str) else item["text"]
        if not isinstance(text, str) or not text.strip():
            parser.error("Corpus must contain nonempty text strings")
        corpus.append(text)
    result = dict(protocol="closed_loop_http_v1", corpus=str(args.corpus.resolve()),
                  url=args.url, cells=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Rotate concurrency order across rounds to expose drift, without random inputs changing across configurations.
    for repeat in range(args.rounds):
        order = args.concurrency[repeat % len(args.concurrency):] + args.concurrency[:repeat % len(args.concurrency)]
        for concurrency in order:
            cell = run_cell("127.0.0.1", url.port or 80, corpus,
                concurrency=concurrency, requests=args.requests,
                texts_per_request=args.texts_per_request, seed=args.seed + repeat)
            cell["round"] = repeat
            result["cells"].append(cell)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.output)
            print(json.dumps({key: value for key, value in cell.items() if key != "calls"}), flush=True)


if __name__ == "__main__":
    main()
