"""Local-only vLLM classify correctness and closed-loop HTTP benchmark client.

Fixture is validation JSONL: {input_ids:[unpadded CLS..SEP], label:int,
reference_logits:[4 floats]}. No Test selection or remote URL is permitted.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
from pathlib import Path
import statistics
import time


def softmax(values):
    maximum = max(values)
    values = [math.exp(x - maximum) for x in values]
    total = sum(values)
    return [x / total for x in values]


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def classify(port, inputs, activation, *, connection=None):
    owner = connection is None
    connection = connection or http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        payload = json.dumps({"model": "hdc-d1", "input": inputs,
                              "add_special_tokens": False, "use_activation": activation})
        connection.request("POST", "/classify", body=payload,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        content = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {content[:200]!r}")
        value = json.loads(content)
        rows = sorted(value["data"], key=lambda row: row["index"])
        if len(rows) != len(inputs) or [x["index"] for x in rows] != list(range(len(inputs))):
            raise ValueError("Classification response count or order mismatch")
        results = [row["probs"] for row in rows]
        if any(len(row) != 4 or any(not math.isfinite(x) for x in row) for row in results):
            raise ValueError("Expected finite four-class outputs")
        return results
    finally:
        if owner:
            connection.close()


def validation(port, fixture, batch_size, atol, rtol):
    errors, mismatches, correct = [], 0, 0
    probability_error, tolerance_failed = 0.0, 0
    for start in range(0, len(fixture), batch_size):
        group = fixture[start:start + batch_size]
        inputs = [row["input_ids"] for row in group]
        logits = classify(port, inputs, False)
        probabilities = classify(port, inputs, True)
        for row, actual, probs in zip(group, logits, probabilities):
            reference = row["reference_logits"]
            errors += [abs(a - b) for a, b in zip(actual, reference)]
            tolerance_failed += any(abs(a - b) > atol + rtol * abs(b)
                                    for a, b in zip(actual, reference))
            predicted = max(range(4), key=lambda i: actual[i])
            expected = max(range(4), key=lambda i: reference[i])
            mismatches += predicted != expected
            correct += predicted == row["label"]
            probability_error = max(probability_error, abs(sum(probs) - 1),
                                    max(abs(a - b) for a, b in zip(probs, softmax(actual))))
    return {"samples": len(fixture), "accuracy": correct / len(fixture),
            "prediction_disagreements": mismatches, "prediction_agreement": 1 - mismatches / len(fixture),
            "max_abs_logit_error": max(errors), "rmse_logits": math.sqrt(statistics.mean(x*x for x in errors)),
            "atol": atol, "rtol": rtol, "tolerance_failed_samples": tolerance_failed,
            "max_probability_contract_error": probability_error,
            "same_weight_backend_eligible": mismatches == 0 and tolerance_failed == 0 and probability_error <= 0.02}


def benchmark(port, fixture, concurrency, calls, texts_per_request, warmup=20):
    payloads = [[fixture[(i * texts_per_request + j) % len(fixture)]["input_ids"]
                 for j in range(texts_per_request)] for i in range(calls)]
    for i in range(warmup):
        classify(port, payloads[i % calls], True)
    def lane(lane_id):
        durations, errors = [], []
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            for i in range(lane_id, calls, concurrency):
                start = time.perf_counter()
                try:
                    classify(port, payloads[i], True, connection=connection)
                    durations.append((time.perf_counter() - start) * 1000)
                except Exception as exc:
                    errors.append(type(exc).__name__ + ": " + str(exc)[:120])
        finally:
            connection.close()
        return durations, errors
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        values = list(pool.map(lane, range(concurrency)))
    seconds = time.perf_counter() - start
    durations = [x for timing, _ in values for x in timing]
    errors = [x for _, failures in values for x in failures]
    return {"concurrency": concurrency, "calls": calls, "texts_per_request": texts_per_request,
            "p50_ms": percentile(durations, .5), "p95_ms": percentile(durations, .95),
            "p99_ms": percentile(durations, .99), "requests_per_second": len(durations) / seconds,
            "texts_per_second": len(durations) * texts_per_request / seconds,
            "error_rate": len(errors) / calls, "errors": errors[:10], "elapsed_seconds": seconds,
            "latencies_ms": durations,
            "scope": "closed-loop localhost HTTP, pretokenized inputs, connection reuse; no tokenizer cost",
            "queue_wait_ms": None, "model_ms": None,
            "missing_timing_reason": "Classification API does not expose per-request queue/kernel timings"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--calls", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--atol", type=float, default=.05)
    parser.add_argument("--rtol", type=float, default=.02)
    args = parser.parse_args()
    if args.calls < 256 or args.batch_size not in (1, 8, 32) or not 1024 <= args.port <= 65535:
        raise ValueError("Use >=256 calls and batch size 1/8/32 on an unprivileged local port")
    if args.output.exists():
        raise FileExistsError("Preserve existing result files")
    fixture = [json.loads(line) for line in args.fixture.read_text("utf-8").splitlines() if line.strip()]
    if not fixture or any(not 2 <= len(row["input_ids"]) <= 128 or
                          row["input_ids"][0] != 101 or row["input_ids"][-1] != 102 or
                          len(row["reference_logits"]) != 4 for row in fixture):
        raise ValueError("Fixture must contain unpadded validation token ids and four reference logits")
    result = {"validation": validation(args.port, fixture, args.batch_size, args.atol, args.rtol),
              "benchmark": [], "test_set_used": False}
    if result["validation"]["same_weight_backend_eligible"]:
        result["benchmark"] = [benchmark(args.port, fixture, c, args.calls, b)
                               for b in (1, 8) for c in (1, 8, 32)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
