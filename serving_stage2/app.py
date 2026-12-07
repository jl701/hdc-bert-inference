"""FastAPI text classification over a bounded scheduler and isolated pipe worker."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import math
from pathlib import Path
import threading
import time

from serving_stage2.scheduler import BatchScheduler, QueueFull, ServiceClosed

LABELS = ("World", "Sports", "Business", "SciTech")


def probabilities(logits):
    largest = max(logits)
    values = [math.exp(float(x) - largest) for x in logits]
    total = sum(values)
    return [x / total for x in values]


def create_app(scheduler, tokenizer, *, request_timeout=30, max_texts=32,
               max_text_characters=20000, max_body_bytes=1024 * 1024):
    from fastapi import FastAPI, HTTPException, Request

    counts = dict(requests=0, completed=0, rejected=0, timed_out=0, failed=0)

    @asynccontextmanager
    async def lifespan(app):
        scheduler.start()
        yield
        await asyncio.to_thread(scheduler.close)

    app = FastAPI(title="Local AG News inference", version="1.0",
                  docs_url=None, redoc_url=None, lifespan=lifespan)

    @app.get("/health")
    async def health():
        process = getattr(scheduler.backend, "process", None)
        exited = process is not None and process.poll() is not None
        if scheduler.closed or exited:
            raise HTTPException(503, "Inference worker unavailable")
        return dict(status="accepting", labels=LABELS, scope="loopback only",
                    note="Liveness only; send warmup requests before measuring readiness or latency")

    @app.get("/metrics")
    async def metrics():
        return dict(http=dict(counts), batching=scheduler.snapshot())

    @app.post("/classify")
    async def classify(request: Request):
        started = time.perf_counter()
        counts["requests"] += 1
        received = bytearray()
        async for chunk in request.stream():
            received.extend(chunk)
            if len(received) > max_body_bytes:
                counts["rejected"] += 1
                raise HTTPException(413, "Request body is too large")
        try:
            payload = json.loads(received)
            if not isinstance(payload, dict) or set(payload) - {"text", "texts"}:
                raise ValueError("Expected only text or texts")
            if ("text" in payload) == ("texts" in payload):
                raise ValueError("Provide exactly one of text or texts")
            texts = [payload["text"]] if "text" in payload else payload["texts"]
            if (not isinstance(texts, list) or not 1 <= len(texts) <= max_texts
                    or any(not isinstance(text, str) or not text.strip()
                           or len(text) > max_text_characters for text in texts)):
                raise ValueError("Expected a bounded nonempty list of nonempty strings")
            if scheduler.mode == "direct" and len(texts) > scheduler.max_batch_size:
                raise ValueError("Direct request exceeds configured maximum batch size")
        except (ValueError, TypeError, UnicodeError) as exc:
            counts["rejected"] += 1
            raise HTTPException(422, str(exc)) from exc
        tokenize_started = time.perf_counter()
        try:
            ids, mask = await asyncio.to_thread(tokenizer.encode, texts)
        except Exception as exc:
            counts["rejected"] += 1
            logging.warning("Tokenization rejected a request: %s", type(exc).__name__)
            raise HTTPException(422, "Text could not be tokenized") from exc
        tokenize_ms = (time.perf_counter() - tokenize_started) * 1000
        try:
            futures = scheduler.submit(ids, mask)
        except QueueFull as exc:
            counts["rejected"] += 1
            raise HTTPException(429, str(exc), headers={"Retry-After": "1"}) from exc
        except ServiceClosed as exc:
            counts["failed"] += 1
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            counts["rejected"] += 1
            raise HTTPException(422, str(exc)) from exc
        try:
            results = await asyncio.wait_for(asyncio.gather(
                *(asyncio.wrap_future(future) for future in futures)), timeout=request_timeout)
        except TimeoutError as exc:
            counts["timed_out"] += 1
            for future in futures:
                future.cancel()
            raise HTTPException(504, "Inference request timed out") from exc
        except Exception as exc:
            counts["failed"] += 1
            logging.error("Inference failed: %s", type(exc).__name__)
            raise HTTPException(503, "Inference worker failed") from exc
        predictions = []
        for result in results:
            probs = probabilities(result["logits"])
            label_id = max(range(len(probs)), key=probs.__getitem__)
            predictions.append(dict(label_id=label_id, label=LABELS[label_id],
                probabilities=probs, logits=result["logits"], batch_id=result["batch_id"],
                batch_size=result["batch_size"], sequence_length=result["sequence_length"],
                queue_ms=result["queue_ms"], model_ms=result["model_ms"],
                h2d_ms=result["h2d_ms"], d2h_ms=result["d2h_ms"],
                construction_ms=result["construction_ms"], backend_wall_ms=result["backend_wall_ms"]))
        counts["completed"] += 1
        # Different texts of one request may execute in different length buckets.
        batches = {result["batch_id"]: result for result in results}
        return dict(predictions=predictions, timings=dict(
            server_ms=(time.perf_counter() - started) * 1000,
            tokenize_ms=tokenize_ms, queue_ms=max(x["queue_ms"] for x in results),
            model_ms=sum(x["model_ms"] for x in batches.values()),
            h2d_ms=sum(x["h2d_ms"] for x in batches.values()),
            d2h_ms=sum(x["d2h_ms"] for x in batches.values()),
            construction_ms=sum(x["construction_ms"] for x in batches.values())),
            timing_note="model_ms is summed over unique batches serving this request; batch timings are shared by requests")

    return app


def main():
    from serving_stage2.security import configure_local_frontend
    configure_local_frontend()
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-command-json", required=True, type=Path)
    parser.add_argument("--worker-cwd", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mode", choices=("direct", "dynamic"), default="dynamic")
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--max-wait-ms", type=float, default=2)
    parser.add_argument("--buckets", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--queue-capacity", type=int, default=1024)
    parser.add_argument("--request-timeout", type=float, default=30)
    parser.add_argument("--worker-timeout", type=float, default=120)
    parser.add_argument("--duration-seconds", type=float, default=1800)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--metrics-output", required=True, type=Path)
    parser.add_argument("--worker-stderr", required=True, type=Path)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.duration_seconds <= 0:
        parser.error("Choose an unprivileged port and positive service duration")
    if args.metrics_output.exists():
        parser.error("metrics-output already exists; use a new experiment path")
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.worker_stderr.parent.mkdir(parents=True, exist_ok=True)
    command = json.loads(args.worker_command_json.read_text(encoding="utf-8"))
    if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
        parser.error("worker-command-json must contain a JSON string array")
    from serving_stage2.ipc import PipeWorker
    from serving_stage2.tokenization import LocalTokenizer
    import uvicorn

    tokenizer = LocalTokenizer(args.tokenizer_dir, max_length=max(args.buckets))
    worker = PipeWorker(command, cwd=args.worker_cwd, timeout=args.worker_timeout,
                        stderr_path=args.worker_stderr)
    scheduler = BatchScheduler(worker, max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms, buckets=tuple(args.buckets),
        queue_capacity=args.queue_capacity, mode=args.mode,
        pad_token_id=tokenizer.pad_token_id)
    app = create_app(scheduler, tokenizer, request_timeout=args.request_timeout,
                     max_texts=args.max_batch_size)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port,
        access_log=False, log_level="warning", workers=1, timeout_keep_alive=30))
    timer = threading.Timer(args.duration_seconds, lambda: setattr(server, "should_exit", True))
    timer.daemon = True
    timer.start()
    finished = threading.Event()
    def stop_watcher():
        while not finished.wait(.1):
            if args.stop_file is not None and args.stop_file.exists():
                server.should_exit = True
                return
    watcher = threading.Thread(target=stop_watcher, daemon=True)
    watcher.start()
    print(json.dumps(dict(event="frontend_start", host="127.0.0.1", port=args.port,
        mode=args.mode, max_batch_size=args.max_batch_size, buckets=args.buckets,
        duration_seconds=args.duration_seconds)), flush=True)
    try:
        server.run()
    finally:
        finished.set()
        timer.cancel()
        scheduler.close()
        args.metrics_output.write_text(json.dumps(scheduler.snapshot(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
