"""CPU-only contract tests for bounded batching, padding, and pipe transport."""
from concurrent.futures import CancelledError
import asyncio
import importlib.util
import json
import math
from pathlib import Path
import selectors
import sys
import threading
import time
import unittest
from unittest.mock import patch

from serving_stage2.app import create_app, probabilities
from serving_stage2.ipc import PipeWorker
from serving_stage2.loadtest import run_cell
from serving_stage2.scheduler import BatchScheduler, QueueFull, ServiceClosed
from serving_stage2.security import is_loopback


class FakeWorker:
    def __init__(self):
        self.calls = []
        self.closed = False

    def predict(self, ids, mask):
        self.calls.append((ids, mask))
        return dict(logits=[[float(row[1]), 0.0, -1.0, -2.0] for row in ids],
                    model_ms=1.0, h2d_ms=.1)

    def close(self):
        self.closed = True


def text(token, length=3):
    return [101, token] + [102] * (length - 2)


class SchedulerTests(unittest.TestCase):
    def scheduler(self, **kwargs):
        worker = FakeWorker()
        scheduler = BatchScheduler(worker, **kwargs)
        self.addCleanup(scheduler.close)
        return scheduler, worker

    def submit(self, scheduler, values):
        return scheduler.submit(values, [[1] * len(row) for row in values])

    def test_dynamic_merges_requests_and_preserves_result_mapping(self):
        scheduler, worker = self.scheduler(max_batch_size=4, max_wait_ms=200)
        first = self.submit(scheduler, [text(1), text(2)])
        second = self.submit(scheduler, [text(3), text(4)])
        scheduler.start()
        result = [future.result(timeout=2) for future in first + second]
        self.assertEqual([x["logits"][0] for x in result], [1, 2, 3, 4])
        self.assertEqual(len(worker.calls), 1)
        self.assertEqual({x["batch_id"] for x in result}, {1})
        self.assertEqual(scheduler.snapshot()["counts"]["completed_texts"], 4)

    def test_direct_mode_preserves_request_batches(self):
        scheduler, worker = self.scheduler(max_batch_size=4, mode="direct")
        first = self.submit(scheduler, [text(1), text(2)])
        second = self.submit(scheduler, [text(3)])
        scheduler.start()
        [future.result(timeout=2) for future in first + second]
        self.assertEqual([len(ids) for ids, _ in worker.calls], [2, 1])

    def test_length_buckets_pad_ids_and_mask_without_dropping(self):
        scheduler, worker = self.scheduler(max_batch_size=4, max_wait_ms=0)
        futures = self.submit(scheduler, [text(1, 33), text(2, 65), text(3, 3)])
        scheduler.start()
        result = [future.result(timeout=2) for future in futures]
        self.assertEqual([x["sequence_length"] for x in result], [64, 128, 32])
        self.assertEqual(len(worker.calls), 3)
        for ids, mask in worker.calls:
            for tokens, valid in zip(ids, mask):
                self.assertEqual(len(tokens), len(valid))
                self.assertTrue(all(token == 0 for token, keep in zip(tokens, valid) if not keep))
        counts = scheduler.snapshot()["counts"]
        self.assertEqual(counts["real_tokens"], 33 + 65 + 3)
        self.assertEqual(counts["executed_tokens"], 64 + 128 + 32)

    def test_oldest_bucket_wins_even_if_younger_bucket_is_full(self):
        scheduler, worker = self.scheduler(max_batch_size=2, max_wait_ms=10)
        old = self.submit(scheduler, [text(1, 80)])
        new = self.submit(scheduler, [text(2), text(3)])
        scheduler.start()
        [future.result(timeout=2) for future in old + new]
        self.assertEqual(len(worker.calls[0][0][0]), 128)
        self.assertEqual(len(worker.calls[1][0]), 2)

    def test_partial_batch_flushes_at_coalescing_deadline(self):
        scheduler, worker = self.scheduler(max_batch_size=8, max_wait_ms=20)
        scheduler.start()
        result = self.submit(scheduler, [text(1)])[0].result(timeout=2)
        self.assertGreaterEqual(result["queue_ms"], 10)
        self.assertLess(result["queue_ms"], 1000)
        self.assertEqual(len(worker.calls[0][0]), 1)

    def test_queue_rejection_is_atomic(self):
        scheduler, worker = self.scheduler(max_batch_size=2, queue_capacity=2)
        accepted = self.submit(scheduler, [text(1)])
        with self.assertRaises(QueueFull):
            self.submit(scheduler, [text(2), text(3)])
        self.assertEqual(scheduler.pending, 1)
        self.assertEqual(scheduler.snapshot()["counts"]["accepted_texts"], 1)
        scheduler.start()
        accepted[0].result(timeout=2)
        self.assertEqual(sum(len(ids) for ids, _ in worker.calls), 1)

    def test_cancelled_queued_text_is_not_executed(self):
        scheduler, worker = self.scheduler(max_batch_size=2, max_wait_ms=0)
        futures = self.submit(scheduler, [text(1), text(2)])
        self.assertTrue(futures[0].cancel())
        scheduler.start()
        futures[1].result(timeout=2)
        self.assertEqual(worker.calls[0][0][0][1], 2)
        self.assertEqual(scheduler.snapshot()["counts"]["cancelled_texts"], 1)

    def test_close_cancels_pending_requests_and_closes_worker(self):
        scheduler, worker = self.scheduler(max_batch_size=2)
        future = self.submit(scheduler, [text(1)])[0]
        scheduler.close()
        self.assertTrue(future.cancelled())
        self.assertTrue(worker.closed)
        with self.assertRaises(ServiceClosed):
            self.submit(scheduler, [text(2)])

    def test_malformed_inputs_rejected_before_queue_changes(self):
        scheduler, worker = self.scheduler()
        with self.assertRaises(ValueError):
            scheduler.submit([[1, 2], [3]], [[1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            self.submit(scheduler, [text(1, 129)])
        self.assertEqual(scheduler.pending, 0)

    def test_worker_error_reaches_all_futures_without_deadlocking(self):
        scheduler, worker = self.scheduler(max_batch_size=2, max_wait_ms=0)
        original = worker.predict
        worker.predict = lambda ids, mask: dict(logits=[[math.nan] * 4 for _ in ids], model_ms=1)
        futures = self.submit(scheduler, [text(1), text(2)])
        scheduler.start()
        for future in futures:
            with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                future.result(timeout=2)
        worker.predict = original
        self.assertEqual(self.submit(scheduler, [text(3)])[0].result(timeout=2)["logits"][0], 3)
        self.assertEqual(scheduler.snapshot()["counts"]["failed_texts"], 2)

    def test_softmax_semantics_and_loopback_validation(self):
        values = probabilities([1001.0, 1000.0, 999.0, 998.0])
        self.assertAlmostEqual(sum(values), 1.0)
        self.assertGreater(values[0], values[1])
        for host in ("127.0.0.1", "::1", "localhost"):
            self.assertTrue(is_loopback(host))
        for host in ("0.0.0.0", "::", "8.8.8.8", "example.com", None):
            self.assertFalse(is_loopback(host))


class PipeTests(unittest.TestCase):
    def test_pipe_protocol_ignores_diagnostics_and_keeps_matching_ids(self):
        script = """import json,sys
print(json.dumps({'event':'ready'}),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    print(json.dumps({'id':request['id'],'logits':[[row[1],0,0,0] for row in request['input_ids']], 'model_ms':1.25,'h2d_ms':0.2}),flush=True)
"""
        worker = PipeWorker([sys.executable, "-u", "-c", script], cwd=Path.cwd(), timeout=5)
        try:
            first = worker.predict([text(7)], [[1, 1, 1]])
            second = worker.predict([text(8)], [[1, 1, 1]])
            self.assertEqual(first["logits"][0][0], 7)
            self.assertEqual(second["logits"][0][0], 8)
            self.assertNotEqual(first["id"], second["id"])
        finally:
            worker.close()
        self.assertEqual(worker.process.poll(), 0)


class BenchmarkTests(unittest.TestCase):
    def test_http_load_accounting_deduplicates_batches_across_requests(self):
        lock = threading.Lock()
        counter = 0

        class Response:
            status = 200

            def __init__(self, batch_id):
                self.batch_id = batch_id

            def read(self):
                return json.dumps(dict(predictions=[dict(label_id=0, batch_id=self.batch_id,
                    batch_size=32, sequence_length=128, model_ms=2.0, h2d_ms=.1, d2h_ms=.05)],
                    timings=dict(model_ms=2.0, queue_ms=1.0))).encode()

        class Connection:
            def __init__(self, *args, **kwargs):
                pass

            def request(self, *args, **kwargs):
                nonlocal counter
                with lock:
                    self.batch_id = counter // 32
                    counter += 1

            def getresponse(self):
                return Response(self.batch_id)

            def close(self):
                pass

        with patch("serving_stage2.loadtest.http.client.HTTPConnection", Connection):
            result = run_cell("127.0.0.1", 8765, ["sample"], concurrency=8,
                requests=256, texts_per_request=1, warmup=0)
        self.assertEqual(result["completed_requests"], 256)
        self.assertEqual(result["error_rate"], 0)
        self.assertEqual(result["unique_batch_accounting"]["observed_batches"], 8)
        self.assertEqual(result["unique_batch_accounting"]["model_ms_sum"], 16.0)
        self.assertAlmostEqual(result["unique_batch_accounting"]["d2h_ms_sum"], .4)
        self.assertEqual(result["unique_batch_accounting"]["executed_tokens"], 256 * 128)


class InMemorySelector(selectors.BaseSelector):
    """Only task/timer callbacks are supported; no sockets are opened by tests."""
    def __init__(self, wakeup):
        self.wakeup = wakeup

    def register(self, fileobj, events, data=None):
        raise RuntimeError("Network I/O is intentionally unsupported in ASGI CPU tests")

    def unregister(self, fileobj):
        raise RuntimeError("No I/O registrations exist")

    def modify(self, fileobj, events, data=None):
        raise RuntimeError("No I/O registrations exist")

    def select(self, timeout=None):
        self.wakeup.wait(timeout)
        self.wakeup.clear()
        return []

    def get_map(self):
        return {}

    def close(self):
        self.wakeup.set()


class SocketFreeLoop(asyncio.SelectorEventLoop):
    # Windows asyncio normally allocates an internal TCP socketpair, even for
    # in-process ASGI calls. The model process's WFP block correctly denies it.
    # This CPU-only test loop uses a threading.Event; no firewall is changed.
    def __init__(self):
        self.wakeup = threading.Event()
        super().__init__(selector=InMemorySelector(self.wakeup))

    def _make_self_pipe(self):
        pass

    def _close_self_pipe(self):
        pass

    def _write_to_self(self):
        self.wakeup.set()


class FakeTokenizer:
    pad_token_id = 0

    def encode(self, texts):
        values = [text(int(value.split()[0]), len(value.split())) for value in texts]
        return values, [[1] * len(value) for value in values]


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
                     "FastAPI/httpx front-end packages are not installed")
class HTTPTests(unittest.IsolatedAsyncioTestCase):
    loop_factory = SocketFreeLoop

    async def client(self, app):
        import httpx
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")

    async def test_softmax_prediction_mapping_and_batch_time_counted_once(self):
        worker = FakeWorker()
        scheduler = BatchScheduler(worker, max_batch_size=4, max_wait_ms=0)
        app = create_app(scheduler, FakeTokenizer())
        async with app.router.lifespan_context(app):
            async with await self.client(app) as client:
                response = await client.post("/classify", json={"texts": ["3 a b", "1 a b", "2 a b"]})
                self.assertEqual(response.status_code, 200)
                value = response.json()
                self.assertEqual([x["logits"][0] for x in value["predictions"]], [3, 1, 2])
                for prediction in value["predictions"]:
                    self.assertAlmostEqual(sum(prediction["probabilities"]), 1.0)
                    self.assertEqual(prediction["label"], "World")
                self.assertEqual(value["timings"]["model_ms"], 1.0)
                metrics = (await client.get("/metrics")).json()
                self.assertEqual(metrics["batching"]["counts"]["completed_texts"], 3)
                self.assertEqual(metrics["http"]["completed"], 1)

    async def test_concurrent_requests_are_merged_with_individual_results(self):
        worker = FakeWorker()
        scheduler = BatchScheduler(worker, max_batch_size=4, max_wait_ms=100)
        app = create_app(scheduler, FakeTokenizer())
        async with app.router.lifespan_context(app):
            async with await self.client(app) as client:
                replies = await asyncio.gather(*(client.post("/classify", json={"text": f"{i} a b"}) for i in (1, 2, 3, 4)))
                self.assertEqual([x.status_code for x in replies], [200] * 4)
                self.assertEqual([x.json()["predictions"][0]["logits"][0] for x in replies], [1, 2, 3, 4])
                self.assertEqual(len(worker.calls), 1)
                self.assertEqual(scheduler.snapshot()["counts"]["batches"], 1)

    async def test_invalid_http_inputs_are_rejected_without_worker_execution(self):
        worker = FakeWorker()
        scheduler = BatchScheduler(worker)
        app = create_app(scheduler, FakeTokenizer(), max_body_bytes=200)
        invalid = [{}, {"text": ""}, {"texts": []}, {"texts": [3]}, {"text": "1 a b", "texts": ["1 a b"]},
                   {"text": "1 a b", "download": "https://example.com"}]
        async with app.router.lifespan_context(app):
            async with await self.client(app) as client:
                for payload in invalid:
                    self.assertEqual((await client.post("/classify", json=payload)).status_code, 422)
                self.assertEqual((await client.post("/classify", content=b"invalid json")).status_code, 422)
                self.assertEqual((await client.post("/classify", json={"text": "x" * 300})).status_code, 413)
                self.assertEqual(worker.calls, [])

    async def test_timeout_returns_504_and_running_batch_can_finish_before_close(self):
        worker = FakeWorker()
        release = threading.Event()
        original = worker.predict

        def blocked(ids, mask):
            if not release.wait(timeout=2):
                raise TimeoutError("Test did not release fake worker")
            return original(ids, mask)

        worker.predict = blocked
        scheduler = BatchScheduler(worker, max_batch_size=1, max_wait_ms=0)
        app = create_app(scheduler, FakeTokenizer(), request_timeout=.02)
        async with app.router.lifespan_context(app):
            try:
                async with await self.client(app) as client:
                    response = await client.post("/classify", json={"text": "1 a b"})
                    self.assertEqual(response.status_code, 504)
                    metrics = (await client.get("/metrics")).json()
                    self.assertEqual(metrics["http"]["timed_out"], 1)
            finally:
                release.set()
        self.assertTrue(worker.closed)
        self.assertEqual(scheduler.snapshot()["counts"]["completed_texts"], 1)

    async def test_queue_overflow_returns_429_and_remains_bounded(self):
        worker = FakeWorker()
        scheduler = BatchScheduler(worker, max_batch_size=1, queue_capacity=1, max_wait_ms=0)
        # The application lifespan is intentionally not started so work remains
        # queued; this isolates admission control from timing races.
        scheduler.submit([text(1)], [[1, 1, 1]])
        app = create_app(scheduler, FakeTokenizer())
        try:
            async with await self.client(app) as client:
                response = await client.post("/classify", json={"text": "2 a b"})
                self.assertEqual(response.status_code, 429)
                self.assertEqual(scheduler.pending, 1)
        finally:
            scheduler.close()


if __name__ == "__main__":
    unittest.main()
