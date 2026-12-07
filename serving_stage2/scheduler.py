"""Bounded, dropless inference batching. This module never imports ML libraries."""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
import math
import threading
import time


class QueueFull(RuntimeError):
    pass


class ServiceClosed(RuntimeError):
    pass


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


@dataclass
class Item:
    ids: list
    mask: list
    arrived: float
    future: Future
    bucket: int


class BatchScheduler:
    """One backend caller; many producers. No token dropping or capacity padding.

    In dynamic mode each text is queued in its length bucket. The oldest queued
    head determines the next bucket, preventing starvation by long requests.
    max_wait_ms caps intentional coalescing, not queueing behind GPU work.
    Direct mode keeps each HTTP request as a separate batch; it never merges
    requests. Both modes pad only to the configured sequence-length bucket.
    """

    def __init__(self, backend, *, max_batch_size=32, max_wait_ms=2.0,
                 buckets=(32, 64, 128), queue_capacity=1024, mode="dynamic",
                 pad_token_id=0, history_size=4096):
        if max_batch_size < 1 or queue_capacity < max_batch_size:
            raise ValueError("queue_capacity must be >= max_batch_size >= 1")
        if max_wait_ms < 0 or not math.isfinite(max_wait_ms):
            raise ValueError("max_wait_ms must be finite and nonnegative")
        if mode not in {"direct", "dynamic"}:
            raise ValueError("mode must be direct or dynamic")
        if not buckets or tuple(sorted(set(buckets))) != tuple(buckets) or buckets[0] < 1:
            raise ValueError("buckets must be increasing positive integers")
        self.backend = backend
        self.max_batch_size = max_batch_size
        self.max_wait_seconds = max_wait_ms / 1000.0
        self.buckets = tuple(buckets)
        self.queue_capacity = queue_capacity
        self.mode = mode
        self.pad_token_id = pad_token_id
        self.condition = threading.Condition()
        self.queues = {bucket: deque() for bucket in self.buckets}
        self.direct = deque()
        self.pending = 0
        self.closed = False
        self.thread = None
        self.started_at = time.monotonic()
        self.counts = dict(accepted_texts=0, completed_texts=0, failed_texts=0,
                           cancelled_texts=0, rejected_requests=0, batches=0,
                           real_tokens=0, executed_tokens=0)
        self.history = deque(maxlen=history_size)
        self.queue_times = deque(maxlen=history_size)

    def start(self):
        with self.condition:
            if self.closed:
                raise ServiceClosed("Scheduler is closed")
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="inference-batcher", daemon=True)
                self.thread.start()
        return self

    def _bucket(self, length):
        for bucket in self.buckets:
            if length <= bucket:
                return bucket
        raise ValueError("Input exceeds the maximum configured sequence length")

    def submit(self, input_ids, attention_mask):
        if not input_ids or len(input_ids) != len(attention_mask):
            raise ValueError("Expected equal, nonempty input and mask batches")
        if self.mode == "direct" and len(input_ids) > self.max_batch_size:
            raise ValueError("A direct request exceeds max_batch_size")
        items = []
        arrived = time.monotonic()
        for ids, mask in zip(input_ids, attention_mask):
            if not ids or len(ids) != len(mask) or any(x not in (0, 1) for x in mask):
                raise ValueError("Each input needs a nonempty matching binary mask")
            if not all(isinstance(x, int) and x >= 0 for x in ids):
                raise ValueError("Token IDs must be nonnegative integers")
            items.append(Item(list(ids), list(mask), arrived, Future(), self._bucket(len(ids))))
        with self.condition:
            if self.closed:
                raise ServiceClosed("Scheduler is closed")
            if self.pending + len(items) > self.queue_capacity:
                self.counts["rejected_requests"] += 1
                raise QueueFull("Inference queue capacity exceeded")
            if self.mode == "direct":
                self.direct.append(items)
            else:
                for item in items:
                    self.queues[item.bucket].append(item)
            self.pending += len(items)
            self.counts["accepted_texts"] += len(items)
            self.condition.notify_all()
        return [item.future for item in items]

    def _take(self):
        with self.condition:
            while True:
                if self.closed:
                    return None
                if self.mode == "direct":
                    if self.direct:
                        items = self.direct.popleft()
                        self.pending -= len(items)
                        return items
                else:
                    for queue in self.queues.values():
                        while queue and queue[0].future.cancelled():
                            queue.popleft()
                            self.pending -= 1
                            self.counts["cancelled_texts"] += 1
                    available = [q for q in self.queues.values() if q]
                    if available:
                        queue = min(available, key=lambda q: q[0].arrived)
                        remaining = queue[0].arrived + self.max_wait_seconds - time.monotonic()
                        if len(queue) >= self.max_batch_size or remaining <= 0:
                            items = [queue.popleft() for _ in range(min(len(queue), self.max_batch_size))]
                            self.pending -= len(items)
                            return items
                        self.condition.wait(timeout=remaining)
                        continue
                self.condition.wait()

    def _run(self):
        while True:
            items = self._take()
            if items is None:
                return
            active = [item for item in items if item.future.set_running_or_notify_cancel()]
            with self.condition:
                self.counts["cancelled_texts"] += len(items) - len(active)
            if not active:
                continue
            length = max(item.bucket for item in active)
            ids = [item.ids + [self.pad_token_id] * (length - len(item.ids)) for item in active]
            mask = [item.mask + [0] * (length - len(item.mask)) for item in active]
            dispatch = time.monotonic()
            queue_ms = [(dispatch - item.arrived) * 1000 for item in active]
            try:
                result = self.backend.predict(ids, mask)
                logits = result["logits"]
                if len(logits) != len(active) or any(len(row) != 4 for row in logits):
                    raise RuntimeError("Worker returned an invalid logits shape")
                if not all(math.isfinite(float(v)) for row in logits for v in row):
                    raise RuntimeError("Worker returned nonfinite logits")
                model_ms = float(result["model_ms"])
                h2d_ms = float(result.get("h2d_ms", 0.0))
                d2h_ms = float(result.get("d2h_ms", 0.0))
                construction_ms = float(result.get("construction_ms", 0.0))
                if not all(math.isfinite(v) and v >= 0 for v in (model_ms, h2d_ms, d2h_ms, construction_ms)):
                    raise RuntimeError("Worker returned invalid timing")
                backend_wall_ms = (time.monotonic() - dispatch) * 1000
                with self.condition:
                    self.counts["batches"] += 1
                    batch_id = self.counts["batches"]
                    real_tokens = sum(sum(row) for row in mask)
                    executed_tokens = length * len(active)
                    self.counts["completed_texts"] += len(active)
                    self.counts["real_tokens"] += real_tokens
                    self.counts["executed_tokens"] += executed_tokens
                    self.queue_times.extend(queue_ms)
                    self.history.append(dict(batch_id=batch_id, batch_size=len(active),
                        sequence_length=length, real_tokens=real_tokens,
                        executed_tokens=executed_tokens, model_ms=model_ms,
                        h2d_ms=h2d_ms, d2h_ms=d2h_ms, construction_ms=construction_ms,
                        backend_wall_ms=backend_wall_ms))
                for item, row, wait_ms in zip(active, logits, queue_ms):
                    item.future.set_result(dict(logits=row, batch_id=batch_id,
                        batch_size=len(active), sequence_length=length,
                        queue_ms=wait_ms, model_ms=model_ms, h2d_ms=h2d_ms,
                        d2h_ms=d2h_ms, construction_ms=construction_ms, backend_wall_ms=backend_wall_ms))
            except Exception as exc:
                with self.condition:
                    self.counts["failed_texts"] += len(active)
                for item in active:
                    item.future.set_exception(exc)

    def snapshot(self):
        with self.condition:
            history = list(self.history)
            queue_times = list(self.queue_times)
            counts = dict(self.counts)
            pending = self.pending
        model_times = [x["model_ms"] for x in history]
        return dict(mode=self.mode, max_batch_size=self.max_batch_size,
                    max_wait_ms=self.max_wait_seconds * 1000,
                    buckets=list(self.buckets), queue_capacity=self.queue_capacity,
                    queued_texts=pending, uptime_seconds=time.monotonic() - self.started_at,
                    counts=counts,
                    padding_fraction=(1 - counts["real_tokens"] / counts["executed_tokens"]
                                      if counts["executed_tokens"] else None),
                    recent_queue_ms={str(q): percentile(queue_times, q) for q in (.5, .95, .99)},
                    recent_model_ms={str(q): percentile(model_times, q) for q in (.5, .95, .99)},
                    recent_batches=history,
                    timing_note="max_wait_ms bounds intentional batch coalescing; GPU backlog may add queue time")

    def close(self, timeout=30):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            queued = [item for queue in self.queues.values() for item in queue]
            queued.extend(item for group in self.direct for item in group)
            for item in queued:
                item.future.cancel()
            self.counts["cancelled_texts"] += len(queued)
            self.pending = 0
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise TimeoutError("Backend is still running; worker shutdown was not forced")
        close = getattr(self.backend, "close", None)
        if close:
            close()
