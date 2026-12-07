"""JSON pipe transport: the model worker does not need any socket permission."""
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import uuid


class PipeWorker:
    def __init__(self, command, *, cwd, timeout=120, stderr_path=None):
        if not command or not Path(command[0]).is_absolute():
            raise ValueError("Worker command needs an absolute executable path")
        self.timeout = timeout
        self.responses = queue.Queue()
        self.failure = None
        self.stderr_file = None
        if stderr_path:
            self.stderr_file = Path(stderr_path).open("a", encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr_file, text=True,
            encoding="utf-8", bufsize=1, creationflags=flags, shell=False)
        self.reader = threading.Thread(target=self._read, name="worker-pipe-reader", daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    logging.warning("Worker emitted a non-JSON diagnostic line")
                    continue
                if isinstance(value, dict) and "id" in value:
                    self.responses.put(value)
                elif isinstance(value, dict) and value.get("event"):
                    logging.info("Worker event: %s", value["event"])
            self.responses.put({"transport_error": "Worker stdout closed"})
        except Exception as exc:
            self.responses.put({"transport_error": type(exc).__name__})

    def predict(self, input_ids, attention_mask):
        if self.failure:
            raise RuntimeError(self.failure)
        request_id = uuid.uuid4().hex
        request = dict(id=request_id, op="predict", input_ids=input_ids, attention_mask=attention_mask)
        if self.process.poll() is not None:
            raise RuntimeError("Isolated inference worker has exited")
        self.process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        try:
            result = self.responses.get(timeout=self.timeout)
        except queue.Empty as exc:
            self.failure = "Isolated inference worker timed out"
            raise TimeoutError(self.failure) from exc
        if result.get("transport_error"):
            self.failure = result["transport_error"]
            raise RuntimeError(self.failure)
        if result.get("id") != request_id:
            self.failure = "Worker response ID mismatch"
            raise RuntimeError(self.failure)
        if result.get("error"):
            raise RuntimeError("Inference worker rejected a request: " + str(result["error"]))
        return result

    def close(self):
        if self.process.poll() is None:
            # EOF lets the worker leave its budget context and save its receipt.
            self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Worker did not exit after stdin EOF; it was not forcibly killed") from exc
        self.process.stdout.close()
        self.reader.join(timeout=1)
        if self.stderr_file:
            self.stderr_file.close()
