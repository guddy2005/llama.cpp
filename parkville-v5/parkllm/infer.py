#!/usr/bin/env python3
"""ParkLLM inference router: async queue + least-outstanding-request routing.

Thread-based dispatcher (works inside the existing threaded Agent API without
blocking its event loop). Accepts concurrent submissions, keeps a bounded
waiting queue, dispatches to the least-loaded healthy llama-server worker,
and tracks active/queued/completed counts.

Usage:
    from parkllm.infer import ParkLLMRouter
    router = ParkLLMRouter(["http://127.0.0.1:9931", "http://127.0.0.1:9932"])
    fut = router.submit({"prompt": "...", "n_predict": 128},
                        req_id="r1", session_id="s1", timeout=120)
    result = fut.result()
"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import Future


class Worker:
    def __init__(self, url, max_inflight=None):
        self.url = url.rstrip("/")
        self.name = self.url.rsplit(":", 1)[-1] or self.url
        self.max_inflight = max_inflight or 4
        self.sem = threading.Semaphore(self.max_inflight)
        self.in_flight = 0
        self.healthy = True
        self.fail_count = 0
        self.completed = 0
        self.failed = 0
        self._lock = threading.Lock()

    def acquire(self):
        with self._lock:
            self.in_flight += 1
        self.sem.acquire()

    def release(self):
        self.sem.release()
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)

    def load(self):
        with self._lock:
            return self.in_flight


class ParkLLMRouter:
    """Bounded async queue + least-loaded worker dispatch."""

    def __init__(self, urls, max_queue=256, health_interval=8.0,
                 max_queue_wait=300.0, per_worker_inflight=None):
        self.workers = [Worker(u, per_worker_inflight)
                        for u in urls]
        self.pending = queue.Queue(maxsize=max_queue)
        self.max_queue_wait = max_queue_wait
        self.stats = {"submitted": 0, "completed": 0, "failed": 0,
                      "timed_out": 0, "queue_full": 0,
                      "queue_wait_total_s": 0.0, "dispatched": 0}
        self._stats_lock = threading.Lock()
        self._stop = threading.Event()
        self._dispatcher = threading.Thread(target=self._dispatch_loop,
                                            daemon=True,
                                            name="parkllm-dispatcher")
        self._dispatcher.start()
        if health_interval > 0:
            threading.Thread(target=self._health_loop,
                             args=(health_interval,), daemon=True,
                             name="parkllm-health").start()

    # ---------------- public API ----------------

    def submit(self, payload, req_id=None, session_id=None,
               timeout=300.0):
        """Enqueue a /completion-style payload. Returns Future."""
        fut = Future()
        job = {"payload": payload, "req_id": req_id,
               "session_id": session_id, "timeout": timeout,
               "enqueued": time.time(), "future": fut}
        try:
            self.pending.put_nowait(job)
        except queue.Full:
            with self._stats_lock:
                self.stats["queue_full"] += 1
            fut.set_exception(QueueFullError(
                f"inference queue full ({self.pending.maxsize})"))
            return fut
        with self._stats_lock:
            self.stats["submitted"] += 1
        return fut

    def snapshot(self):
        with self._stats_lock:
            s = dict(self.stats)
        s["queued"] = self.pending.qsize()
        s["active"] = sum(w.load() for w in self.workers)
        s["workers"] = [{"url": w.url, "in_flight": w.load(),
                         "healthy": w.healthy,
                         "max_inflight": w.max_inflight,
                         "completed": w.completed,
                         "failed": w.failed} for w in self.workers]
        return s

    def shutdown(self):
        self._stop.set()

    # ---------------- internals ----------------

    def _pick_worker(self, job=None):
        healthy = [w for w in self.workers if w.healthy]
        if not healthy:
            return None
        # session-affinity: same session_id -> same worker keeps its
        # KV/prefix cache warm (cache-aware routing)
        sid = (job or {}).get("session_id")
        if sid and len(self.workers) > 1:
            pref = self.workers[
                hash(sid) % len(self.workers)]
            if pref in healthy and pref.load() < pref.max_inflight:
                return pref
        return min(healthy, key=lambda w: w.load() / max(w.max_inflight, 1))

    def _dispatch_loop(self):
        while not self._stop.is_set():
            try:
                job = self.pending.get(timeout=0.5)
            except queue.Empty:
                continue
            wait = time.time() - job["enqueued"]
            if wait > self.max_queue_wait or job["future"].cancelled():
                with self._stats_lock:
                    self.stats["timed_out"] += 1
                if not job["future"].done():
                    job["future"].set_exception(
                        TimeoutError("queue wait exceeded"))
                continue
            worker = self._pick_worker(job)
            if worker is None:
                # all workers unhealthy: requeue once, else fail
                try:
                    self.pending.put(job, timeout=5)
                except queue.Full:
                    with self._stats_lock:
                        self.stats["failed"] += 1
                    if not job["future"].done():
                        job["future"].set_exception(
                            RuntimeError("no healthy workers"))
                continue
            waited = time.time() - job["enqueued"]
            with self._stats_lock:
                self.stats["queue_wait_total_s"] += waited
                self.stats["dispatched"] += 1
            threading.Thread(target=self._run_job,
                             args=(worker, job), daemon=True,
                             name=f"parkllm-job-{job['req_id']}").start()

    def _run_job(self, worker, job):
        fut = job["future"]
        worker.acquire()
        try:
            if fut.cancelled():
                return
            payload = dict(job["payload"])
            endpoint = payload.pop("_endpoint", "/completion")
            result = self._http_post(worker.url + endpoint,
                                     payload, job["timeout"])
            if isinstance(result, dict):
                result["_worker"] = worker.url
            if not fut.done():
                fut.set_result(result)
                with self._stats_lock:
                    self.stats["completed"] += 1
                worker.completed += 1
        except Exception as e:
            worker.fail_count += 1
            worker.failed += 1
            if worker.fail_count >= 3:
                worker.healthy = False
            with self._stats_lock:
                self.stats["failed"] += 1
            if not fut.done():
                fut.set_exception(e)
        finally:
            worker.release()

    @staticmethod
    def _http_post(url, payload, timeout):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def _health_loop(self, interval):
        while not self._stop.wait(interval):
            for w in self.workers:
                try:
                    with urllib.request.urlopen(w.url + "/health",
                                                timeout=5) as r:
                        ok = r.status == 200
                except Exception:
                    ok = False
                w.healthy = ok
                if ok:
                    w.fail_count = 0


class QueueFullError(Exception):
    pass
