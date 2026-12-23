#!/usr/bin/env python3
"""ParkLLM load balancer: single HTTP entrypoint -> N llama-server workers.

Exposes OpenAI-compatible /v1/chat/completions and /completion plus
/health and /stats. Uses ParkLLMRouter (least-outstanding-request,
bounded queue, health checks, timeouts).

Usage:
    python3.9 -m parkllm.lb --workers 9931,9932 --port 9930
    python3.9 -m parkllm.lb --workers 9931,9932,9933 --port 9930 \
        --max-queue 512 --queue-timeout 30
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from parkllm.infer import ParkLLMRouter

_REQ_LOG_LOCK = threading.Lock()
_REQ_LOG_FH = None


def req_log(rec):
    global _REQ_LOG_FH
    if _REQ_LOG_FH is None:
        return
    with _REQ_LOG_LOCK:
        _REQ_LOG_FH.write(json.dumps(rec) + "\n")
        _REQ_LOG_FH.flush()


class LBHandler(BaseHTTPRequestHandler):
    router: "ParkLLMRouter | None" = None  # set in main
    protocol_version = "HTTP/1.1"

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        router = self.router
        assert router is not None
        if self.path == "/health":
            snap = router.snapshot()
            ok = any(w["healthy"] for w in snap["workers"])
            self._send(200 if ok else 503,
                       {"status": "ok" if ok else "degraded",
                        **{k: snap[k] for k in
                           ("queued", "active", "submitted",
                            "completed", "failed")}})
        elif self.path == "/stats":
            self._send(200, router.snapshot())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/completion", "/v1/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._send(400, {"error": f"bad json: {e}"})
            return
        endpoint = self.path
        job = dict(payload)
        job["_endpoint"] = endpoint
        # chat completions need a slot/session id for isolation tracking
        sid = payload.get("user") or payload.get("session_id") \
            or self.headers.get("X-Session-Id")
        req_id = payload.get("req_id") or \
            f"{int(time.time()*1000)}-{threading.get_ident()}"
        router = self.router
        assert router is not None
        t0 = time.time()
        fut = router.submit(job, req_id=req_id, session_id=sid,
                            timeout=router.max_queue_wait + 60)
        try:
            result = fut.result(timeout=router.max_queue_wait + 120)
            total = time.time() - t0
            worker_url = result.pop("_worker", None) \
                if isinstance(result, dict) else None
            tm = (result or {}).get("timings", {}) \
                if isinstance(result, dict) else {}
            req_log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "req_id": req_id, "session_id": sid,
                     "endpoint": endpoint, "worker": worker_url,
                     "total_s": round(total, 3),
                     "prefill_ms": tm.get("prompt_ms"),
                     "decode_ms": tm.get("predicted_ms"),
                     "completion_tokens":
                         (result or {}).get("tokens_predicted")
                         if isinstance(result, dict) else None,
                     "error": None})
            self._send(200, result)
        except Exception as e:
            total = time.time() - t0
            req_log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "req_id": req_id, "session_id": sid,
                     "endpoint": endpoint, "worker": None,
                     "total_s": round(total, 3),
                     "error": f"{type(e).__name__}: {e}"})
            code = 503 if "queue" in str(e).lower() or \
                "healthy" in str(e).lower() else 500
            self._send(code, {"error": f"{type(e).__name__}: {e}",
                              "elapsed_s": round(total, 2)})

    def log_message(self, format, *args):
        pass  # quiet; stats via /stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", required=True,
                    help="comma-separated host:port list")
    ap.add_argument("--port", type=int, default=9930)
    ap.add_argument("--max-queue", type=int, default=512)
    ap.add_argument("--queue-timeout", type=float, default=300.0)
    ap.add_argument("--inflight", type=int, default=0,
                    help="per-worker max inflight (0=auto from slots)")
    ap.add_argument("--req-log", default=None,
                    help="jsonl path for per-request records")
    args = ap.parse_args()

    global _REQ_LOG_FH
    if args.req_log:
        from pathlib import Path
        p = Path(args.req_log)
        p.parent.mkdir(parents=True, exist_ok=True)
        _REQ_LOG_FH = open(p, "a")

    urls = []
    for w in args.workers.split(","):
        w = w.strip()
        urls.append(w if w.startswith("http") else "http://" + w)

    router = ParkLLMRouter(urls, max_queue=args.max_queue,
                           max_queue_wait=args.queue_timeout,
                           per_worker_inflight=args.inflight or None)

    LBHandler.router = router
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), LBHandler)
    print(f"parkllm lb on :{args.port} -> {urls} "
          f"(queue={args.max_queue}, timeout={args.queue_timeout}s, "
          f"inflight={args.inflight or 'auto'})")

    def _shutdown(signum, frame):
        print("shutting down lb", flush=True)
        srv.shutdown()
        router.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
