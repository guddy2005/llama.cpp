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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from parkllm.infer import ParkLLMRouter


class LBHandler(BaseHTTPRequestHandler):
    router: ParkLLMRouter = None  # set in main
    protocol_version = "HTTP/1.1"

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            snap = self.router.snapshot()
            ok = any(w["healthy"] for w in snap["workers"])
            self._send(200 if ok else 503,
                       {"status": "ok" if ok else "degraded",
                        **{k: snap[k] for k in
                           ("queued", "active", "submitted",
                            "completed", "failed")}})
        elif self.path == "/stats":
            self._send(200, self.router.snapshot())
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
        t0 = time.time()
        fut = self.router.submit(job, req_id=None, session_id=sid,
                                 timeout=self.router.max_queue_wait + 60)
        try:
            result = fut.result(timeout=self.router.max_queue_wait + 120)
            self._send(200, result)
        except Exception as e:
            code = 503 if "queue" in str(e).lower() or \
                "healthy" in str(e).lower() else 500
            self._send(code, {"error": f"{type(e).__name__}: {e}",
                              "elapsed_s": round(time.time() - t0, 2)})

    def log_message(self, fmt, *args):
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
    args = ap.parse_args()

    urls = []
    for w in args.workers.split(","):
        w = w.strip()
        urls.append(w if w.startswith("http") else "http://" + w)

    router = ParkLLMRouter(urls, max_queue=args.max_queue,
                           max_queue_wait=args.queue_timeout)
    if args.inflight:
        for wk in router.workers:
            wk.max_inflight = args.inflight
            wk.sem = __import__("threading").Semaphore(args.inflight)

    LBHandler.router = router
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), LBHandler)
    print(f"parkllm lb on :{args.port} -> {urls} "
          f"(queue={args.max_queue}, timeout={args.queue_timeout}s)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
