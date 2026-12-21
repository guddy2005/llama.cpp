"""Parkville AI Sales Agent - unified text server.

Endpoints:
  POST /chat  {"message": "...", "session_id": "optional"}
      -> {"response", "session_id", "tier": "kb"|"llm"|"refusal",
          "latency_ms", "language", "subquestions"}
  GET  /ask?q=...   quick test (no session)
  GET  /health

Tier routing:
  T1 kb_lookup  -> verified facts.json answer, ~1ms, no LLM.
  T2 hybrid RAG -> retrieval + confidence gate + llama-server LLM.
  T3 refusal    -> low confidence, no hallucination.

Run:
  python3.9 -m agent.server --llm-url http://127.0.0.1:8472 \
      --port 8090
"""
import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kb_runtime"))

SESSIONS = {}          # session_id -> RagAnswerer
MAX_SESSIONS = 500


class _LazyRetriever:
    """Defers HybridRetriever+embedder load until first RAG query.
    KB fast-path answers never wait for the ~10-20s embedder init."""

    def __init__(self):
        self._r = None
        self._lock = threading.Lock()

    def _get(self):
        if self._r is None:
            with self._lock:
                if self._r is None:
                    from knowledge.hybrid_retriever import HybridRetriever
                    self._r = HybridRetriever()
                    self._r.ensure()
        return self._r

    def context_block(self, *a, **k):
        return self._get().context_block(*a, **k)


_SHARED = {}  # retriever/llm/kb built once, shared across sessions


def _log(*a):
    print(*a, file=sys.stderr, flush=True)


def _shared():
    if not _SHARED:
        from inference.rag_answerer import (make_http_llm,
                                            make_http_llm_stream)
        from kb_lookup import KnowledgeBase
        _SHARED["retriever"] = _LazyRetriever()
        _SHARED["kb"] = KnowledgeBase()
        _SHARED["llm"] = (make_http_llm(LLM_URL, model_id=MODEL_ID,
                                        log=_log)
                          if LLM_URL else None)
        _SHARED["llm_stream"] = (make_http_llm_stream(
            LLM_URL, model_id=MODEL_ID) if LLM_URL else None)
    return _SHARED


def get_answerer(session_id):
    """-> (answerer, session_id). Creates session if needed."""
    from inference.rag_answerer import RagAnswerer
    if session_id and session_id in SESSIONS:
        return SESSIONS[session_id], session_id
    if len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))
    sh = _shared()
    sid = session_id or uuid.uuid4().hex[:12]
    SESSIONS[sid] = RagAnswerer(
        retriever=sh["retriever"], llm=sh["llm"], log=_log,
        llm_stream=sh.get("llm_stream"),
        kb_lookup=lambda q: sh["kb"].answer(q))
    return SESSIONS[sid], sid


LLM_URL = None
MODEL_ID = "local"


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/health":
            return self._json(200, {"status": "ok", "sessions": len(SESSIONS)})
        if u.path == "/ask":
            q = parse_qs(u.query).get("q", [""])[0]
            return self._json(200, self._answer(q, None))
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path not in ("/chat", "/chat/stream"):
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._json(400, {"error": "bad json"})
        msg = (body.get("message") or "").strip()
        if not msg:
            return self._json(400, {"error": "empty message"})
        sid = body.get("session_id")
        if u.path == "/chat/stream":
            return self._chat_stream(msg, sid)
        return self._json(200, self._answer(msg, sid))

    def _chat_stream(self, msg, sid):
        """Server-Sent Events: token deltas + done/replace events."""
        try:
            ans, sid = get_answerer(sid)
        except Exception as e:
            return self._json(200, {"error": f"init failed: {e}"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        t0 = time.time()
        try:
            for ev in ans.respond_stream(msg):
                ev.setdefault("session_id", sid)
                if ev.get("event") == "done":
                    ev["latency_ms"] = round((time.time() - t0) * 1000)
                payload = json.dumps(ev, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            # explicit terminator so clients stop reading immediately
            # instead of waiting for connection close
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            err = json.dumps({"event": "error", "error": str(e)},
                             ensure_ascii=False)
            try:
                self.wfile.write(f"data: {err}\n\n".encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass

    def _answer(self, msg, sid):
        t0 = time.time()
        try:
            ans, sid = get_answerer(sid)
        except Exception as e:
            return {"error": f"init failed: {e}"}
        try:
            out = ans.respond(msg)
        except Exception as e:
            return {"error": f"answer failed: {e}"}
        ms = round((time.time() - t0) * 1000)
        tiers = out.get("tiers") or []
        if tiers and all(t == "kb" for t in tiers):
            tier = "kb"
        elif tiers and all(t == "refusal" for t in tiers):
            tier = "refusal"
        elif "kb" in tiers:
            tier = "mixed"
        else:
            tier = "llm"
        return {
            "response": out["response"],
            "session_id": sid,
            "tier": tier,
            "latency_ms": ms,
            "language": out.get("language"),
            "subquestions": out.get("subquestions"),
        }

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    global LLM_URL, MODEL_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-url", default="http://127.0.0.1:8472")
    ap.add_argument("--model-id", default="local")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    LLM_URL = args.llm_url
    MODEL_ID = args.model_id
    print(f"Parkville agent on :{args.port}  llm={LLM_URL} model={MODEL_ID}")

    # warm the retriever/embedder in background so the first RAG query
    # does not pay the ~10s cold-load cost; KB answers stay instant
    def _warm():
        try:
            _shared()["retriever"]._get()
            _log("[warm] retriever ready")
        except Exception as e:
            _log(f"[warm] retriever failed: {e}")
    threading.Thread(target=_warm, daemon=True).start()

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
