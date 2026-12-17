"""KB-first transparent proxy for the Parkville voice agent.

Loads kb/facts.json ONCE into memory at startup. Intercepts
POST /v1/chat/completions: the last user message is checked against the
knowledge base first (microseconds); hits get an instant OpenAI-format
reply, misses are forwarded to llama-server unchanged. Every other
endpoint is proxied through, so the agent needs no code changes - just
point LLM_BASE_URL at this proxy.

Run:
    python3.9 kb_proxy.py            # listens on 127.0.0.1:8400
    LLM_URL=http://127.0.0.1:8399 python3.9 kb_proxy.py
"""
import json
import os
import sys
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kb_lookup import KnowledgeBase

HOST = os.environ.get("KB_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("KB_PROXY_PORT", "8400"))
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8399").rstrip("/")

KB = KnowledgeBase()  # loaded once, lives in memory for the process lifetime

SYSTEM = ("You are a helpful voice sales assistant for the Parkville community "
          "at Hiranandani Parks, Oragadam. Rules: match the caller's language "
          "and script - English callers get English, Roman Hindi callers get "
          "Roman Hindi, Devanagari Hindi callers get pure Devanagari Hindi. "
          "Keep replies natural and conversational, easy to understand on a "
          "voice call. Answer the question fully and directly. Never state "
          "prices or possession dates yourself; suggest the Sales Manager "
          "for those. Never add unconfirmed project or builder "
          "names.")

HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te",
              "trailers", "upgrade", "proxy-authorization", "proxy-authenticate"}


def kb_chat_response(answer, model="parkville"):
    """OpenAI chat.completion shape for a KB hit."""
    return {
        "id": "chatcmpl-kb",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def last_user_text(payload):
    msgs = payload.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):  # multimodal parts
                return " ".join(p.get("text", "") for p in c
                               if isinstance(p, dict)).strip()
    return ""


def forward(method, path, body, headers):
    """Relay a request to the upstream llama-server."""
    url = LLM_URL + path
    data = body if body else None
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in headers.items():
        if k.lower() not in HOP_BY_HOP and k.lower() != "content-length" \
                and k.lower() != "host":
            req.add_header(k, v)
    if data is not None and "Content-Type" not in req.headers:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _relay(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype or "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            # richer health: proxy is up AND upstream reachable
            up_status, up_body, _ = forward("GET", "/health", None, {})
            try:
                up = json.loads(up_body)
            except Exception:
                up = {"ok": False}
            self._send_json(200, {
                "ok": True, "proxy": "kb", "facts": len(KB.facts),
                "upstream_ok": up.get("ok", up_status == 200),
                "upstream": LLM_URL,
            })
            return
        status, body, ctype = forward("GET", self.path, None, self.headers)
        self._relay(status, body, ctype)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""

        # convenience endpoint for testing: {"text": "..."}
        if self.path == "/ask":
            try:
                text = (json.loads(body).get("text") or "").strip()
            except Exception:
                text = ""
            if not text:
                self._send_json(400, {"error": "empty text"})
                return
            hit = KB.answer(text)
            if hit:
                self._send_json(200, {"source": "kb", "id": hit["id"],
                                      "lang": hit["lang"],
                                      "answer": hit["answer"],
                                      "score": round(hit["score"], 3)})
                return
            status, resp, _ = forward(
                "POST", "/v1/chat/completions",
                json.dumps({"model": "parkville", "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": text}],
                    "max_tokens": 150, "temperature": 0.3,
                    "stream": False}).encode(), self.headers)
            try:
                ans = json.loads(resp)["choices"][0]["message"]["content"]
                self._send_json(200, {"source": "llm", "answer": ans})
            except Exception:
                self._relay(status, resp, "application/json")
            return

        # KB interception point: OpenAI chat completions
        if self.path.rstrip("/").endswith("/v1/chat/completions"):
            try:
                payload = json.loads(body)
            except Exception:
                payload = {}
            text = last_user_text(payload)
            if text:
                hit = KB.answer(text)
                if hit:
                    self._send_json(200, kb_chat_response(
                        hit["answer"], payload.get("model", "parkville")))
                    return

        status, resp, ctype = forward("POST", self.path, body, self.headers)
        self._relay(status, resp, ctype)

    def log_message(self, fmt, *args):
        sys.stderr.write("[kb_proxy] " + fmt % args + "\n")


def main():
    print(f"kb_proxy on http://{HOST}:{PORT} - {len(KB.facts)} facts loaded, "
          f"upstream {LLM_URL}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
