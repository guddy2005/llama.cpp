"""KB-first proxy for the Parkville voice agent.

Loads kb/facts.json ONCE into memory at startup. Every request is checked
against the knowledge base first (microseconds); only misses are forwarded
to llama-server. Facts never touch the LLM, so they cannot be hallucinated.

Run:
    python3.9 kb_proxy.py            # listens on 127.0.0.1:8400

Agent integration: point the agent's LLM endpoint at
    POST http://127.0.0.1:8400/ask   {"text": "..."}
instead of llama-server directly.
"""
import json
import os
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kb_lookup import KnowledgeBase

HOST = os.environ.get("KB_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("KB_PROXY_PORT", "8400"))
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8399")
LLM_MODEL = os.environ.get("LLM_MODEL", "parkville")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "80"))

SYSTEM = ("You are a helpful voice sales assistant for the Parkville community at "
          "Hiranandani Parks, Oragadam. Rules: match the caller's language and script - "
          "English callers get English, Roman Hindi callers get Roman Hindi, Devanagari "
          "Hindi callers get pure Devanagari Hindi. Keep replies short and natural, maximum "
          "22 words, easy to understand on a voice call. Answer the question fully and "
          "directly. Never state prices or possession dates yourself; suggest the Sales "
          "Manager or a site visit for those. Never add unconfirmed project or builder "
          "names. End with a call to action to visit the site or connect with the Sales "
          "Manager only when the caller shows buying intent or asks about booking, "
          "pricing or possession - otherwise just answer.")

KB = KnowledgeBase()  # loaded once, lives in memory for the process lifetime


def llm_answer(text):
    """Forward to llama-server /v1/chat/completions, return reply text."""
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.3,
        "stream": False,
    }
    req = urllib.request.Request(
        LLM_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"].strip()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "facts": len(KB.facts)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ask":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            text = (body.get("text") or body.get("question") or "").strip()
            if not text:
                self._send(400, {"error": "empty text"})
                return
        except Exception as e:
            self._send(400, {"error": f"bad request: {e}"})
            return

        hit = KB.answer(text)
        if hit:
            self._send(200, {
                "source": "kb",
                "id": hit["id"],
                "lang": hit["lang"],
                "answer": hit["answer"],
                "score": round(hit["score"], 3),
            })
            return

        try:
            ans = llm_answer(text)
        except Exception as e:
            self._send(502, {"error": f"llm error: {e}", "source": "none"})
            return
        self._send(200, {"source": "llm", "answer": ans})

    def log_message(self, fmt, *args):
        sys.stderr.write("[kb_proxy] " + fmt % args + "\n")


def main():
    print(f"kb_proxy on http://{HOST}:{PORT} - {len(KB.facts)} facts loaded, "
          f"LLM upstream {LLM_URL}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
