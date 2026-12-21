"""Interactive CLI for the Parkville agent server.

Usage:
    python3.9 -m agent.chat_cli --url http://127.0.0.1:8474

Uses /chat/stream (SSE) so LLM answers print token-by-token; falls back
to /chat if the server is older. Keeps one session_id so follow-ups
work. Type 'exit' or Ctrl+C to quit.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def chat(url: str, session_id: str | None, message: str) -> dict:
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        url.rstrip("/") + "/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))


def chat_stream(url: str, session_id: str | None, message: str):
    """Yield (kind, payload): ('token', text) | ('done', dict) |
    ('replace', text)."""
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/stream",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except Exception:
                continue
            yield ev


def ask_stream(args, session_id, q):
    """Returns (session_id, final_response, meta_str)."""
    sid = session_id
    full = ""
    done = None
    replaced = False
    for ev in chat_stream(args.url, session_id, q):
        sid = ev.get("session_id", sid)
        kind = ev.get("event")
        if kind == "token":
            full += ev.get("text", "")
            sys.stdout.write(ev.get("text", ""))
            sys.stdout.flush()
        elif kind == "replace":
            replaced = True
            full = ev.get("text", "")
            print("\r" + " " * 60 + "\r", end="")
            sys.stdout.write(full)
            sys.stdout.flush()
        elif kind == "done":
            done = ev
        elif kind == "error":
            raise RuntimeError(ev.get("error", "stream error"))
    print()
    if done:
        return sid, done.get("response", full), \
            f"[{done.get('tier','?')} | {done.get('latency_ms','?')}ms]"
    return sid, full, "[done]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--name", default="You")
    ap.add_argument("--no-stream", action="store_true")
    args = ap.parse_args()

    session_id = None
    use_stream = not args.no_stream
    print(f"Parkville agent CLI -> {args.url}  (type 'exit' to quit)")
    while True:
        try:
            q = input(f"{args.name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "bye"):
            break
        streamed = False
        try:
            if use_stream:
                session_id, resp, meta = ask_stream(
                    args, session_id, q)
                streamed = True
            else:
                raise RuntimeError("no-stream")
        except RuntimeError:
            try:
                r = chat(args.url, session_id, q)
            except Exception as e:
                print(f"[error] {e}")
                continue
            session_id = r.get("session_id", session_id)
            resp = r.get("response", r)
            meta = (f"[{r.get('tier','?')} | "
                    f"{r.get('latency_ms','?')}ms]")
        except Exception as e:
            # stream failed mid-way: mark and fall back next time
            use_stream = False
            print(f"[stream failed, using /chat] {e}")
            continue
        if streamed:
            print(f"  {meta}\n")
        else:
            print(f"Bot {meta}: {resp}\n")


if __name__ == "__main__":
    main()
