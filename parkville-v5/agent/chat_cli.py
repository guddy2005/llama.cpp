"""Interactive CLI for the Parkville agent server.

Usage:
    python3.9 -m agent.chat_cli --url http://127.0.0.1:8474

Uses /chat/stream (SSE) so LLM answers print token-by-token; falls back
to /chat if the server is older or the stream fails. Keeps one
session_id so follow-ups work. Type 'exit' or 'quit' to leave; Ctrl+C
during a query cancels that query and returns to the prompt.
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
    """Yield event dicts from /chat/stream (SSE)."""
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/stream",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        ctype = r.headers.get("Content-Type", "")
        if "event-stream" not in ctype:
            # server returned plain JSON (e.g. init error) - surface it
            data = json.loads(r.read().decode("utf-8"))
            yield {"event": "error",
                   "error": data.get("error", "bad response")}
            return
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except Exception:
                continue


def ask_stream(args, session_id, q, out=None):
    """Print tokens live; return (session_id, response, meta).
    Raises RuntimeError if the stream ends without a done event."""
    out = out if out is not None else sys.stdout
    sid = session_id
    full = ""
    done = None
    for ev in chat_stream(args.url, session_id, q):
        sid = ev.get("session_id", sid)
        kind = ev.get("event")
        if kind == "token":
            txt = ev.get("text", "")
            full += txt
            out.write(txt)
            out.flush()
        elif kind == "replace":
            full = ev.get("text", "")
            out.write("\r" + " " * 60 + "\r" + full)
            out.flush()
        elif kind == "done":
            done = ev
        elif kind == "error":
            raise RuntimeError(ev.get("error", "stream error"))
    out.write("\n")
    out.flush()
    if done is None:
        raise RuntimeError("stream ended without done event")
    return sid, done.get("response", full), \
        f"[{done.get('tier', '?')} | {done.get('latency_ms', '?')}ms]"


def process(args, session_id, q, out=None):
    """One query -> (session_id, response_text, meta, streamed).
    Never raises for server/transport problems - returns an error
    string instead so the input loop always continues."""
    out = out if out is not None else sys.stdout
    try:
        if not getattr(args, "no_stream", False):
            try:
                sid, resp, meta = ask_stream(args, session_id, q, out)
                return sid, resp, meta, True
            except KeyboardInterrupt:
                out.write("\n[cancelled]\n")
                return session_id, "", "[cancelled]", False
            except Exception as e:
                # stream unavailable/failed -> try plain /chat once
                out.write(f"[stream failed: {e} - using /chat]\n")
        r = chat(args.url, session_id, q)
        if isinstance(r, dict) and r.get("error"):
            return session_id, "", f"[error] {r['error']}", False
        sid = r.get("session_id", session_id)
        resp = r.get("response", "")
        meta = (f"[{r.get('tier', '?')} | {r.get('latency_ms', '?')}ms]")
        return sid, resp, meta, False
    except KeyboardInterrupt:
        out.write("\n[cancelled]\n")
        return session_id, "", "[cancelled]", False
    except Exception as e:
        return session_id, "", f"[error] {e}", False


def run(args, inp=None, out=None):
    """Main input loop. inp() yields user lines; returns exit code."""
    inp = inp or input
    out = out or sys.stdout
    session_id = None
    print(f"Parkville agent CLI -> {args.url}  (type 'exit' to quit)",
          file=out)
    while True:
        try:
            q = inp(f"{args.name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit", "bye"):
            break
        session_id, resp, meta, streamed = process(
            args, session_id, q, out)
        if streamed:
            out.write(f"  {meta}\n\n")
        elif resp:
            out.write(f"Bot {meta}: {resp}\n\n")
        else:
            out.write(f"{meta}\n\n")
        out.flush()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--name", default="You")
    ap.add_argument("--no-stream", action="store_true")
    args = ap.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
