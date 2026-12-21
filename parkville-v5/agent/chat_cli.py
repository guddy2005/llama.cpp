"""Interactive CLI for the Parkville agent server.

Usage:
    python3.9 -m agent.chat_cli --url http://127.0.0.1:8474

Keeps one session_id so follow-ups ("aur price?", "site visit kab?")
work. Type 'exit' or Ctrl+C to quit.
"""
from __future__ import annotations

import argparse
import json
import urllib.request


def chat(url: str, session_id: str | None, message: str) -> dict:
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        url.rstrip("/") + "/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--name", default="You")
    args = ap.parse_args()

    session_id = None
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
        try:
            r = chat(args.url, session_id, q)
        except Exception as e:
            print(f"[error] {e}")
            continue
        session_id = r.get("session_id", session_id)
        tier = r.get("tier", "?")
        ms = r.get("latency_ms", "?")
        resp = r.get("response", r)
        print(f"Bot [{tier} | {ms}ms]: {resp}\n")


if __name__ == "__main__":
    main()
