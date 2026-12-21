"""Concurrent load test for the Parkville agent endpoint.

Fires N parallel /chat requests (mix of KB-fast and RAG/LLM queries),
reports per-tier latency stats and checks for errors or context leaks.

Usage:
    python3.9 evaluation/concurrent_test.py --url http://127.0.0.1:8474 \
        --requests 20 --concurrency 8
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

QUERIES = [
    # kb fast-path
    "what is the price of 2 BHK?",
    "Parkville mein gym hai?",
    "what is parkville?",
    "is it vastu compliant?",
    "can I book a site visit?",
    "thank you",
    "hi",
    "kya parkville investment ke liye accha hai?",
    # rag/llm path - open-ended, NOT in facts.json (slow, ~10s each)
    "I want a 2 BHK near school for my daughter, budget 1.5 crore",
    "Mujhe family of 5 ke liye best option batao",
    "compare 2 BHK vs 3 BHK for a young couple",
    "kya main price negotiate kar sakta hoon?",
    "is there a waiting list for possession?",
    "how is the neighbourhood at night, is it safe?",
    "tell me about Club de Royale membership rules",
    "agar main 5th floor choose karun to koi difference padega?",
]

LEAK_MARKERS = ("[Parkville fact", "Parkville fact:", "VERIFIED CONTEXT",
                "CONVERSATION SO FAR", "(Note:")


def chat(url: str, q: str) -> dict:
    body = json.dumps({"message": q}).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/chat", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read().decode("utf-8"))
    out["_wall_ms"] = round((time.time() - t0) * 1000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    # warmup: trigger lazy retriever/llm load once
    try:
        chat(args.url, "hi")
    except Exception as e:
        print(f"server unreachable: {e}")
        sys.exit(1)

    jobs = [QUERIES[i % len(QUERIES)] for i in range(args.requests)]
    results, errors = [], []

    def work(q):
        try:
            results.append(chat(args.url, q))
        except Exception as e:
            errors.append(f"{q[:40]}: {e}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(work, jobs))
    total = time.time() - t0

    n = len(results)
    tiers = {}
    for r in results:
        tiers[r.get("tier", "?")] = tiers.get(r.get("tier", "?"), 0) + 1
    lat = sorted(r["_wall_ms"] for r in results)
    leaks = [r["response"][:60] for r in results
             if any(m in (r.get("response") or "") for m in LEAK_MARKERS)]

    print(f"requests={n} errors={len(errors)} wall={total:.1f}s "
          f"conc={args.concurrency}")
    print(f"tiers={tiers}")
    if lat:
        print(f"latency ms: min={lat[0]} p50={lat[len(lat)//2]} "
              f"p95={lat[int(len(lat)*0.95)-1] if len(lat)>1 else lat[-1]} "
              f"max={lat[-1]}")
    if leaks:
        print(f"CONTEXT LEAKS ({len(leaks)}):")
        for l in leaks[:5]:
            print("  ", l)
    for e in errors[:10]:
        print("ERR:", e)
    sys.exit(1 if errors or leaks else 0)


if __name__ == "__main__":
    main()
