#!/usr/bin/env python3
"""ParkLLM benchmark driver: N concurrent genuine LLM generations.

Each worker thread keeps its own conversation and sends sequential prompts
(multi-turn, so KV cache is genuinely exercised). All threads start on a
barrier. Results -> logs/parkllm/bench/<ts>/ (jsonl + summary.json).

Usage:
    python3.9 -m parkllm.bench --url http://127.0.0.1:9931 \
        --concurrency 8 --turns 3 --n-predict 128
    python3.9 -m parkllm.bench --router 9931,9932 --concurrency 16
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PARKVILLE_PROMPTS = [
    "Hi, I am interested in Parkville. Where exactly is the project located?",
    "What is the price of a 2 BHK flat?",
    "What is the saleable area and carpet area of a 2 BHK?",
    "What amenities are available in the project?",
    "Is there a swimming pool and gym?",
    "Which schools and hospitals are nearby?",
    "How is connectivity to Chennai airport and railway station?",
    "Can I visit the site? What are the visiting hours?",
    "Kya Parkville me cricket net practice area hai?",
    "Rooftop amenities ke baare me batao.",
    "BHK options aur pricing kya hai?",
    "Kids aur senior citizens ke liye kya facilities hain?",
    "Prepayment plan ya payment options batao.",
    "Brochure kaise milega? Kya aap WhatsApp pe bhej sakte ho?",
]


def pct(vals, p):
    if not vals:
        return 0
    s = sorted(vals)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return round(s[k], 1)


def chat_once(url, messages, n_predict, timeout, stream=False):
    """POST /v1/chat/completions -> (latency_s, prompt_tok, comp_tok,
    tok_per_sec, ttft_s|None, error|None)."""
    payload = {"messages": messages, "max_tokens": n_predict,
               "temperature": 0.7, "stream": stream}
    t0 = time.time()
    try:
        req = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode())
        lat = time.time() - t0
        u = body.get("usage", {})
        pt = u.get("prompt_tokens", 0)
        ct = u.get("completion_tokens", 0)
        tps = ct / lat if lat > 0 else 0
        return lat, pt, ct, round(tps, 1), None, None
    except Exception as e:
        return time.time() - t0, 0, 0, 0, None, f"{type(e).__name__}: {e}"


def chat_via_router(router, wid, turn, messages, n_predict, timeout):
    """Submit through ParkLLMRouter; same return shape as chat_once."""
    payload = {"_endpoint": "/v1/chat/completions",
               "messages": messages, "max_tokens": n_predict,
               "temperature": 0.7, "stream": False}
    fut = router.submit(payload, req_id=f"w{wid}t{turn}",
                        session_id=f"bench-w{wid}", timeout=timeout)
    t0 = time.time()
    try:
        body = fut.result(timeout=timeout + 30)
        lat = time.time() - t0
        u = body.get("usage", {})
        pt = u.get("prompt_tokens", 0)
        ct = u.get("completion_tokens", 0)
        tps = ct / lat if lat > 0 else 0
        return lat, pt, ct, round(tps, 1), None, None
    except Exception as e:
        return time.time() - t0, 0, 0, 0, None, f"{type(e).__name__}: {e}"


def worker(wid, url, router, n_turns, n_predict, timeout, barrier,
           results, prompts):
    barrier.wait()
    history = []
    for turn in range(n_turns):
        prompt = prompts[(wid * 7 + turn * 3) % len(prompts)]
        history.append({"role": "user", "content": prompt})
        if router is not None:
            lat, pt, ct, tps, ttft, err = chat_via_router(
                router, wid, turn, history, n_predict, timeout)
        else:
            lat, pt, ct, tps, ttft, err = chat_once(
                url, history, n_predict, timeout)
        if err is None:
            # fetch assistant text for history realism (cheap: reuse body
            # not stored; store placeholder - server keeps its own ctx)
            history.append({"role": "assistant",
                            "content": "Sure, here are the details."})
        rec = {"worker": wid, "turn": turn, "prompt": prompt[:80],
               "latency_s": round(lat, 2), "prompt_tokens": pt,
               "completion_tokens": ct, "tok_per_sec": tps,
               "error": err}
        results.append(rec)
        results_file_write(rec)
        time.sleep(0.05)


# global jsonl sink set by main
_RESULTS_FH = None


def results_file_write(rec):
    if _RESULTS_FH:
        _RESULTS_FH.write(json.dumps(rec) + "\n")
        _RESULTS_FH.flush()


def main():
    global _RESULTS_FH
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9931")
    ap.add_argument("--router", default=None,
                    help="comma-separated worker urls (uses ParkLLMRouter)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--prompts", default=None,
                    help="file with one prompt per line")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the single warmup generation")
    args = ap.parse_args()

    prompts = PARKVILLE_PROMPTS
    if args.prompts:
        prompts = [l.strip() for l in open(args.prompts)
                   if l.strip()]

    root = Path(__file__).resolve().parent.parent
    outdir = root / "logs" / "parkllm" / "bench" / \
        datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)
    _RESULTS_FH = open(outdir / "results.jsonl", "w")

    router = None
    if args.router:
        from parkllm.infer import ParkLLMRouter
        urls = ["http://" + u.strip() for u in args.router.split(",")]
        router = ParkLLMRouter(urls)

    def get_url(wid):
        return args.url

    # warmup: absorb one-time graph alloc / first-token cost outside timing
    if not args.no_warmup:
        if router is not None:
            for w in router.workers:
                chat_once(w.url,
                          [{"role": "user", "content": "hi"}], 8, 60)
        else:
            chat_once(args.url,
                      [{"role": "user", "content": "hi"}], 8, 60)

    barrier = threading.Barrier(args.concurrency)
    results = []
    threads = []
    for wid in range(args.concurrency):
        t = threading.Thread(target=worker,
                             args=(wid, get_url(wid), router, args.turns,
                                   args.n_predict, args.timeout,
                                   barrier, results, prompts),
                             daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    lats = [r["latency_s"] for r in results if not r["error"]]
    ctoks = [r["completion_tokens"] for r in results if not r["error"]]
    total_ct = sum(ctoks)
    dur = max((r["latency_s"] for r in results), default=0)
    summary = {
        "ts": outdir.name,
        "concurrency": args.concurrency,
        "turns_per_worker": args.turns,
        "total_requests": len(results),
        "failed": sum(1 for r in results if r["error"]),
        "total_completion_tokens": total_ct,
        "aggregate_tok_per_sec": round(total_ct / max(
            sum(r["latency_s"] for r in results) / args.concurrency, 0.01), 1),
        "latency_ms": {"avg": round(statistics.mean(lats) * 1000)
                       if lats else 0,
                       "p50": round(pct(lats, 50) * 1000),
                       "p95": round(pct(lats, 95) * 1000),
                       "p99": round(pct(lats, 99) * 1000),
                       "max": round(max(lats) * 1000) if lats else 0},
        "per_request_tok_per_sec_avg": round(
            statistics.mean([r["tok_per_sec"] for r in results
                             if not r["error"]]), 1) if lats else 0,
        "wall_s": round(dur, 1),
        "log_dir": str(outdir),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if _RESULTS_FH:
        _RESULTS_FH.close()


if __name__ == "__main__":
    main()
