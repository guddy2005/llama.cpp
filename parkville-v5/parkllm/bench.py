#!/usr/bin/env python3
"""ParkLLM benchmark driver: N concurrent genuine LLM generations.

Modes:
  chat        POST /v1/chat/completions (usage tokens only)
  completion  POST /completion -> llama.cpp timings gives prefill_ms
              (prompt processing) and decode_ms separately, plus
              tokens_cached for KV-cache-hit tracking.

Queue wait is estimated client-side: total_latency - (prefill+decode).
All threads start on a barrier. Results -> logs/parkllm/bench/<ts>/.

Usage:
    python3.9 -m parkllm.bench --url http://127.0.0.1:9931 \
        --concurrency 8 --turns 3 --n-predict 128 --mode completion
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


def _post(url, path, payload, timeout):
    req = urllib.request.Request(
        url + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat_once(url, messages, n_predict, timeout):
    """-> (latency_s, prompt_tok, comp_tok, tok_per_sec, err)."""
    payload = {"messages": messages, "max_tokens": n_predict,
               "temperature": 0.7, "stream": False}
    t0 = time.time()
    try:
        body = _post(url, "/v1/chat/completions", payload, timeout)
        lat = time.time() - t0
        u = body.get("usage", {})
        pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        return lat, pt, ct, round(ct / lat if lat else 0, 1), None
    except Exception as e:
        return time.time() - t0, 0, 0, 0, f"{type(e).__name__}: {e}"


def completion_once(url, prompt, n_predict, timeout):
    """-> dict with latency + llama.cpp timings split."""
    payload = {"prompt": prompt, "n_predict": n_predict,
               "temperature": 0.7, "stream": False}
    t0 = time.time()
    try:
        body = _post(url, "/completion", payload, timeout)
        lat = time.time() - t0
        tm = body.get("timings", {})
        prefill_s = (tm.get("prompt_ms") or 0) / 1000.0
        decode_s = (tm.get("predicted_ms") or 0) / 1000.0
        ct = body.get("tokens_predicted", 0)
        pt = body.get("tokens_evaluated", 0)
        return {"latency_s": lat,
                "prompt_tokens": pt, "completion_tokens": ct,
                "tokens_cached": body.get("tokens_cached", 0),
                "prefill_s": round(prefill_s, 3),
                "decode_s": round(decode_s, 3),
                "ttft_s": round(prefill_s + decode_s / max(ct, 1), 3),
                "queue_wait_s": round(max(0.0, lat - prefill_s - decode_s), 3),
                "tok_per_sec": round(
                    tm.get("predicted_per_second",
                           ct / lat if lat else 0), 1),
                "error": None}
    except Exception as e:
        return {"latency_s": time.time() - t0, "prompt_tokens": 0,
                "completion_tokens": 0, "tokens_cached": 0,
                "prefill_s": 0, "decode_s": 0, "ttft_s": 0,
                "queue_wait_s": 0, "tok_per_sec": 0,
                "error": f"{type(e).__name__}: {e}"}


def chat_via_router(router, wid, turn, messages, n_predict, timeout):
    """Submit /completion through ParkLLMRouter; same dict shape."""
    prompt = "\n\n".join(
        f"{'User' if m['role']=='user' else 'Agent'}: {m['content']}"
        for m in messages)
    fut = router.submit(
        {"_endpoint": "/completion", "prompt": prompt,
         "n_predict": n_predict, "temperature": 0.7, "stream": False},
        req_id=f"w{wid}t{turn}", session_id=f"bench-w{wid}",
        timeout=timeout)
    t0 = time.time()
    try:
        body = fut.result(timeout=timeout + 30)
        lat = time.time() - t0
        tm = body.get("timings", {})
        prefill_s = (tm.get("prompt_ms") or 0) / 1000.0
        decode_s = (tm.get("predicted_ms") or 0) / 1000.0
        ct = body.get("tokens_predicted", 0)
        return {"latency_s": lat,
                "prompt_tokens": body.get("tokens_evaluated", 0),
                "completion_tokens": ct,
                "tokens_cached": body.get("tokens_cached", 0),
                "prefill_s": round(prefill_s, 3),
                "decode_s": round(decode_s, 3),
                "ttft_s": round(prefill_s + decode_s / max(ct, 1), 3),
                "queue_wait_s": round(max(0.0, lat - prefill_s - decode_s), 3),
                "tok_per_sec": round(tm.get("predicted_per_second", 0), 1),
                "error": None}
    except Exception as e:
        return {"latency_s": time.time() - t0, "prompt_tokens": 0,
                "completion_tokens": 0, "tokens_cached": 0,
                "prefill_s": 0, "decode_s": 0, "ttft_s": 0,
                "queue_wait_s": 0, "tok_per_sec": 0,
                "error": f"{type(e).__name__}: {e}"}


_RESULTS_FH = None


def results_file_write(rec):
    if _RESULTS_FH:
        _RESULTS_FH.write(json.dumps(rec) + "\n")
        _RESULTS_FH.flush()


def worker(wid, url, router, mode, n_turns, n_predict, timeout,
           barrier, results, prompts):
    barrier.wait()
    history = []
    for turn in range(n_turns):
        prompt = prompts[(wid * 7 + turn * 3) % len(prompts)]
        if mode == "chat":
            history.append({"role": "user", "content": prompt})
            lat, pt, ct, tps, err = chat_once(url, history,
                                            n_predict, timeout)
            rec = {"worker": wid, "turn": turn,
                   "prompt": prompt[:80], "latency_s": round(lat, 2),
                   "prompt_tokens": pt, "completion_tokens": ct,
                   "tok_per_sec": tps, "error": err}
            if err is None:
                history.append({"role": "assistant",
                                "content": "Sure, here are the details."})
        else:  # completion mode
            history.append(f"User: {prompt}\nAgent:")
            full = "\n".join(history)
            if router is not None:
                r = chat_via_router(router, wid, turn,
                                    [{"role": "user", "content": full}],
                                    n_predict, timeout)
            else:
                r = completion_once(url, full, n_predict, timeout)
            rec = {"worker": wid, "turn": turn,
                   "prompt": prompt[:80], "error": r["error"],
                   **{k: r[k] for k in (
                       "latency_s", "prompt_tokens", "completion_tokens",
                       "tokens_cached", "prefill_s", "decode_s",
                       "ttft_s", "queue_wait_s", "tok_per_sec")}}
            rec["latency_s"] = round(rec["latency_s"], 2)
        results.append(rec)
        results_file_write(rec)
        time.sleep(0.05)


def _stats(results):
    ok = [r for r in results if not r["error"]]
    lats = [r["latency_s"] for r in ok]
    qw = [r["queue_wait_s"] for r in ok if "queue_wait_s" in r]
    pf = [r["prefill_s"] for r in ok if "prefill_s" in r]
    dc = [r["decode_s"] for r in ok if "decode_s" in r]
    ttft = [r["ttft_s"] for r in ok if "ttft_s" in r]
    ctoks = [r["completion_tokens"] for r in ok]
    busy = sum(r["prefill_s"] + r["decode_s"] for r in ok)
    return {
        "total_requests": len(results),
        "failed": len(results) - len(ok),
        "total_completion_tokens": sum(ctoks),
        # aggregate throughput = tokens / wall time of busiest worker lane
        "aggregate_tok_per_sec": round(
            sum(ctoks) / max(sum(lats) / max(len(results) / 8, 1), 0.01), 1)
        if lats else 0,
        "latency_ms": {"avg": round(statistics.mean(lats) * 1000)
                       if lats else 0,
                       "p50": round(pct(lats, 50) * 1000),
                       "p95": round(pct(lats, 95) * 1000),
                       "p99": round(pct(lats, 99) * 1000),
                       "max": round(max(lats) * 1000) if lats else 0},
        "queue_wait_s": {"avg": round(statistics.mean(qw), 3)
                         if qw else None,
                         "p95": pct(qw, 95) if qw else None},
        "prefill_s": {"avg": round(statistics.mean(pf), 3)
                      if pf else None,
                      "p95": pct(pf, 95) if pf else None},
        "decode_s": {"avg": round(statistics.mean(dc), 3)
                     if dc else None,
                     "p95": pct(dc, 95) if dc else None},
        "ttft_s": {"avg": round(statistics.mean(ttft), 3)
                   if ttft else None,
                   "p95": pct(ttft, 95) if ttft else None},
        "per_request_tok_per_sec_avg": round(
            statistics.mean([r["tok_per_sec"] for r in ok]), 1)
        if ok else 0,
        "tokens_cached_total": sum(r.get("tokens_cached", 0) for r in ok),
    }


def main():
    global _RESULTS_FH
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9931")
    ap.add_argument("--router", default=None,
                    help="comma-separated worker urls (uses ParkLLMRouter)")
    ap.add_argument("--mode", choices=["chat", "completion"],
                    default="completion")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--no-warmup", action="store_true")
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

    # warmup every worker once (absorbs one-time graph alloc)
    if not args.no_warmup:
        targets = [w.url for w in router.workers] if router \
            else [args.url]
        for u in targets:
            if args.mode == "chat":
                chat_once(u, [{"role": "user", "content": "hi"}], 8, 60)
            else:
                completion_once(u, "hi", 8, 60)

    barrier = threading.Barrier(args.concurrency)
    results = []
    threads = []
    for wid in range(args.concurrency):
        t = threading.Thread(
            target=worker,
            args=(wid, get_url(wid), router, args.mode, args.turns,
                  args.n_predict, args.timeout, barrier, results,
                  prompts),
            daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    stats = _stats(results)
    wall = max((r["latency_s"] for r in results), default=0)
    # true aggregate throughput = total completion tokens / wall time
    stats["wall_s"] = round(wall, 1)
    stats["aggregate_tok_per_sec"] = round(
        stats["total_completion_tokens"] / max(wall, 0.01), 1)
    stats.update({"ts": outdir.name, "mode": args.mode,
                  "concurrency": args.concurrency,
                  "turns_per_worker": args.turns,
                  "n_predict": args.n_predict,
                  "router": args.router, "log_dir": str(outdir)})
    (outdir / "summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    if _RESULTS_FH:
        _RESULTS_FH.close()


if __name__ == "__main__":
    main()
