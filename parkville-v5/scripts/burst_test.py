#!/usr/bin/env python3
"""True-simultaneous burst load test for ParkLLM.

N independent sessions; ALL first requests released together via an
asyncio.Event barrier - no stagger, no think time before turn 1.
Each session then sends T turns sequentially (realistic conversation).

Requires: pip install aiohttp   (python3.9)

Usage:
    python3.9 scripts/burst_test.py --users 100 --turns 5 \
        --url http://127.0.0.1:8474 --llm-url http://127.0.0.1:9930
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from datetime import datetime
from pathlib import Path

try:
    import aiohttp
except ImportError:
    raise SystemExit("aiohttp required: pip3.9 install aiohttp")

PROMPTS = [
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
    "Brochure kaise milega?",
    "Tell me about the township and surrounding area.",
    "What is the possession timeline?",
    "Kya loan facility available hai?",
    "Parking facility kaisi hai?",
    "Floor plans aur layouts batao.",
    "Is project RERA registered?",
]


def utcnow():
    return datetime.now().isoformat(timespec="milliseconds")


def pct(v, p):
    if not v:
        return 0
    s = sorted(v)
    return round(s[min(len(s) - 1, int(p / 100 * (len(s) - 1)))], 1)


async def slots_probe(session, llm_url, stop, out):
    """Poll llama-server /slots; record max active generations."""
    while not stop.is_set():
        try:
            async with session.get(llm_url + "/slots",
                                   timeout=aiohttp.ClientTimeout(5)) as r:
                data = await r.json()
            active = sum(1 for s in data if s.get("is_processing"))
            out["llm_active_max"] = max(out.get("llm_active_max", 0),
                                        active)
            out["llm_slots_seen"] = max(
                out.get("llm_slots_seen", 0), len(data))
        except Exception:
            pass
        await asyncio.sleep(0.5)


async def mem_probe(stop, out):
    while not stop.is_set():
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        info[k.strip()] = int(v.split()[0]) // 1024
            out["mem_avail_min"] = min(
                out.get("mem_avail_min", 1 << 30),
                info.get("MemAvailable", 0))
            out["swap_used_max"] = max(
                out.get("swap_used_max", 0),
                info.get("SwapTotal", 0) - info.get("SwapFree", 0))
        except Exception:
            pass
        await asyncio.sleep(1)


async def one_session(wid, url, turns, barrier, timeout, prompts,
                      fh, lock, stats, dispatch_ts):
    sid = uuid.uuid4().hex[:12]
    for turn in range(turns):
        q = prompts[(wid * 11 + turn * 5) % len(prompts)]
        sched = time.time()
        if turn == 0:
            await barrier.wait()
            dispatch_ts.append(time.time())
        dispatched = time.time()
        stats["in_flight"] += 1
        stats["in_flight_max"] = max(stats["in_flight_max"],
                                     stats["in_flight"])
        t0 = time.time()
        rec = {"req": f"u{wid}-t{turn+1}", "user": wid, "turn": turn + 1,
               "session_id": sid, "prompt": q[:80],
               "scheduled_ts": sched, "dispatched_ts": dispatched}
        try:
            resp = await HTTP.post(url, {"message": q, "session_id": sid},
                                   timeout)
            wall = time.time() - t0
            body = resp.get("body") or {}
            tier = body.get("tier", "?")
            ok = resp.get("status") == 200
            rec.update({"done_ts": time.time(), "wall_ms": round(wall * 1000),
                        "tier": tier, "success": ok,
                        "http_status": resp.get("status"),
                        "latency_ms": body.get("latency_ms"),
                        "response": (body.get("response") or "")[:200]})
            if ok:
                stats["done"] += 1
                stats["kb" if tier == "kb" else "llm"] += 1
                stats["lat"].append(wall)
            else:
                stats["fail"] += 1
        except asyncio.TimeoutError:
            rec.update({"done_ts": time.time(), "success": False,
                        "error": "timeout"})
            stats["fail"] += 1
            stats["timeout"] += 1
        except Exception as e:
            rec.update({"done_ts": time.time(), "success": False,
                        "error": f"{type(e).__name__}: {e}"})
            stats["fail"] += 1
        finally:
            stats["in_flight"] -= 1
        async with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


# shared HTTP helper bound to a session
class _HTTP:
    session = None

    @classmethod
    async def post(cls, url, payload, timeout):
        try:
            async with cls.session.post(
                    url + "/chat", json=payload,
                    timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                body = await r.json(content_type=None)
                return {"status": r.status, "body": body}
        except asyncio.TimeoutError:
            raise
        except Exception as e:
            return {"status": 0, "body": {}, "error": str(e)}


HTTP = _HTTP


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--llm-url", default="http://127.0.0.1:9930")
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompts = PROMPTS
    if args.prompts:
        prompts = [l.strip() for l in open(args.prompts) if l.strip()]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.out) if args.out else \
        Path(__file__).resolve().parent.parent / \
        "logs" / "live_conversations" / f"burst_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)
    fh = open(outdir / "requests.jsonl", "w", encoding="utf-8")

    lock = asyncio.Lock()
    stats = {"in_flight": 0, "in_flight_max": 0, "done": 0, "kb": 0,
             "llm": 0, "fail": 0, "timeout": 0, "lat": []}
    dispatch_ts = []
    probes = {}

    connector = aiohttp.TCPConnector(limit=args.users * 2,
                                     limit_per_host=args.users * 2,
                                     ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=connector) as session:
        HTTP.session = session
        barrier = asyncio.Event()
        stop = asyncio.Event()
        t0 = time.time()

        async def release():
            await asyncio.sleep(0.2)   # let all tasks reach barrier
            barrier.set()
            dispatch_ts.append(time.time())

        tasks = [asyncio.create_task(
            one_session(w, args.url, args.turns, barrier,
                        args.timeout, prompts, fh, lock, stats,
                        dispatch_ts))
            for w in range(args.users)]
        releaser = asyncio.create_task(release())
        probe1 = asyncio.create_task(
            slots_probe(session, args.llm_url, stop, probes))
        probe2 = asyncio.create_task(mem_probe(stop, probes))

        await asyncio.gather(*tasks, return_exceptions=True)
        stop.set()
        await asyncio.gather(probe1, probe2, return_exceptions=True)

    wall = time.time() - t0
    # burst proof: spread of first-turn dispatch timestamps
    first_dispatch = sorted(dispatch_ts)[:args.users]
    spread_ms = round((max(first_dispatch) - min(first_dispatch)) * 1000) \
        if first_dispatch else 0

    summary = {
        "ts": ts, "users": args.users, "turns": args.turns,
        "expected_messages": args.users * args.turns,
        "total_duration_s": round(wall, 1),
        "messages_completed": stats["done"],
        "failed": stats["fail"], "timed_out": stats["timeout"],
        "kb_responses": stats["kb"], "llm_responses": stats["llm"],
        "rpm": round(stats["done"] / wall * 60, 1),
        "latency_ms": {"avg": round(statistics.mean(stats["lat"]) * 1000)
                       if stats["lat"] else 0,
                       "p50": round(pct(stats["lat"], 50) * 1000),
                       "p95": round(pct(stats["lat"], 95) * 1000),
                       "p99": round(pct(stats["lat"], 99) * 1000),
                       "max": round(max(stats["lat"]) * 1000)
                       if stats["lat"] else 0},
        "max_simultaneous_http": stats["in_flight_max"],
        "llm_generations_max": probes.get("llm_active_max", 0),
        "llm_slots_seen": probes.get("llm_slots_seen", 0),
        "burst_dispatch_spread_ms": spread_ms,
        "mem_avail_min_mb": probes.get("mem_avail_min"),
        "swap_used_max_mb": probes.get("swap_used_max"),
        "log_dir": str(outdir),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    fh.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
