"""Concurrent load test for the Parkville API.

Simulates N simultaneous customer requests against POST /api/chat.
Each request is a unique "session" (unique question text) since the API
has no session_id or conversation-history support.

Usage:
    python parkville/tests/load_test.py --stage 10
    python parkville/tests/load_test.py --stages 10,25,50

Safety: aborts a stage early if llama-server RSS exceeds --max-rss-mb,
if the soft-failure rate exceeds --max-fail-rate after --min-samples
completed requests, or if p95 latency exceeds --max-p95.
"""

import argparse
import asyncio
import json
import statistics
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp

BASE_DIR = Path(__file__).resolve().parents[1]
API_URL = "http://127.0.0.1:8000/api/chat"
SLOTS_URL = "http://127.0.0.1:9931/slots"
UNAVAILABLE = "temporarily unavailable"

QUESTIONS = [
    "What is Parkville at Hiranandani Parks?",
    "What is unique about the SmartFit apartments at Parkville?",
    "What is the size and price range of Parkville apartments?",
    "Are the homes Vastu compliant?",
    "What amenities are available within the Parkville towers?",
    "What are the township-level amenities available at Hiranandani Parks?",
    "Where is Parkville located?",
    "Is this the same location where Hiranandani's project is already there?",
    "What is the MinMax philosophy at Parkville?",
    "Is Parkville a good investment?",
    "How do I book a home at Parkville?",
    "Which schools are there at Hiranandani Parks?",
    "Which hospital is there at Hiranandani Parks?",
]


@dataclass
class StageResult:
    stage: int
    total: int = 0
    ok: int = 0
    soft_fail: int = 0
    hard_fail: int = 0
    latencies: list = field(default_factory=list)
    wall_s: float = 0.0
    aborted: bool = False
    abort_reason: str = ""
    rss_samples_mb: list = field(default_factory=list)
    busy_slots_samples: list = field(default_factory=list)


def percentile(values: list, pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, round((pct / 100) * (len(s) - 1))))
    return s[k]


def server_rss_mb() -> float:
    # On Windows the llama-server runs inside WSL; on native Linux call ps
    # directly. Returns -1 if the server cannot be found.
    cmds = [
        ["wsl", "-d", "Ubuntu", "--", "bash", "-lc",
         "ps -o rss= -p $(pgrep -x llama-server | head -1)"],
        ["bash", "-lc",
         "ps -o rss= -p $(pgrep -x llama-server | head -1)"],
    ]
    for cmd in cmds:
        try:
            out = subprocess.check_output(cmd, timeout=10, text=True)
            kb = int(out.split()[0])
            if kb > 0:
                return kb / 1024.0
        except Exception:
            continue
    return -1.0


def busy_slots() -> int:
    try:
        with urllib.request.urlopen(SLOTS_URL, timeout=5) as r:
            data = json.loads(r.read())
        slots = data if isinstance(data, list) else data.get("slots", [])
        return sum(1 for s in slots if s.get("is_processing") or s.get("is_processing_prompt"))
    except Exception:
        return -1


async def monitor(stage: StageResult, stop_event: asyncio.Event,
                  interval: float, max_rss_mb: float, max_p95: float,
                  max_fail_rate: float, min_samples: int):
    while not stop_event.is_set():
        rss = server_rss_mb()
        busy = busy_slots()
        if rss > 0:
            stage.rss_samples_mb.append(rss)
        if busy >= 0:
            stage.busy_slots_samples.append(busy)
        done = stage.ok + stage.soft_fail + stage.hard_fail
        if rss > max_rss_mb:
            stage.aborted, stage.abort_reason = True, f"RSS {rss:.0f} MB > {max_rss_mb} MB"
            stop_event.set()
            return
        if done >= min_samples:
            fails = stage.soft_fail + stage.hard_fail
            if fails / done > max_fail_rate:
                stage.aborted, stage.abort_reason = True, f"fail rate {fails/done:.0%} > {max_fail_rate:.0%}"
                stop_event.set()
                return
            p95 = percentile(stage.latencies, 95)
            if p95 > max_p95:
                stage.aborted, stage.abort_reason = True, f"p95 {p95:.0f}s > {max_p95}s"
                stop_event.set()
                return
        await asyncio.sleep(interval)


async def one_request(session: aiohttp.ClientSession, idx: int,
                      timeout_s: float, results: StageResult):
    q = QUESTIONS[idx % len(QUESTIONS)]
    # unique session marker embedded in wording so prompts differ per request
    question = f"{q} (ref {idx})"
    t0 = time.monotonic()
    try:
        async with session.post(API_URL, json={"question": question},
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            body = await r.json()
            lat = time.monotonic() - t0
            results.total += 1
            if r.status == 200 and body.get("success"):
                answer = body.get("answer", "")
                if UNAVAILABLE in answer:
                    results.soft_fail += 1
                else:
                    results.ok += 1
            else:
                results.hard_fail += 1
            results.latencies.append(lat)
    except Exception:
        lat = time.monotonic() - t0
        results.total += 1
        results.hard_fail += 1
        results.latencies.append(lat)


async def run_stage(n: int, args) -> StageResult:
    res = StageResult(stage=n)
    stop_event = asyncio.Event()
    mon = asyncio.create_task(monitor(
        res, stop_event, args.monitor_interval, args.max_rss_mb,
        args.max_p95, args.max_fail_rate, args.min_samples))

    connector = aiohttp.TCPConnector(limit=n + 10)
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as s:
        t0 = time.monotonic()
        tasks = [asyncio.create_task(one_request(s, i, args.timeout_s, res))
                 for i in range(n)]
        await asyncio.gather(*tasks)
        res.wall_s = time.monotonic() - t0
    stop_event.set()
    await mon
    return res


def report(res: StageResult):
    lat = res.latencies
    rps = res.total / res.wall_s if res.wall_s else 0
    print(f"\n=== Stage {res.stage} concurrent requests ===")
    print(f"wall time        : {res.wall_s:.1f}s")
    print(f"completed        : {res.total}  (ok={res.ok}, soft_fail={res.soft_fail}, hard_fail={res.hard_fail})")
    print(f"throughput       : {rps:.2f} req/s")
    if lat:
        print(f"latency avg      : {statistics.mean(lat):.1f}s")
        print(f"latency p50      : {percentile(lat,50):.1f}s")
        print(f"latency p95      : {percentile(lat,95):.1f}s")
        print(f"latency p99      : {percentile(lat,99):.1f}s")
        print(f"latency max      : {max(lat):.1f}s")
    if res.rss_samples_mb:
        print(f"llama-server RSS : peak {max(res.rss_samples_mb):.0f} MB, "
              f"avg {statistics.mean(res.rss_samples_mb):.0f} MB")
    if res.busy_slots_samples:
        print(f"busy slots       : peak {max(res.busy_slots_samples)}")
    if res.aborted:
        print(f"ABORTED          : {res.abort_reason}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="10",
                    help="comma-separated concurrency levels, e.g. 10,25,50")
    ap.add_argument("--timeout-s", type=float, default=180.0,
                    help="per-request client timeout (Parkville API itself times out at 60s)")
    ap.add_argument("--max-rss-mb", type=float, default=6500.0,
                    help="abort stage if llama-server RSS exceeds this")
    ap.add_argument("--max-p95", type=float, default=180.0,
                    help="abort stage if p95 latency exceeds this many seconds")
    ap.add_argument("--max-fail-rate", type=float, default=0.30,
                    help="abort stage if failure rate exceeds this fraction")
    ap.add_argument("--min-samples", type=int, default=10,
                    help="min completed requests before fail-rate check applies")
    ap.add_argument("--monitor-interval", type=float, default=2.0)
    ap.add_argument("--out", default="",
                    help="optional JSON results file")
    args = ap.parse_args()

    all_results = []
    for n in [int(x) for x in args.stages.split(",")]:
        res = await run_stage(n, args)
        report(res)
        all_results.append(res)
        if res.aborted:
            print("\nStage aborted by safety check - stopping further stages.")
            break
        await asyncio.sleep(5)  # cooldown between stages

    if args.out:
        Path(args.out).write_text(json.dumps([
            {"stage": r.stage, "total": r.total, "ok": r.ok,
             "soft_fail": r.soft_fail, "hard_fail": r.hard_fail,
             "wall_s": r.wall_s, "aborted": r.aborted,
             "abort_reason": r.abort_reason,
             "latencies": r.latencies,
             "rss_mb": r.rss_samples_mb,
             "busy_slots": r.busy_slots_samples}
            for r in all_results], indent=2))
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
