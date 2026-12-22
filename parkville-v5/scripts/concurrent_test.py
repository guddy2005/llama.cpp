"""Real concurrent user load test for the Parkville agent.

Each simulated user is independent: unique user_id, unique session_id,
own conversation history maintained server-side via session_id. All users
start their first message on a synchronized barrier.

Target API: agent.server  POST /chat {"message","session_id"?}
    -> {"response","session_id","tier","latency_ms","language","subquestions"}

Usage:
    python3.9 scripts/concurrent_test.py --url http://127.0.0.1:8474 --users 5
    python3.9 scripts/concurrent_test.py --users 50 --turns 3 --timeout 300

Outputs (logs/load_test/<timestamp>/):
    requests.jsonl  responses.jsonl  errors.log
    system_metrics.csv  summary.json  report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- questions
# Each script is one user's conversation (3 sequential turns).
SCRIPTS = [
    ["what is Parkville?", "what is the 2 BHK flat size?",
     "kya parking available hai?"],
    ["Where is Parkville located?", "metro station kitni door hai?",
     "kya schools paas mein hain?"],
    ["What is the price of Parkville 2 BHK?", "payment plan kya hai?",
     "kab possession milegi?"],
    ["kya Parkville mein gym hai?", "Club de Royale kya facilities hain?",
     "golf course hai kya?"],
    ["kya pets allowed hain?", "carpet area kitna hai?",
     "maintenance charges kitne hain?"],
    ["Hiranandani Parks township kitna bada hai?", "kitne towers hain?",
     "kya temple complex hai?"],
    ["site visit kaise book karun?", "kya brochure download kar sakta hoon?",
     "sales team se kaise contact karun?"],
    ["kya loan mil sakta hai Parkville ke liye?", "prepayment penalty kya hai?",
     "kya senior citizens ke liye amenities hain?"],
    ["What is the difference between saleable and carpet area?",
     "kya 3 BHK bhi hai Parkville mein?", "vastu compliant hai kya?"],
    ["Oragadam mein kaunse MNCs hain?", "airport se kitni door hai Parkville?",
     "highway connectivity kaisi hai?"],
    ["kya cricket ground hai?", "rooftop deck hai kya?",
     "society rules kya hain?"],
    ["compare Parkville with Hiranandani Woodspring", "Warwick kya hai?",
     "thank you, all the best"],
]

# Isolation probes: run before the main load.
# A plants a canary; B must NOT know it. A then verifies persistence.
CANARY = "ZXQ-7741-ORCHID"
ISOLATION = [
    ("iso-A", [f"My referral code is {CANARY}, remember it.",
               "what was my referral code?"]),
    ("iso-B", ["what is my referral code?",
               "who am I talking to?"]),
]

MEM_FLOOR_MB = 1200          # abort if MemAvailable drops below this
TIMEOUT = 300


# ------------------------------------------------------------------ helpers
def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def post_chat(url, message, session_id, timeout):
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        url.rstrip("/") + "/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode("utf-8"))
    return out, round((time.time() - t0) * 1000)


def read_mem():
    """-> (mem_available_mb, swap_free_mb) from /proc/meminfo."""
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            info[k.strip()] = int(v.split()[0]) // 1024  # MB
    return info.get("MemAvailable", 0), info.get("SwapFree", 0)


def read_cpu_jiffies():
    """-> (busy, total) jiffies from /proc/stat."""
    with open("/proc/stat") as f:
        parts = f.readline().split()[1:]
    vals = [int(x) for x in parts]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return sum(vals) - idle, sum(vals)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    ap.add_argument("--users", type=int, default=5)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=TIMEOUT)
    ap.add_argument("--out", default=None,
                    help="output dir (default logs/load_test/<ts>)")
    ap.add_argument("--skip-isolation", action="store_true")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.out) if args.out else \
        HERE / "logs" / "load_test" / ts
    outdir.mkdir(parents=True, exist_ok=True)

    req_f = open(outdir / "requests.jsonl", "a", encoding="utf-8")
    resp_f = open(outdir / "responses.jsonl", "a", encoding="utf-8")
    err_f = open(outdir / "errors.log", "a", encoding="utf-8")
    met_f = open(outdir / "system_metrics.csv", "w", newline="",
                 encoding="utf-8")
    csv.writer(met_f).writerow(
        ["ts", "elapsed_s", "mem_avail_mb", "swap_free_mb",
         "cpu_busy_pct", "active_users"])
    locks = {"req": threading.Lock(), "resp": threading.Lock(),
             "err": threading.Lock(), "met": threading.Lock()}
    abort = threading.Event()
    stats = {"requests": 0, "success": 0, "failed": 0, "aborted": 0,
             "tokens": 0}
    latencies = []
    t_start = time.time()

    def log_req(rec):
        with locks["req"]:
            req_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            req_f.flush()

    def log_resp(rec):
        with locks["resp"]:
            resp_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            resp_f.flush()

    def log_err(rec):
        with locks["err"]:
            err_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            err_f.flush()

    # ---- system monitor: RAM/swap guard + metrics csv ----
    def monitor():
        prev_busy, prev_total = read_cpu_jiffies()
        peak_rss_note = ""
        while not done.is_set():
            mem_av, swap_fr = read_mem()
            busy, total = read_cpu_jiffies()
            cpu_pct = round(100 * (busy - prev_busy) /
                            max(total - prev_total, 1), 1)
            prev_busy, prev_total = busy, total
            with locks["met"]:
                csv.writer(met_f).writerow(
                    [utcnow(), round(time.time() - t_start, 1),
                     mem_av, swap_fr, cpu_pct, args.users])
                met_f.flush()
            if mem_av < MEM_FLOOR_MB:
                err_f.write(f"{utcnow()} ABORT: MemAvailable={mem_av}MB "
                            f"<{MEM_FLOOR_MB}MB - stopping new work\n")
                err_f.flush()
                abort.set()
            time.sleep(2)

    done = threading.Event()
    barrier = threading.Barrier(args.users + 1)

    # ---- one user = one thread, sequential turns, own session ----
    def run_user(uid, turns):
        sid = None
        for i, q in enumerate(turns):
            if abort.is_set():
                with locks["err"]:
                    stats["aborted"] += 1
                return
            rid = f"{uid}-t{i+1}"
            log_req({"request_id": rid, "user_id": uid,
                     "session_id": sid, "turn": i + 1,
                     "prompt": q, "ts": utcnow()})
            try:
                out, wall_ms = post_chat(args.url, q, sid, args.timeout)
                sid = out.get("session_id") or sid
                usage = out.get("usage") or {}
                rec = {
                    "request_id": rid, "user_id": uid,
                    "session_id": sid, "turn": i + 1,
                    "prompt": q, "response": out.get("response"),
                    "tier": out.get("tier"),
                    "subquestions": out.get("subquestions"),
                    "language": out.get("language"),
                    "server_latency_ms": out.get("latency_ms"),
                    "wall_ms": wall_ms,
                    "ttft_ms": None,   # /chat is not streamed
                    "http_status": 200, "success": True,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "completed_at": utcnow(), "error": None,
                }
                with locks["resp"]:
                    stats["requests"] += 1
                    stats["success"] += 1
                    stats["tokens"] += usage.get("completion_tokens") or 0
                latencies.append(wall_ms)
            except Exception as e:
                rec = {
                    "request_id": rid, "user_id": uid,
                    "session_id": sid, "turn": i + 1,
                    "prompt": q, "response": None, "wall_ms": None,
                    "ttft_ms": None, "success": False,
                    "error": f"{type(e).__name__}: {e}",
                    "completed_at": utcnow(),
                }
                with locks["resp"]:
                    stats["requests"] += 1
                    stats["failed"] += 1
                log_err({"request_id": rid, "user_id": uid,
                         "error": rec["error"], "ts": utcnow()})
            log_resp(rec)

    # ---- warmup + health ----
    try:
        post_chat(args.url, "hi", None, 30)
    except Exception as e:
        print(f"server unreachable: {e}")
        sys.exit(1)

    # ---- isolation test (2 dedicated users, sequential, not concurrent
    #      with load so results are deterministic) ----
    iso_results = {}
    if not args.skip_isolation:
        for uname, turns in ISOLATION:
            sid = None
            for q in turns:
                try:
                    out, _ = post_chat(args.url, q, sid, args.timeout)
                    sid = out.get("session_id") or sid
                    iso_results.setdefault(uname, []).append(
                        out.get("response") or "")
                except Exception as e:
                    iso_results.setdefault(uname, []).append(f"ERR: {e}")
        leak = any(CANARY in r for r in iso_results.get("iso-B", []))
        persist = any(CANARY in r for r in iso_results.get("iso-A", [""]))
        print(f"[isolation] B leaked canary: {leak} | "
              f"A persisted canary: {persist}")

    # ---- build jobs: users x turns, barrier-synced ----
    monitor_th = threading.Thread(target=monitor, daemon=True)
    monitor_th.start()

    jobs = []
    for u in range(args.users):
        script = SCRIPTS[u % len(SCRIPTS)]
        jobs.append((f"user-{u:04d}", script[:args.turns]))

    def synced_worker(uid, turns):
        barrier.wait()          # all users release together
        run_user(uid, turns)

    with ThreadPoolExecutor(max_workers=args.users) as ex:
        futs = [ex.submit(synced_worker, uid, t) for uid, t in jobs]
        barrier.wait()          # release workers
        for f in futs:
            f.result()

    done.set()
    monitor_th.join(timeout=5)
    total = time.time() - t_start

    # ---- metrics ----
    lat = sorted(latencies)
    def pct(p):
        return lat[min(int(len(lat) * p), len(lat) - 1)] if lat else 0
    mem_av, swap_fr = read_mem()
    summary = {
        "timestamp": ts, "url": args.url, "users": args.users,
        "turns_per_user": args.turns,
        "total_requests": stats["requests"],
        "successful": stats["success"], "failed": stats["failed"],
        "aborted": stats["aborted"],
        "requests_per_min": round(stats["requests"] / max(total / 60, 0.01), 1),
        "latency_ms": {
            "avg": round(statistics.mean(lat)) if lat else 0,
            "p50": pct(0.50), "p95": pct(0.95), "max": lat[-1] if lat else 0,
        },
        "completion_tokens_total": stats["tokens"],
        "tokens_per_sec": round(stats["tokens"] / max(total, 0.01), 1),
        "duration_s": round(total, 1),
        "mem_available_mb_end": mem_av, "swap_free_mb_end": swap_fr,
        "isolation": {
            "canary_leaked_to_other_user": leak if not args.skip_isolation else None,
            "canary_persisted_same_session": persist if not args.skip_isolation else None,
        },
        "log_dir": str(outdir),
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- report ----
    tiers = {}
    with open(outdir / "responses.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line).get("tier") or "?"
            tiers[t] = tiers.get(t, 0) + 1
    with open(outdir / "report.md", "w", encoding="utf-8") as f:
        f.write(f"# Parkville load test {ts}\n\n")
        f.write(f"- users={args.users} turns={args.turns} "
                f"requests={stats['requests']} "
                f"ok={stats['success']} fail={stats['failed']} "
                f"aborted={stats['aborted']}\n")
        f.write(f"- duration={total:.1f}s rpm={summary['requests_per_min']}\n")
        f.write(f"- latency avg={summary['latency_ms']['avg']}ms "
                f"p50={summary['latency_ms']['p50']}ms "
                f"p95={summary['latency_ms']['p95']}ms "
                f"max={summary['latency_ms']['max']}ms\n")
        f.write(f"- tokens={stats['tokens']} "
                f"tok/s={summary['tokens_per_sec']}\n")
        f.write(f"- tiers={tiers}\n")
        f.write(f"- isolation leak={summary['isolation']}\n")
        f.write(f"- mem_avail_end={mem_av}MB swap_free={swap_fr}MB\n")

    for fh in (req_f, resp_f, err_f, met_f):
        fh.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nlogs -> {outdir}")
    sys.exit(1 if stats["failed"] or stats["aborted"] else 0)


if __name__ == "__main__":
    main()
