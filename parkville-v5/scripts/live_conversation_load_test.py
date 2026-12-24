"""Live concurrent conversation load test for the Parkville agent.

Simulates hundreds of independent customers holding ongoing multi-turn
conversations against the agent API (POST /chat, session_id based).
NOT a one-shot benchmark: customers think between turns, pause,
disconnect, reconnect with the same session, and are replenished so the
target number of live conversations is maintained for a duration.

Targets:
  agent API : POST {url}/chat {"message","session_id"} ->
              {"response","session_id","tier","latency_ms",...}
  llama.cpp : GET {llm_url}/slots (optional, for generation/queue depth)

Usage:
  python3.9 scripts/live_conversation_load_test.py \
      --url http://127.0.0.1:8474 --llm-url http://127.0.0.1:9931 \
      --stages 5,10,25 --stage-duration 120

  # single stage, 10 min, 100 conversations:
  python3.9 scripts/live_conversation_load_test.py \
      --url http://127.0.0.1:8474 --users 100 --duration 600
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import sys
import threading
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
random.seed(int(os.environ.get("SEED", "42")))

# ---------------------------------------------------------------- scripts
# Realistic multi-turn sales conversations. Each entry is one customer's
# full script; turns are sent with human-like think time between them.
SCRIPTS = [
    ["Hi, I am interested in Parkville.",
     "What is the price of a 2 BHK?",
     "What is the carpet area?",
     "Where exactly is the project located?",
     "Are there good schools nearby?",
     "I want to visit the property."],
    ["I want a 2 BHK in Parkville.",
     "What is the saleable area?",
     "What amenities are available?",
     "Is there a swimming pool?",
     "Can someone call me back?"],
    ["kya Parkville ke baare me batao",
     "2 BHK ka price kitna hai?",
     "kitni carpet area hai?",
     "payment plan kya hai?",
     "kab possession milegi?"],
    ["Namaste, mujhe Parkville ke flats ke baare me pata karna hai.",
     "क्या gym और swimming pool है?",
     "Club de Royale mein kya facilities हैं?",
     "क्या pets allowed हैं?",
     "site visit book karna hai"],
    ["What is Hiranandani Parks township?",
     "How many towers and floors are there?",
     "Is there a golf course and temple?",
     "What is the maintenance charge?",
     "kya investment ke liye accha hai?"],
    ["Oragadam location kaisa hai?",
     "metro station kitni door hai?",
     "airport se kitni door?",
     "kaunse MNCs paas mein hain?",
     "highway connectivity batao"],
    ["mere liye best 2 BHK option kya hai?",
     "kya 3 BHK bhi milta hai?",
     "vastu compliant hai kya?",
     "brochure kaise download karun?",
     "sales team se baat karwani hai"],
    ["kya loan mil sakta hai?",
     "kitna loan milega?",
     "prepayment penalty kya hai?",
     "kya senior citizens ke liye amenities hain?",
     "documents kya chahiye booking ke liye?"],
    ["Tell me about Parkville vs Hiranandani Woodspring",
     "Warwick project kahan hai?",
     "kya cricket ground hai Parkville mein?",
     "rooftop deck hai kya?",
     "thank you"],
    ["मुझे पार्कविल के बारे में बताएं",
     "फ्लैट का साइज़ कितना है?",
     "कीमत क्या है?",
     "स्कूल पास में हैं क्या?",
     "site visit के लिए appointment चाहिए"],
    ["Hi, quick question - is Parkville ready to move?",
     "kya possession date confirm hai?",
     "kitne homes hain tower me?",
     "parking available hai?",
     "society rules kya hain?"],
    ["I saw an ad for Parkville 2 BHK",
     "What is SmartFit?",
     "MinMax ka kya matlab hai?",
     "kya offer chal raha hai?",
     "book karna hai"],
]

CANARY = "ZXQ-9917-LANTERN"
ISO_A = [f"Please remember my code {CANARY}.",
         "what was my code again?"]
ISO_B = ["do you know my code?", "what is my name?"]


# ---------------------------------------------------------------- helpers
def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def post_chat(base, message, session_id, timeout):
    body = {"message": message}
    if session_id:
        body["session_id"] = session_id
    req = urllib.request.Request(
        base.rstrip("/") + "/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode("utf-8"))
    return out, round((time.time() - t0) * 1000)


def get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ------------------------------------------------------------- /proc stats
def meminfo():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                info[k.strip()] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return info.get("MemAvailable", 0), info.get("SwapTotal", 0) - \
        info.get("SwapFree", 0)


def cpu_jiffies():
    """per-core (busy,total) + overall."""
    per_core, tot_idle, tot = [], 0, 0
    try:
        with open("/proc/stat") as f:
            for line in f:
                if not line.startswith("cpu"):
                    continue
                parts = line.split()[1:]
                vals = [int(x) for x in parts]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                busy, total = sum(vals) - idle, sum(vals)
                if line.split()[0] == "cpu":
                    tot_idle, tot = idle, total
                else:
                    per_core.append((busy, total))
    except OSError:
        pass
    return per_core, tot - tot_idle, tot


def proc_cpu_pct(pid, prev):
    """cpu% for a pid since last sample. prev={pid:(utime+stime,jiffies)}."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().split()
        ticks = int(parts[13]) + int(parts[14])
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        jiff = os.sysconf("SC_CLK_TCK")
        cur = (ticks, up)
        p = prev.get(pid)
        prev[pid] = cur
        if not p:
            return None
        dt = cur[1] - p[1]
        if dt <= 0:
            return 0.0
        return round(100 * (cur[0] - p[0]) / jiff / dt, 1)
    except (OSError, IndexError, ValueError):
        return None


def find_pids(*needles):
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ")\
                .decode("utf-8", "replace")
        except OSError:
            continue
        if all(n in cmd for n in needles) and "grep" not in cmd:
            pids.append(int(d.name))
    return pids


def llm_slots(llm_url):
    """llama-server /slots -> (processing, queued-ish). None if unsupported."""
    try:
        data = get_json(llm_url.rstrip("/") + "/slots", timeout=3)
        slots = data if isinstance(data, list) else data.get("slots", [])
        proc = sum(1 for s in slots if s.get("is_processing"))
        return proc, len(slots)
    except Exception:
        return None, None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474",
                    help="agent API base")
    ap.add_argument("--llm-url", default="http://127.0.0.1:9931",
                    help="llama-server base (for /slots polling)")
    ap.add_argument("--users", type=int, default=0,
                    help="single-stage target conversations")
    ap.add_argument("--stages", default="",
                    help="comma list e.g. 5,10,25,50")
    ap.add_argument("--stage-duration", type=int, default=300,
                    help="seconds per stage when --stages used")
    ap.add_argument("--duration", type=int, default=0,
                    help="seconds for single-stage run (0=until scripts end)")
    ap.add_argument("--warmup", type=int, default=15,
                    help="warmup seconds before measuring")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--think-min", type=float, default=4.0)
    ap.add_argument("--think-max", type=float, default=25.0)
    ap.add_argument("--max-turns", type=int, default=0,
                    help="cap turns per session (0 = full script)")
    ap.add_argument("--no-think", action="store_true",
                    help="burst mode: no think time, pauses or reconnects")
    ap.add_argument("--turn-grace", type=int, default=300,
                    help="seconds after stage_end a session may keep "
                         "sending remaining turns (no message drops)")
    ap.add_argument("--long-pause", type=float, default=0.08,
                    help="probability of a 30-120s pause mid-conversation")
    ap.add_argument("--reconnect", type=float, default=0.10,
                    help="probability a customer 'reconnects' mid-script")
    ap.add_argument("--mem-floor-mb", type=int, default=1200)
    ap.add_argument("--swap-growth-mb", type=int, default=2048,
                    help="abort if swap usage grows by more than this "
                         "during the test (pre-existing swap is ignored)")
    ap.add_argument("--skip-isolation", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.users and not args.stages:
        ap.error("give --users or --stages")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.out) if args.out else \
        HERE / "logs" / "live_conversations" / ts
    outdir.mkdir(parents=True, exist_ok=True)

    sessions_f = open(outdir / "sessions.jsonl", "a", encoding="utf-8")
    msgs_f = open(outdir / "messages.jsonl", "a", encoding="utf-8")
    resp_f = open(outdir / "responses.jsonl", "a", encoding="utf-8")
    err_f = open(outdir / "errors.log", "a", encoding="utf-8")
    met_f = open(outdir / "system_metrics.csv", "w", newline="",
                 encoding="utf-8")
    conc_f = open(outdir / "concurrency_metrics.csv", "w", newline="",
                  encoding="utf-8")
    csv.writer(met_f).writerow(
        ["ts", "elapsed_s", "mem_avail_mb", "swap_used_mb",
         "cpu_total_pct"] + [f"cpu{i}" for i in range(8)] +
        ["llama_cpu_pct", "agent_cpu_pct"])
    csv.writer(conc_f).writerow(
        ["ts", "elapsed_s", "target_users", "live_customers",
         "in_flight", "llm_generating", "llm_slots"])

    lock = threading.Lock()
    stop_all = threading.Event()
    # shared counters
    C = {"live": 0, "in_flight": 0, "in": 0, "done_msg": 0, "kb": 0,
         "llm": 0, "fail": 0, "timeout": 0, "tokens": 0, "sessions": 0,
         "ended": 0, "reconnected": 0}
    lat = []

    def wjson(fh, rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def think():
        if args.no_think:
            return
        if random.random() < args.long_pause:
            time.sleep(random.uniform(30, 120))
        else:
            time.sleep(random.uniform(args.think_min, args.think_max))

    # ------------------------------------------------------ customer thread
    def customer(cid, target_stage_end):
        script = SCRIPTS[random.randrange(len(SCRIPTS))]
        # occasionally trim/extend script for variety
        if random.random() < 0.3 and len(script) > 3:
            script = script[:random.randint(3, len(script))]
        if args.max_turns:
            script = script[:args.max_turns]
        sid = None
        first = True
        cust_end = target_stage_end + args.turn_grace
        for turn, q in enumerate(script):
            if stop_all.is_set() or time.time() > cust_end:
                break
            if not first:
                think()
                # simulated disconnect/reconnect with same session
                if sid and not args.no_think and \
                        random.random() < args.reconnect:
                    C["reconnected"] += 1
                    time.sleep(random.uniform(10, 40))
            rid = f"{cid}-m{turn+1}"
            wjson(sessions_f if first else msgs_f, {
                "customer_id": cid, "session_id": sid, "turn": turn + 1,
                "prompt": q, "ts": utcnow(), "stage_end": target_stage_end})
            C["in"] += 1
            C["in_flight"] += 1
            t0 = time.time()
            try:
                out, wall = post_chat(args.url, q, sid, args.timeout)
                sid = out.get("session_id") or sid
                tier = out.get("tier") or "?"
                usage = out.get("usage") or {}
                wjson(resp_f, {
                    "request_id": rid, "customer_id": cid,
                    "session_id": sid, "turn": turn + 1,
                    "prompt": q, "response": out.get("response"),
                    "tier": tier,
                    "server_latency_ms": out.get("latency_ms"),
                    "wall_ms": wall,
                    "completion_tokens": usage.get("completion_tokens"),
                    "success": True, "completed_at": utcnow()})
                C["done_msg"] += 1
                C["tokens"] += usage.get("completion_tokens") or 0
                if tier == "kb":
                    C["kb"] += 1
                else:
                    C["llm"] += 1
                lat.append(wall)
            except urllib.error.HTTPError as e:
                wjson(resp_f, {"request_id": rid, "customer_id": cid,
                               "session_id": sid, "prompt": q,
                               "success": False, "http_status": e.code,
                               "error": str(e), "completed_at": utcnow()})
                C["fail"] += 1
                wjson(err_f, {"rid": rid, "cid": cid,
                              "error": f"HTTP {e.code}", "ts": utcnow()})
            except Exception as e:
                is_to = "timed out" in str(e).lower() or \
                    "timeout" in type(e).__name__.lower()
                wjson(resp_f, {"request_id": rid, "customer_id": cid,
                               "session_id": sid, "prompt": q,
                               "success": False,
                               "error": f"{type(e).__name__}: {e}",
                               "completed_at": utcnow()})
                C["fail"] += 1
                if is_to:
                    C["timeout"] += 1
                wjson(err_f, {"rid": rid, "cid": cid,
                              "error": f"{type(e).__name__}: {e}",
                              "ts": utcnow()})
            finally:
                C["in_flight"] -= 1
            first = False
        C["ended"] += 1
        C["live"] -= 1

    # ------------------------------------------------------ stage runner
    def run_stage(n_users, duration):
        stage_end = time.time() + duration if duration else float("inf")
        spawned = []
        counter = [0]
        lock2 = threading.Lock()

        def spawner():
            while time.time() < stage_end and not stop_all.is_set():
                with lock2:
                    if C["live"] >= n_users:
                        time.sleep(1)
                        continue
                    cid = f"c{counter[0]:05d}"
                    counter[0] += 1
                    C["live"] += 1
                    C["sessions"] += 1
                th = threading.Thread(target=customer,
                                      args=(cid, stage_end),
                                      daemon=True)
                th.start()
                spawned.append(th)
                time.sleep(random.uniform(0.05, 0.5))  # stagger joins
            # do not join each thread (500 x timeout would stall); the
            # drain loop below waits on in_flight instead

        spawner()
        # drain: sessions may keep sending remaining turns until cust_end
        drain_end = stage_end + args.turn_grace + args.timeout
        while time.time() < drain_end and C["in_flight"] > 0:
            if stop_all.is_set():
                break
            time.sleep(2)

    # ------------------------------------------------------ monitors
    def sysmon():
        _, swap_base = meminfo()   # pre-existing swap is not our problem
        prev_per_core, prev_idle, prev_tot = cpu_jiffies()
        prev_ticks = {}
        llm_pid = agent_pid = None
        while not stop_all.is_set():
            mem_av, swap_used = meminfo()
            per_core, idle, tot = cpu_jiffies()
            row = [utcnow(), round(time.time() - t0_all, 1),
                   mem_av, swap_used]
            # per-core pct vs previous sample
            pcts = []
            for i, ((b, t), (pb, pt)) in enumerate(
                    zip(per_core, prev_per_core)):
                pcts.append(round(100 * (b - pb) / max(t - pt, 1), 1))
            prev_per_core = per_core
            if not llm_pid:
                p = find_pids("llama-server")
                llm_pid = p[0] if p else None
            if not agent_pid:
                p = find_pids("agent.server")
                agent_pid = p[0] if p else None
            llm_cpu = proc_cpu_pct(llm_pid, prev_ticks) \
                if llm_pid else None
            ag_cpu = proc_cpu_pct(agent_pid, prev_ticks) \
                if agent_pid else None
            gen, slots = llm_slots(args.llm_url)
            with lock:
                csv.writer(met_f).writerow(
                    row + [round(100 * (tot - idle - prev_idle) /
                                 max(tot - prev_tot, 1), 1)] + pcts +
                    [llm_cpu if llm_cpu is not None else "",
                     ag_cpu if ag_cpu is not None else ""])
                met_f.flush()
                csv.writer(conc_f).writerow(
                    [utcnow(), round(time.time() - t0_all, 1),
                     C.get("_target", 0), C["live"], C["in_flight"],
                     gen if gen is not None else "",
                     slots if slots is not None else ""])
                conc_f.flush()
            prev_idle, prev_tot = idle, tot
            # safety stops
            if mem_av < args.mem_floor_mb:
                wjson(err_f, {"event": "ABORT_MEM",
                              "mem_avail_mb": mem_av, "ts": utcnow()})
                stop_all.set()
            if swap_used - swap_base > args.swap_growth_mb:
                wjson(err_f, {"event": "ABORT_SWAP",
                              "swap_used_mb": swap_used,
                              "swap_base_mb": swap_base,
                              "ts": utcnow()})
                stop_all.set()
            time.sleep(2)

    # ------------------------------------------------------ isolation test
    def isolation():
        res = {}
        for name, turns in (("iso-A", ISO_A), ("iso-B", ISO_B)):
            sid, outs = None, []
            for q in turns:
                try:
                    out, _ = post_chat(args.url, q, sid, args.timeout)
                    sid = out.get("session_id") or sid
                    outs.append(out.get("response") or "")
                except Exception as e:
                    outs.append(f"ERR {e}")
            res[name] = outs
        leak = any(CANARY in r for r in res.get("iso-B", []))
        persist = any(CANARY in r for r in res.get("iso-A", [""]))
        return {"leak": leak, "persist": persist}

    # ------------------------------------------------------ run
    t0_all = time.time()
    try:
        post_chat(args.url, "hi", None, 30)   # warmup
    except Exception as e:
        print(f"agent unreachable: {e}")
        sys.exit(1)

    mon = threading.Thread(target=sysmon, daemon=True)
    mon.start()

    iso = None
    if not args.skip_isolation:
        iso = isolation()
        print(f"[isolation] leak={iso['leak']} persist={iso['persist']}")

    stages = [args.users] if args.users else \
        [int(x) for x in args.stages.split(",") if x.strip()]
    warmup_end = t0_all + args.warmup
    while time.time() < warmup_end:
        time.sleep(1)

    for n in stages:
        if stop_all.is_set():
            break
        C["_target"] = n
        dur = args.stage_duration if args.stages else args.duration
        print(f"[stage] {n} conversations for {dur or 'until done'}s")
        run_stage(n, dur)
        print(f"[stage] done: live={C['live']} in_flight={C['in_flight']} "
              f"msgs={C['done_msg']} fail={C['fail']}")

    stop_all.set()
    time.sleep(3)
    total = time.time() - t0_all
    mem_av, swap_used = meminfo()

    lat_sorted = sorted(lat)
    def pct(p):
        return lat_sorted[min(int(len(lat_sorted) * p),
                              len(lat_sorted) - 1)] if lat_sorted else 0
    summary = {
        "timestamp": ts, "url": args.url, "llm_url": args.llm_url,
        "stages": stages, "total_duration_s": round(total, 1),
        "sessions_started": C["sessions"], "sessions_ended": C["ended"],
        "reconnects": C["reconnected"],
        "messages_in": C["in"], "messages_completed": C["done_msg"],
        "kb_responses": C["kb"], "llm_responses": C["llm"],
        "failed": C["fail"], "timed_out": C["timeout"],
        "rpm": round(C["in"] / max(total / 60, 0.01), 1),
        "latency_ms": {"avg": round(sum(lat) / len(lat)) if lat else 0,
                       "p50": pct(0.5), "p95": pct(0.95),
                       "max": lat_sorted[-1] if lat_sorted else 0},
        "completion_tokens": C["tokens"],
        "tokens_per_sec": round(C["tokens"] / max(total, 0.01), 1),
        "mem_avail_mb_end": mem_av, "swap_used_mb_end": swap_used,
        "isolation": iso,
        "log_dir": str(outdir),
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))

    with open(outdir / "report.md", "w", encoding="utf-8") as f:
        f.write(f"# Live conversation load test {ts}\n\n")
        for k, v in summary.items():
            if k != "log_dir":
                f.write(f"- {k}: {v}\n")

    for fh in (sessions_f, msgs_f, resp_f, err_f, met_f, conc_f):
        fh.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nlogs -> {outdir}")
    sys.exit(1 if C["fail"] or C["timeout"] else 0)


if __name__ == "__main__":
    main()
