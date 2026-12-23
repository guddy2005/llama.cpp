#!/usr/bin/env python3
"""Continuous CPU/RAM monitor for ParkLLM llama-server workers.

Discovers worker processes dynamically (never fixed PIDs), tracks
per-worker CPU%, memory%, RSS and thread count. Detects worker
start/stop/restart automatically. Logs CSV under
logs/parkllm/cpu/<timestamp>/ and shows a live terminal display.

Per-process CPU and system per-core CPU are recorded separately.

Usage:
    python3.9 -m parkllm.monitor                  # forever, llama-server
    python3.9 -m parkllm.monitor --interval 1
    python3.9 -m parkllm.monitor --duration 60
    python3.9 -m parkllm.monitor --match llama-server --match agent.server

Outputs per run dir:
    workers.csv   system.csv   events.log
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
NCPU = os.cpu_count() or 8


def utcnow():
    return datetime.now().isoformat(timespec="milliseconds")


def proc_stat(pid):
    """-> (ticks, rss_kb, threads, state) or None."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            parts = f.read().rsplit(")", 1)[1].split()
        ticks = int(parts[11]) + int(parts[12])
        rss_kb = int(parts[21]) * PAGE // 1024
        return ticks, rss_kb, int(parts[17]), parts[0]
    except (OSError, IndexError, ValueError):
        return None


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def find_workers(match_names):
    """{pid: {name, port}} for processes matching all substrings."""
    out = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        cl = cmdline(pid)
        if not cl or "grep" in cl or "parkllm.monitor" in cl:
            continue
        if not all(m in cl for m in match_names):
            continue
        parts = cl.split()
        port = ""
        for i, p in enumerate(parts):
            if p in ("--port", "-p") and i + 1 < len(parts):
                port = parts[i + 1]
            elif p.startswith("--port="):
                port = p.split("=", 1)[1]
        out[pid] = {"name": parts[0].rsplit("/", 1)[-1],
                    "port": port}
    return out


def cpu_jiffies():
    """-> (per_core[(busy,total)], total_busy, total_all)."""
    per_core, tb, tt = [], 0, 0
    try:
        with open("/proc/stat") as f:
            for line in f:
                if not line.startswith("cpu"):
                    continue
                v = [int(x) for x in line.split()[1:]]
                idle = v[3] + (v[4] if len(v) > 4 else 0)
                busy, total = sum(v) - idle, sum(v)
                if line.split()[0] == "cpu":
                    tb, tt = busy, total
                else:
                    per_core.append((busy, total))
    except OSError:
        pass
    return per_core, tb, tt


def meminfo():
    info = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", action="append", default=["llama-server"],
                    help="cmdline substring to match; repeatable")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    outdir = Path(args.out) if args.out else \
        root / "logs" / "parkllm" / "cpu" / \
        datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)

    wcsv = open(outdir / "workers.csv", "w", newline="")
    scsv = open(outdir / "system.csv", "w", newline="")
    ev = open(outdir / "events.log", "a")
    ww, sw = csv.writer(wcsv), csv.writer(scsv)
    ww.writerow(["ts", "elapsed_s", "worker", "port", "pid",
                 "cpu_pct", "mem_pct", "rss_mb", "threads"])
    sw.writerow(["ts", "elapsed_s", "cpu_total_pct"] +
                [f"cpu{i}" for i in range(NCPU)] +
                ["mem_avail_mb", "swap_used_mb"])

    t0 = time.time()
    known = {}        # pid -> meta
    prev_w = {}       # pid -> (ticks, wall_ts, cpu_pct_ema)
    prev_sys = None   # (per_core, busy, total)
    last_cpu = {}     # pid -> last computed cpu_pct (for display)

    def event(kind, pid, info):
        line = f"{utcnow()} {kind} pid={pid} {info}\n"
        ev.write(line)
        ev.flush()
        print(line, end="", flush=True)

    event("monitor_start", "-",
          f"match={args.match} interval={args.interval} out={outdir}")

    try:
        while True:
            now = time.time()
            if args.duration and now - t0 > args.duration:
                break
            workers = find_workers(args.match)
            elapsed = round(now - t0, 1)
            mem_total_mb = meminfo().get("MemTotal", 1)

            # ---- lifecycle events ----
            # restart detection: same (name,port) new pid
            for pid, meta in workers.items():
                if pid in known:
                    continue
                kind = "worker_start"
                for old_pid, om in list(known.items()):
                    if om["name"] == meta["name"] and \
                       om["port"] == meta["port"]:
                        kind = "worker_restart"
                        event("worker_stop", old_pid,
                              f"port={om['port']} (replaced by {pid})")
                        prev_w.pop(old_pid, None)
                        last_cpu.pop(old_pid, None)
                        del known[old_pid]
                        break
                event(kind, pid, f"port={meta['port']} {meta['name']}")
                prev_w[pid] = None
            for pid in list(known):
                if pid not in workers:
                    event("worker_stop", pid, f"port={known[pid]['port']}")
                    del known[pid]
                    prev_w.pop(pid, None)
                    last_cpu.pop(pid, None)
            known.update(workers)

            # ---- per-worker rows ----
            for pid, meta in workers.items():
                st = proc_stat(pid)
                if not st:
                    continue
                ticks, rss_kb, threads, _state = st
                rss_mb = rss_kb // 1024
                mem_pct = round(100 * rss_mb / mem_total_mb, 1)
                cpu_pct = ""
                if prev_w.get(pid):
                    pt, pt_ts = prev_w[pid]
                    dt = now - pt_ts
                    if dt > 0:
                        cpu_pct = round(100 * (ticks - pt) / CLK / dt, 1)
                        last_cpu[pid] = cpu_pct
                prev_w[pid] = (ticks, now)
                ww.writerow([utcnow(), elapsed, meta["name"],
                             meta["port"], pid, cpu_pct, mem_pct,
                             rss_mb, threads])
            ww.writerow([]) if False else None
            wcsv.flush()

            # ---- system per-core ----
            per_core, busy, tot = cpu_jiffies()
            row = [utcnow(), elapsed]
            if prev_sys:
                _pb, pi, pt = prev_sys
                row.append(round(100 * (busy - pi) / max(tot - pt, 1), 1))
                for (b, t), (ob, ot) in zip(per_core, pb):
                    row.append(round(100 * (b - ob) / max(t - ot, 1), 1))
            else:
                row.append("")
                row += [""] * len(per_core)
            while len(row) < 2 + 1 + NCPU:
                row.append("")
            mi = meminfo()
            row += [mi.get("MemAvailable", ""),
                    mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)]
            sw.writerow(row[:2 + 1 + NCPU + 2])
            scsv.flush()
            prev_sys = (per_core, busy, tot)

            # ---- live display ----
            if os.name != "nt":
                os.system("clear")
            else:
                os.system("cls")
            print(f"ParkLLM CPU monitor   {utcnow()}   "
                  f"interval={args.interval}s\n")
            print(f"{'WORKER':<26}{'PORT':<7}{'PID':<8}{'CPU%':>7}"
                  f"{'MEM%':>7}{'RSS_MB':>9}{'THR':>5}")
            print("-" * 62)
            for pid, meta in sorted(workers.items(),
                                    key=lambda kv: kv[1]["port"]):
                st = proc_stat(pid)
                if not st:
                    continue
                rss_mb = st[1] // 1024
                print(f"{meta['name']:<26}{meta['port']:<7}{pid:<8}"
                      f"{str(last_cpu.get(pid, '')):>7}"
                      f"{round(100 * rss_mb / mem_total_mb, 1):>7}"
                      f"{rss_mb:>9}{st[2]:>5}")
            print("-" * 62)
            print(f"system cpu={row[2]}%  mem_avail={row[-2]}MB  "
                  f"swap_used={row[-1]}MB  workers={len(workers)}")
            print(f"per-core: {[row[3+i] for i in range(min(NCPU, 8))]}")
            print(f"logs -> {outdir}")

            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        event("monitor_stop", "-", f"elapsed={time.time()-t0:.0f}s")
        wcsv.close()
        scsv.close()
        ev.close()


if __name__ == "__main__":
    main()
