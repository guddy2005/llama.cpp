#!/bin/bash
# ParkLLM controlled inference configuration sweep.
# For each config: restart llama-server on $PORT, warm up, run genuine
# LLM benchmarks at fixed concurrency, save results under
# logs/parkllm/sweep/<timestamp>/<name>/.
#
# Usage:
#   ./scripts/parkllm_sweep.sh                 # phase-1 flag sweep
#   ./scripts/parkllm_sweep.sh --kv            # + KV q8_0 on best cfg
#   CONC="8 16" TURNS=3 N_PREDICT=128 ./scripts/parkllm_sweep.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

PORT="${PORT:-9931}"
MODEL="$ROOT/models/merged/parkville_v1-q8_0.gguf"
[ -f "$MODEL" ] || MODEL=$(ls "$ROOT"/models/merged/*parkville*.gguf 2>/dev/null | head -1)
[ -f "$MODEL" ] || { echo "no GGUF found"; exit 1; }

CONC="${CONC:-8 16}"
TURNS="${TURNS:-3}"
N_PREDICT="${N_PREDICT:-128}"
CTX="${CTX:-8192}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/logs/parkllm/sweep/$TS"
mkdir -p "$OUT"

# ensure cpu monitor is running (per-core + per-worker CSVs)
if ! pgrep -f "parkllm.monitor" >/dev/null 2>&1; then
  echo "WARN: cpu monitor not running - start it: ./scripts/start_cpu_monitor.sh" >&2
fi

start_server() { # name, extra flags...
  local name=$1; shift
  pkill -f "llama-server.*--port $PORT" 2>/dev/null
  sleep 2
  local log="$OUT/${name}_server.log"
  nohup ./build/bin/llama-server -m "$MODEL" \
    --alias "parkville-$name" --host 127.0.0.1 --port "$PORT" \
    -c "$CTX" "$@" --jinja > "$log" 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$pid" 2>/dev/null || { echo "$name: server died, see $log"; return 1; }
    sleep 1
  done
  # warmup every slot once (small gen per slot via repeated calls)
  for i in 1 2 3 4 5 6 7 8; do
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}' \
      >/dev/null 2>&1 &
  done
  wait
  echo "$name: ready pid=$pid"
}

run_bench() { # name
  local name=$1 d="$OUT/$1"
  mkdir -p "$d"
  for c in $CONC; do
    (cd "$ROOT" && python3.9 -m parkllm.bench \
      --url "http://127.0.0.1:$PORT" \
      --concurrency "$c" --turns "$TURNS" --n-predict "$N_PREDICT" \
      --no-warmup) > "$d/bench_c${c}.json" 2>&1
    echo "  $name c=$c -> $(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$d/bench_c${c}.json" | head -1)"
  done
  # capture KV-cache allocation line from server log
  grep -iE "kv|buffer|slot" "$OUT/${name}_server.log" | head -10 > "$d/kv_info.txt" 2>/dev/null
}

BASE="-np 4 --threads 8 --threads-batch 8"

if [ "${1:-}" != "--kv" ]; then
  # ---- phase 1: scheduling flag sweep on baseline ----
  declare -A CFGS=(
    [base]="$BASE"
    [poll100]="$BASE --poll 100"
    [priob1]="$BASE --prio-batch 1"
    [poll_prio]="$BASE --poll 100 --prio-batch 1"
  )
  for name in base poll100 priob1 poll_prio; do
    echo "=== $name ==="
    start_server "$name" ${CFGS[$name]} || continue
    run_bench "$name"
  done
fi

if [ "${1:-}" = "--kv" ] || [ "${KV:-0}" = "1" ]; then
  # ---- phase 2: KV cache quantization on current/best config ----
  BEST="${BEST_CFG:--np 4 --threads 8 --threads-batch 8}"
  for kv in default q8; do
    name="kv_$kv"
    extra=""
    [ "$kv" = "q8" ] && extra="-ctk q8_0 -ctv q8_0"
    echo "=== $name ($extra) ==="
    start_server "$name" $BEST $extra || continue
    run_bench "$name"
  done
fi

# leave the baseline-equivalent best server running for rollback reference
start_server "final" ${BEST_CFG:--np 4 --threads 8 --threads-batch 8}
echo "sweep done -> $OUT"
echo "cpu monitor logs -> $ROOT/logs/parkllm/cpu/"
