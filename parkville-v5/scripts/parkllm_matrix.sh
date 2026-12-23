#!/bin/bash
# ParkLLM full optimization matrix - applies every CPU-applicable
# technique and benches each. Results -> logs/parkllm/matrix/<ts>/<cfg>/
# Then run: python3.9 -m parkllm.report
#
#   ./scripts/parkllm_matrix.sh            # full matrix
#   QUICK=1 ./scripts/parkllm_matrix.sh    # fewer conc levels
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

PORT="${PORT:-9931}"
MODEL="$ROOT/models/merged/parkville_v1-q8_0.gguf"
[ -f "$MODEL" ] || MODEL=$(ls "$ROOT"/models/merged/*parkville*.gguf | head -1)
Q4=$(ls "$ROOT"/models/merged/*q4*.gguf 2>/dev/null | head -1)
CONC="${CONC:-8 16 32}"
[ "${QUICK:-0}" = "1" ] && CONC="8 16"
TURNS="${TURNS:-3}"
N_PREDICT="${N_PREDICT:-128}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/logs/parkllm/matrix/$TS"
mkdir -p "$OUT"

pgrep -f "parkllm.monitor" >/dev/null 2>&1 || \
  echo "WARN: cpu monitor not running" >&2

start_server() { # name model extra...
  local name=$1 model=$2; shift 2
  pkill -f "llama-server.*--port $PORT" 2>/dev/null; sleep 2
  local log="$OUT/${name}_server.log"
  nohup ./build/bin/llama-server -m "$model" \
    --alias "parkville-$name" --host 127.0.0.1 --port "$PORT" \
    "$@" --jinja > "$log" 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$pid" 2>/dev/null || { echo "$name DIED - $log"; return 1; }
    sleep 1
  done
  # warmup one request per slot (parallel)
  for i in $(seq 1 8); do
    curl -sf "http://127.0.0.1:$PORT/completion" \
      -H "Content-Type: application/json" \
      -d '{"prompt":"hi","n_predict":8}' >/dev/null 2>&1 &
  done
  wait
  echo "=== $name ready (pid $pid) ==="
}

bench_cfg() { # name
  local name=$1 d="$OUT/$name"
  mkdir -p "$d"
  cp "$OUT/${name}_server.log" "$d/" 2>/dev/null
  for c in $CONC; do
    (cd "$ROOT" && python3.9 -m parkllm.bench \
      --url "http://127.0.0.1:$PORT" --mode completion \
      --concurrency "$c" --turns "$TURNS" --n-predict "$N_PREDICT" \
      --no-warmup) > "$d/bench_c${c}.json" 2>&1
    agg=$(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$d/bench_c${c}.json" | head -1)
    p95=$(grep -o '"p95": [0-9]*' "$d/bench_c${c}.json" | head -1)
    echo "  $name c=$c -> $agg $p95"
  done
}

# ---------- single-worker matrix ----------
run() { # name model flags...
  local name=$1 model=$2; shift 2
  start_server "$name" "$model" "$@" || return 0
  bench_cfg "$name"
}

run base8k   "$MODEL" -c 8192  -np 4 --threads 8 --threads-batch 8
run base16k  "$MODEL" -c 16384 -np 4 --threads 8 --threads-batch 8
run np8      "$MODEL" -c 32768 -np 8 --threads 8 --threads-batch 8 --poll 100
run np6      "$MODEL" -c 24576 -np 6 --threads 8 --threads-batch 8
run kvq8     "$MODEL" -c 16384 -np 8 --threads 8 --threads-batch 8 \
            -ctk q8_0 -ctv q8_0 --poll 100
run faon     "$MODEL" -c 16384 -np 8 --threads 8 --threads-batch 8 \
            -fa on --poll 100
run kvq8fa   "$MODEL" -c 16384 -np 8 --threads 8 --threads-batch 8 \
            -ctk q8_0 -ctv q8_0 -fa on --poll 100
run ub256    "$MODEL" -c 16384 -np 8 --threads 8 --threads-batch 8 \
            -ub 256 -fa on --poll 100
run t6       "$MODEL" -c 16384 -np 8 --threads 6 --threads-batch 6 \
            -fa on --poll 100
[ -n "$Q4" ] && run q4k      "$Q4" -c 16384 -np 8 --threads 8 \
            --threads-batch 8 -fa on --poll 100

# ---------- multi-worker (2 x split threads) ----------
if [ "${SKIP_MULTI:-0}" != "1" ]; then
  pkill -f "llama-server.*--port 993" 2>/dev/null; sleep 2
  echo "=== multi-worker w1+w2 ==="
  for p in 9931 9932; do
    nohup ./build/bin/llama-server -m "$MODEL" \
      --alias "parkville-mw$p" --host 127.0.0.1 --port "$p" \
      -c 16384 -np 4 --threads 4 --threads-batch 4 -fa on \
      --poll 100 --jinja > "$OUT/mw${p}_server.log" 2>&1 &
  done
  for p in 9931 9932; do
    for j in $(seq 1 120); do
      curl -sf "http://127.0.0.1:$p/health" >/dev/null 2>&1 && break; sleep 1
    done
  done
  cd "$ROOT"
  nohup python3.9 -m parkllm.lb --workers 127.0.0.1:9931,127.0.0.1:9932 \
    --port 9930 > "$OUT/lb.log" 2>&1 &
  sleep 2
  d="$OUT/multiworker"; mkdir -p "$d"
  for c in $CONC; do
    python3.9 -m parkllm.bench --url http://127.0.0.1:9930 \
      --mode completion --concurrency "$c" --turns "$TURNS" \
      --n-predict "$N_PREDICT" --no-warmup > "$d/bench_c${c}.json" 2>&1
    echo "  mw c=$c -> $(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$d/bench_c${c}.json" | head -1)"
  done
fi

# ---------- restore single best-guess server ----------
start_server "final" "$MODEL" -c 16384 -np 8 --threads 8 \
  --threads-batch 8 -ctk q8_0 -ctv q8_0 -fa on --poll 100

echo "matrix done -> $OUT"
echo "now run: python3.9 -m parkllm.report"
