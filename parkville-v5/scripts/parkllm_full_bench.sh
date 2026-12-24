#!/bin/bash
# ParkLLM full benchmark: single-worker conc sweep + 1-4 worker LB compare.
# All results -> logs/parkllm/fullbench/<ts>/ ; then python3.9 -m parkllm.report
#
#   ./scripts/parkllm_full_bench.sh           # full run (~45-60 min)
#   QUICK=1 ./scripts/parkllm_full_bench.sh   # fewer levels (~20 min)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

MODEL="$ROOT/models/merged/parkville_v1-q8_0.gguf"
[ -f "$MODEL" ] || MODEL=$(ls "$ROOT"/models/merged/*parkville*.gguf | head -1)
TS="$(date +%Y%m%d_%H%M%S)"; OUT="$ROOT/logs/parkllm/fullbench/$TS"
mkdir -p "$OUT"

if [ "${QUICK:-0}" = "1" ]; then
  CONC_SINGLE="8 16 32"; CONC_MW="16 32"
else
  CONC_SINGLE="4 8 16 24 32 48 64 128"; CONC_MW="8 16 32 64"
fi
TURNS=2; N_PREDICT=96
PORT0=9931; LB=9930

pgrep -f "parkllm.monitor" >/dev/null || \
  echo "WARN: start cpu monitor: MONITOR_INTERVAL=1 python3.9 -m parkllm.monitor" >&2

stop_all() {
  pkill -f "llama-server.*--port 993" 2>/dev/null
  pkill -f "parkllm.lb" 2>/dev/null; sleep 3
}

wait_health() { # port
  for j in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0
    sleep 1
  done; return 1
}

# ---------- PHASE A: single worker direct ----------
echo "########## PHASE A: single worker :9931 ##########"
stop_all
nohup ./build/bin/llama-server -m "$MODEL" \
  --alias parkville-single --host 127.0.0.1 --port 9931 \
  -c 16384 -np 4 --threads 8 --threads-batch 8 \
  -ctk q8_0 -ctv q8_0 -fa on --poll 100 --jinja \
  > "$OUT/single_server.log" 2>&1 &
wait_health 9931 || { echo "single server failed"; exit 1; }
# warmup
curl -sf http://127.0.0.1:9931/completion -H "Content-Type: application/json" \
  -d '{"prompt":"hi","n_predict":8}' >/dev/null 2>&1

for c in $CONC_SINGLE; do
  python3.9 -m parkllm.bench --url http://127.0.0.1:9931 \
    --mode completion --concurrency "$c" --turns "$TURNS" \
    --n-predict "$N_PREDICT" > "$OUT/single_c${c}.json" 2>&1
  echo "  single c=$c -> $(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$OUT/single_c${c}.json" | head -1)"
done

# ---------- PHASE B: 1-4 workers behind LB ----------
for W in 1 2 3 4; do
  echo "########## PHASE B: $W worker(s) via LB :$LB ##########"
  stop_all
  PER=$((8 / W)); [ $PER -lt 2 ] && PER=2
  for i in $(seq 0 $((W-1))); do
    p=$((PORT0+i))
    free=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$free" -lt 2000 ] && { echo "LOW MEM ${free}MB - stop at $W workers"; break 2; }
    nohup ./build/bin/llama-server -m "$MODEL" \
      --alias "parkville-w$((i+1))" --host 127.0.0.1 --port "$p" \
      -c 16384 -np 4 --threads "$PER" --threads-batch "$PER" \
      -ctk q8_0 -ctv q8_0 -fa on --poll 100 --jinja \
      > "$OUT/w${W}_p${p}.log" 2>&1 &
    sleep 2
  done
  ok=1
  for i in $(seq 0 $((W-1))); do wait_health $((PORT0+i)) || ok=0; done
  [ "$ok" = 0 ] && { echo "workers failed health - skip $W"; continue; }
  URLS=$(for i in $(seq 0 $((W-1))); do printf "127.0.0.1:%d," $((PORT0+i)); done | sed 's/,$//')
  cd "$ROOT"
  nohup python3.9 -m parkllm.lb --workers "$URLS" --port "$LB" \
    --inflight 4 --req-log "$OUT/w${W}_requests.jsonl" \
    > "$OUT/w${W}_lb.log" 2>&1 &
  sleep 3
  for c in $CONC_MW; do
    python3.9 -m parkllm.bench --url "http://127.0.0.1:$LB" \
      --mode completion --concurrency "$c" --turns "$TURNS" \
      --n-predict "$N_PREDICT" > "$OUT/w${W}_c${c}.json" 2>&1
    echo "  ${W}w c=$c -> $(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$OUT/w${W}_c${c}.json" | head -1)"
  done
done

# ---------- restore single worker ----------
stop_all
nohup ./build/bin/llama-server -m "$MODEL" \
  --alias parkville-final --host 127.0.0.1 --port 9931 \
  -c 16384 -np 4 --threads 8 --threads-batch 8 \
  -ctk q8_0 -ctv q8_0 -fa on --poll 100 --jinja \
  > "$OUT/final_server.log" 2>&1 &
wait_health 9931 && echo "final single worker restored on :9931"

echo "fullbench done -> $OUT"
echo "report: cd $ROOT && python3.9 -m parkllm.report"
