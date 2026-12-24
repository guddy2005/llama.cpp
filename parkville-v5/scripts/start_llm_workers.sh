#!/bin/bash
# Start N llama-server workers on consecutive ports with split threads,
# then the ParkLLM load balancer on LB_PORT.
#
#   WORKERS=2 THREADS_TOTAL=8 ./scripts/start_llm_workers.sh
#   WORKERS=4 THREADS_TOTAL=8 SLOTS=2 ./scripts/start_llm_workers.sh
#   ./scripts/start_llm_workers.sh --no-lb        # workers only
#
# RAM guard: aborts if MemAvailable < MIN_FREE_MB before each worker.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

WORKERS="${WORKERS:-2}"
PORT0="${PORT0:-9931}"
LB_PORT="${LB_PORT:-9930}"
CTX="${CTX:-16384}"
SLOTS="${SLOTS:-4}"              # per worker
TOTAL_THREADS="${THREADS_TOTAL:-8}"
EXTRA_ARGS="${EXTRA_ARGS:--fa on --poll 100}"
MIN_FREE_MB="${MIN_FREE_MB:-2500}"
PER_THREADS=$(( TOTAL_THREADS / WORKERS ))
[ "$PER_THREADS" -lt 1 ] && PER_THREADS=1
MODEL="${MODEL_PATH:-$ROOT/models/merged/parkville_v1-q8_0.gguf}"
[ -f "$MODEL" ] || MODEL=$(ls "$ROOT"/models/merged/*parkville*.gguf 2>/dev/null | head -1)

START_LB=1
[ "${1:-}" = "--no-lb" ] && START_LB=0

avail_mb() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }

for i in $(seq 0 $((WORKERS-1))); do
  port=$((PORT0+i))
  if ss -tln 2>/dev/null | grep -q ":$port "; then
    echo "port $port busy - skip worker $i"; continue
  fi
  free=$(avail_mb)
  if [ "$free" -lt "$MIN_FREE_MB" ]; then
    echo "STOP: MemAvailable=${free}MB < ${MIN_FREE_MB}MB - not starting worker $i" >&2
    break
  fi
  log="$ROOT/logs/llama/worker_${port}.log"
  nohup ./build/bin/llama-server -m "$MODEL" \
    --alias "parkville-w$((i+1))" --host 127.0.0.1 --port "$port" \
    -c "$CTX" -np "$SLOTS" --threads "$PER_THREADS" \
    --threads-batch "$PER_THREADS" $EXTRA_ARGS --jinja > "$log" 2>&1 &
  echo "worker $((i+1)) pid=$! port=$port threads=$PER_THREADS slots=$SLOTS ctx=$CTX free=${free}MB"
  sleep 2   # stagger model loads
 done

for i in $(seq 0 $((WORKERS-1))); do
  port=$((PORT0+i))
  ok=0
  for j in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
    sleep 1
  done
  [ "$ok" = 1 ] && echo "worker port=$port healthy" || \
    echo "worker port=$port FAILED (see logs/llama/worker_${port}.log)" >&2
done

if [ "$START_LB" = "1" ]; then
  if ss -tln 2>/dev/null | grep -q ":$LB_PORT "; then
    echo "lb already on :$LB_PORT"
  else
    WORKER_URLS=$(for i in $(seq 0 $((WORKERS-1))); do
      printf "127.0.0.1:%d," $((PORT0+i)); done | sed 's/,$//')
    cd "$ROOT"
    mkdir -p logs/parkllm/lb
    nohup python3.9 -m parkllm.lb --workers "$WORKER_URLS" \
      --port "$LB_PORT" --inflight "${INFLIGHT:-0}" \
      --req-log "logs/parkllm/lb/requests_$(date +%Y%m%d_%H%M%S).jsonl" \
      > logs/lb.log 2>&1 &
    echo "lb pid=$! on :$LB_PORT -> $WORKER_URLS"
    sleep 2
    curl -s "http://127.0.0.1:$LB_PORT/health" && echo
  fi
fi
