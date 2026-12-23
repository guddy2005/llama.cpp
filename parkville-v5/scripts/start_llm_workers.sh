#!/bin/bash
# Start N llama-server workers on consecutive ports with split threads,
# then the ParkLLM load balancer on LB_PORT.
#
#   WORKERS=2 THREADS_TOTAL=8 ./scripts/start_llm_workers.sh
#   WORKERS=2 ./scripts/start_llm_workers.sh --no-lb   # workers only
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

WORKERS="${WORKERS:-2}"
PORT0="${PORT0:-9931}"
LB_PORT="${LB_PORT:-9930}"
CTX="${CTX:-16384}"
SLOTS="${SLOTS:-4}"          # per worker
TOTAL_THREADS="${THREADS_TOTAL:-8}"
TB="${TB:-$TOTAL_THREADS}"
PER_THREADS=$(( TOTAL_THREADS / WORKERS ))
[ "$PER_THREADS" -lt 1 ] && PER_THREADS=1
MODEL="$ROOT/models/merged/parkville_v1-q8_0.gguf"
[ -f "$MODEL" ] || MODEL=$(ls "$ROOT"/models/merged/*parkville*.gguf 2>/dev/null | head -1)

START_LB=1
[ "${1:-}" = "--no-lb" ] && START_LB=0

for i in $(seq 0 $((WORKERS-1))); do
  port=$((PORT0+i))
  if ss -tln 2>/dev/null | grep -q ":$port "; then
    echo "port $port busy - skip worker $i"; continue
  fi
  log="$ROOT/logs/llama/worker_${port}.log"
  nohup ./build/bin/llama-server -m "$MODEL" \
    --alias "parkville-w$((i+1))" --host 127.0.0.1 --port "$port" \
    -c "$CTX" -np "$SLOTS" --threads "$PER_THREADS" \
    --threads-batch "$PER_THREADS" --jinja > "$log" 2>&1 &
  echo "worker $((i+1)) pid=$! port=$port threads=$PER_THREADS slots=$SLOTS ctx=$CTX"
done

# wait for all workers healthy
for i in $(seq 0 $((WORKERS-1))); do
  port=$((PORT0+i))
  for j in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1 && break
    sleep 1
  done
done
echo "workers healthy"

if [ "$START_LB" = "1" ]; then
  if ss -tln 2>/dev/null | grep -q ":$LB_PORT "; then
    echo "lb already on :$LB_PORT"
  else
    WORKER_URLS=$(for i in $(seq 0 $((WORKERS-1))); do
      printf "127.0.0.1:%d," $((PORT0+i)); done | sed 's/,$//')
    cd "$ROOT"
    nohup python3.9 -m parkllm.lb --workers "$WORKER_URLS" \
      --port "$LB_PORT" > logs/lb.log 2>&1 &
    echo "lb pid=$! on :$LB_PORT -> $WORKER_URLS"
    sleep 2
    curl -s "http://127.0.0.1:$LB_PORT/health" && echo
  fi
fi
