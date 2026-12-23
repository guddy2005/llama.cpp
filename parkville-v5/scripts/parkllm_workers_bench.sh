#!/bin/bash
# Compare 1/2/3/4 llama-server workers behind the ParkLLM LB on the same
# 8-vCPU box. Each config: restart workers, warm LB, bench c=16/32.
# Results -> logs/parkllm/workers_bench/<ts>/<W>w/
#
#   ./scripts/parkllm_workers_bench.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$REPO_ROOT"

PORT0=9931; LB_PORT=9930
CTX="${CTX:-16384}"; SLOTS="${SLOTS:-4}"
CONC="${CONC:-16 32}"; TURNS="${TURNS:-3}"; N_PREDICT="${N_PREDICT:-128}"
TS="$(date +%Y%m%d_%H%M%S)"; OUT="$ROOT/logs/parkllm/workers_bench/$TS"
mkdir -p "$OUT"

stop_all() {
  pkill -f "llama-server.*--port 993" 2>/dev/null
  pkill -f "parkllm.lb" 2>/dev/null
  sleep 3
}

for W in 1 2 3 4; do
  echo "########## WORKERS=$W ##########"
  stop_all
  PER=$((8 / W)); [ $PER -lt 2 ] && PER=2
  for i in $(seq 0 $((W-1))); do
    p=$((PORT0+i))
    free=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$free" -lt 2000 ]; then echo "LOW MEM ${free}MB - skip w$W"; break 2; fi
    nohup ./build/bin/llama-server \
      -m "$ROOT/models/merged/parkville_v1-q8_0.gguf" \
      --alias "parkville-w$((i+1))" --host 127.0.0.1 --port "$p" \
      -c "$CTX" -np "$SLOTS" --threads "$PER" --threads-batch "$PER" \
      -ctk q8_0 -ctv q8_0 -fa on --poll 100 --jinja \
      > "$OUT/w${W}_p${p}.log" 2>&1 &
    sleep 2
  done
  for i in $(seq 0 $((W-1))); do
    p=$((PORT0+i))
    for j in $(seq 1 180); do
      curl -sf "http://127.0.0.1:$p/health" >/dev/null 2>&1 && break; sleep 1
    done
  done
  URLS=$(for i in $(seq 0 $((W-1))); do printf "127.0.0.1:%d," $((PORT0+i)); done | sed 's/,$//')
  cd "$ROOT"
  nohup python3.9 -m parkllm.lb --workers "$URLS" --port "$LB_PORT" \
    --inflight "$SLOTS" --req-log "$OUT/w${W}_requests.jsonl" \
    > "$OUT/w${W}_lb.log" 2>&1 &
  sleep 2
  d="$OUT/${W}w"; mkdir -p "$d"
  for c in $CONC; do
    python3.9 -m parkllm.bench --url "http://127.0.0.1:$LB_PORT" \
      --mode completion --concurrency "$c" --turns "$TURNS" \
      --n-predict "$N_PREDICT" > "$d/bench_c${c}.json" 2>&1
    echo "  ${W}w c=$c -> $(grep -o '"aggregate_tok_per_sec": [0-9.]*' "$d/bench_c${c}.json" | head -1)"
  done
done

stop_all
echo "done -> $OUT"
echo "compare: for d in $OUT/*/; do echo \$d; grep -h aggregate \$d/bench_c*.json; done"
