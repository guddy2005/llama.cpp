#!/bin/bash
# Start the Parkville GGUF llama-server for load testing.
# Safe to re-run: exits early if a server is already listening on the port.
set -u

PORT="${LLM_PORT:-9931}"
CTX="${CTX:-8192}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 8)}"
TB="${TB:-$THREADS}"
SLOTS="${SLOTS:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
HOST="${HOST:-127.0.0.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$ROOT/logs/llama"
mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/server_${TS}.log"

# ---- locate GGUF (never download, never modify) ----
# MODEL_PATH env overrides auto-detection (e.g. q4_k_m variant)
MODEL="${MODEL_PATH:-}"
if [ -z "$MODEL" ]; then
  for cand in \
  "$ROOT/models/merged/parkville_v2-q8_0.gguf" \
  "$ROOT/models/merged/parkville_v1-q8_0.gguf" \
  "$ROOT/models/merged/"*parkville*.gguf \
  "$REPO_ROOT/models/"*parkville*.gguf \
  "$ROOT/models/"*parkville*.gguf; do
  if [ -f "$cand" ]; then MODEL="$cand"; break; fi
  done
fi
if [ -z "$MODEL" ]; then
  echo "ERROR: no parkville GGUF found under $ROOT/models or $REPO_ROOT/models" >&2
  exit 1
fi
echo "model: $MODEL"

# ---- duplicate check ----
if ss -tln 2>/dev/null | grep -q ":$PORT "; then
  echo "port $PORT already in use - server already running, nothing to do"
  exit 0
fi
if pgrep -f "llama-server.*--port $PORT" >/dev/null 2>&1; then
  echo "llama-server on port $PORT already running"
  exit 0
fi

# ---- resource guard: keep ~2GB headroom ----
AVAIL_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
echo "MemAvailable: ${AVAIL_MB}MB, threads=$THREADS, slots=$SLOTS, ctx=$CTX"
if [ "${AVAIL_MB:-0}" -lt 2500 ]; then
  echo "WARN: low memory (${AVAIL_MB}MB) - reduce SLOTS/CTX or wait" >&2
fi

# ---- start ----
cd "$REPO_ROOT"
nohup ./build/bin/llama-server \
  -m "$MODEL" \
  --alias parkville-loadtest \
  --host "$HOST" --port "$PORT" \
  -c "$CTX" -np "$SLOTS" --threads "$THREADS" --threads-batch "$TB" \
  $EXTRA_ARGS --jinja > "$LOG" 2>&1 &
PID=$!
echo "started llama-server pid=$PID log=$LOG"

# ---- wait for health ----
for i in $(seq 1 120); do
  if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "READY after ${i}s: http://$HOST:$PORT/health"
    # warmup: force graph alloc + first-token path so benchmarks don't pay it
    curl -sf "http://$HOST:$PORT/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":8}' \
      >/dev/null 2>&1 && echo "warmup done"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: server died during startup - see $LOG" >&2
    tail -20 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
echo "ERROR: health check timed out - see $LOG" >&2
tail -20 "$LOG" >&2
exit 1
