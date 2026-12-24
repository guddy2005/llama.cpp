#!/bin/bash
# ParkLLM 500-conversation soak test: 10 min continuous loop + CPU monitor.
#
#   ./scripts/run_500_loop.sh            # full run (cleans old test logs first)
#   KEEP_LOGS=1 ./scripts/run_500_loop.sh
#   DURATION=600 USERS=500 ./scripts/run_500_loop.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

USERS="${USERS:-500}"
DURATION="${DURATION:-600}"
AGENT_PORT="${AGENT_PORT:-8474}"
LLM_PORT="${LLM_PORT:-9931}"

# ---- 1. clean previous test logs (keep dir structure) ----
if [ "${KEEP_LOGS:-0}" != "1" ]; then
  echo "[clean] removing previous test logs..."
  rm -rf logs/live_conversations/* logs/load_test/* \
         logs/parkllm/bench/* logs/parkllm/sweep/* logs/parkllm/cpu/* \
         logs/live_500.log logs/cpu_monitor.out 2>/dev/null
fi

# ---- 2. ensure services ----
if ! curl -sf "http://127.0.0.1:$LLM_PORT/health" >/dev/null 2>&1; then
  echo "[start] llama-server :$LLM_PORT"
  CTX="${CTX:-32768}" SLOTS="${SLOTS:-8}" THREADS="${THREADS:-8}" TB="${TB:-8}" \
    EXTRA_ARGS="${EXTRA_ARGS:---poll 100}" \
    ./scripts/start_llm_server.sh || exit 1
fi
if ! curl -sf "http://127.0.0.1:$AGENT_PORT/health" >/dev/null 2>&1; then
  echo "[start] agent api :$AGENT_PORT"
  nohup python3.9 -m agent.server --llm-url "http://127.0.0.1:$LLM_PORT" \
    --port "$AGENT_PORT" > logs/agent_server.log 2>&1 &
  sleep 6
fi
curl -sf "http://127.0.0.1:$AGENT_PORT/health" >/dev/null 2>&1 || {
  echo "agent api not healthy"; exit 1; }

# ---- 3. fresh CPU monitor ----
./scripts/stop_cpu_monitor.sh >/dev/null 2>&1
./scripts/start_cpu_monitor.sh
MON_DIR=$(ls -td logs/parkllm/cpu/*/ 2>/dev/null | head -1)
echo "[monitor] $MON_DIR"

# ---- 4. run soak test ----
echo "[test] $USERS users x ${DURATION}s continuous conversations"
TS=$(date +%Y%m%d_%H%M%S)
python3.9 scripts/live_conversation_load_test.py \
  --url "http://127.0.0.1:$AGENT_PORT" \
  --llm-url "http://127.0.0.1:$LLM_PORT" \
  --users "$USERS" --duration "$DURATION" \
  > "logs/live_${USERS}_${TS}.log" 2>&1
RC=$?

# ---- 5. report paths ----
LATEST=$(ls -td logs/live_conversations/*/ 2>/dev/null | head -1)
echo "=============================================="
echo "DONE rc=$RC"
echo "conversations : $LATEST"
echo "  summary.json / report.md / *.csv"
echo "cpu monitor   : $MON_DIR"
echo "  system.csv (per-core cpu, ram, swap)"
echo "  workers.csv (per llama-server cpu/rss)"
echo "live log      : logs/live_${USERS}_${TS}.log"
echo "=============================================="
exit $RC
