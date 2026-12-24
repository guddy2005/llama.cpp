#!/bin/bash
# Rollback: restore single-worker llama-server + agent on 9931/8474.
# Kills LB and extra workers. Does NOT touch models or datasets.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "[rollback] stopping lb, workers, agent, tests"
pkill -f "parkllm.lb" 2>/dev/null
pkill -f "llama-server" 2>/dev/null
pkill -f "agent.server" 2>/dev/null
pkill -f "live_conversation_load_test" 2>/dev/null
pkill -f "parkllm.bench" 2>/dev/null
sleep 3

echo "[rollback] starting single worker (baseline config)"
CTX=16384 SLOTS=4 THREADS=8 TB=8 \
  EXTRA_ARGS="-ctk q8_0 -ctv q8_0 -fa on --poll 100" \
  ./scripts/start_llm_server.sh || exit 1

echo "[rollback] starting agent -> :9931"
nohup python3.9 -m agent.server --llm-url http://127.0.0.1:9931 \
  --port 8474 > logs/agent_server.log 2>&1 &
sleep 5
curl -s http://127.0.0.1:8474/health && echo " <- agent ok"
curl -s http://127.0.0.1:9931/health && echo " <- llm ok"
echo "[rollback] done. LB removed; single worker on :9931."
