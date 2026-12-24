#!/bin/bash
# Start ParkLLM CPU monitor in background.
# Safe to re-run: exits if a monitor is already running.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/parkllm/cpu

if pgrep -f "parkllm.monitor" >/dev/null 2>&1; then
  echo "cpu monitor already running:"
  pgrep -af "parkllm.monitor"
  exit 0
fi

MATCH_ARGS=""
for m in ${MONITOR_MATCH:-llama-server}; do
  MATCH_ARGS="$MATCH_ARGS --match $m"
done

nohup python3.9 -m parkllm.monitor $MATCH_ARGS \
  --interval "${MONITOR_INTERVAL:-2}" \
  > logs/parkllm/cpu_monitor.out 2>&1 &
PID=$!
echo "cpu monitor started pid=$PID"
echo "logs -> $ROOT/logs/parkllm/cpu/<timestamp>/"
echo "latest out -> $ROOT/logs/parkllm/cpu_monitor.out"
