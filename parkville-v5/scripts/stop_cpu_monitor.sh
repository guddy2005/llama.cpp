#!/bin/bash
# Stop the ParkLLM CPU monitor (does NOT touch llama-server workers).
set -u
if pgrep -f "parkllm.monitor" >/dev/null 2>&1; then
  pkill -f "parkllm.monitor"
  echo "cpu monitor stopped"
else
  echo "no cpu monitor running"
fi
