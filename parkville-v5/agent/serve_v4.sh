#!/bin/bash
# Serve the Parkville Qwen V4 GGUF (Qwen2.5-0.5B-Instruct LoRA, q8_0)
# for the agent's RAG LLM backend.
#
# Prereq: parkville-qwen05b-v4-q8_0.gguf must exist on this machine.
#   scp it to /home/guddy/llama.cpp/models/ if missing.
#
# Then run the agent against it:
#   python3.9 -m agent.server --llm-url http://127.0.0.1:8475 \
#       --model-id parkville-v4 --port 8474
set -e
cd "$(dirname "$0")/.."

MODEL=models/parkville-qwen05b-v4-q8_0.gguf
if [ ! -f "$MODEL" ]; then
    # fallback: repo-root models dir (llama.cpp checkout)
    MODEL=../models/parkville-qwen05b-v4-q8_0.gguf
fi
if [ ! -f "$MODEL" ]; then
    echo "GGUF not found. Copy parkville-qwen05b-v4-q8_0.gguf to" >&2
    echo "  /home/guddy/llama.cpp/models/  or  parkville-v5/models/" >&2
    exit 1
fi

exec ./../build/bin/llama-server \
    -m "$MODEL" \
    --alias parkville-v4 \
    --host 127.0.0.1 --port 8475 \
    -c 4096 -ngl 0 --jinja
