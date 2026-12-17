#!/usr/bin/env bash
# Nightly knowledge-base refresh.
# Scrapes $SITE_URL, verifies every fact in kb/facts.json against fresh
# site content, and logs weak facts for manual review. No retraining.
#
# Cron example (runs 2 AM daily):
#   0 2 * * * cd /home/guddy/llama.cpp/parkville-pipeline && ./nightly_kb.sh >> kb_update.log 2>&1
#
# Required env (or edit the defaults below):
#   SITE_URL     - project website to scrape
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3.9}

echo "=== KB update $(date -Is) ==="

# 1. scrape fresh site content (SITE_URL env, or default seeds)
"$PY" scrape.py

# 2. verify all KB facts against the fresh corpus
"$PY" build_kb.py

echo "=== KB update done $(date -Is) ==="
