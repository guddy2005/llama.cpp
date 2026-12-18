# V5.1 Training Readiness

Status: DATASET READY - awaiting user approval. NO training started.

## Files

- Train: `data/train/v51_initial.jsonl` (314 rows)
- Held-out eval: `data/test/evaluation_test_set.jsonl` (42 rows, disjoint from train)
- Cleaned audit copy: `data/validated/v51_cleaned.jsonl` (356 rows with _metadata)
- Rejected: `data/validated/v51_rejected.jsonl` (11 rows)
- Report: `reports/dataset_quality_report.md`
- Prompt: `updated_system_prompt.txt`

## What changed vs V5.0

- System prompt: general assistant default, Parkville specialization on
  intent. No forced sales pitch, no "Never state prices" blanket rule.
- Sales Manager deflections: 91 answers still mention sales team -
  all sourced from verified facts.json where escalation is genuinely needed.
- Multi-question training rows added: 0.
- Fact-grounded rows generated ONLY from facts.json (90 rows,
  tracked via _source="fact:<id>").
- No property facts invented. Prices/sizes/dates only where facts.json
  states them.

## Before training (server)

1. Copy `data/train/v51_initial.jsonl` to server `data/train/`.
2. Copy `updated_system_prompt.txt` content into train system prompt
   (already embedded in every row's messages[0]).
3. Train: BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct VERSION=V5.1
   TRAIN_DATA=data/train/v51_initial.jsonl EPOCHS=3 LR=1e-4 MAX_LEN=768
   BATCH_SIZE=2 GRAD_ACCUM=8 (same recipe as V5.0, ~30-45 min CPU).
4. Eval against `data/test/evaluation_test_set.jsonl` AND manual CLI
   checks (greeting, identity, multi-question, Devanagari, Hinglish).
5. Compare with V5.0 adapter before promoting. Do NOT overwrite V4/V5.0.
