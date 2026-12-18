# Stage 1 Status — Multilingual Sales Discovery

## Objective
Teach Qwen2.5-1.5B-Instruct sales-discovery conversation skills in
English / Devanagari Hindi / Roman Hinglish, WITHOUT Parkville-specific
facts, while preserving general language ability via a replay set.

## Pipeline audit (done)
- Chat template: Qwen im_start via `apply_chat_template` — correct.
- Labels: prompt masked with -100, only assistant tokens trained — correct.
- No language router exists in training; response language is learned
  from data. V5.0's English→Hindi drift was a DATA problem (53%
  Devanagari answers + sales templates), not a pipeline bug.
- V5.x adapters are NOT used as parent — Stage 1 is a fresh LoRA on
  the original base.

## Dataset (done — awaiting approval before training)
- Builder: `dataset/build_stage1_sales.py`
- Rows: 1573 total → train 1261 / validation 156 / test 156
- Language split: en 493 / hi-dev 539 / hi-ro 541
- Composition:
  - sales dialogues: 1358 (70 profiles x 3 langs x ~7 assistant turns,
    every turn emitted with full prior context)
  - general replay: 160 (greetings, QA, chitchat, honest-missing-info)
  - objections: 30, sales multi-question: 19, follow-ups: 6
- Zero train/test overlap on full conversation text.
- Customer slot answers localized per language (no English leakage
  inside Hindi/Hinglish dialogues).
- Report: `reports/stage1_dataset_quality.md`

## What's intentionally excluded
- No Parkville names, prices, sizes, amenities, TNRERA, Sales Manager
  scripts (except generic "team will share verified details" deflection
  which is the correct sales behaviour).
- No basic-English/greeting drills beyond the 160-row replay set —
  base model already handles those.

## Next steps (need user approval)
1. Copy `data/stage1/*.jsonl` to server, run Stage 1 training with
   `configs/stage1_config.yaml` settings (CPU-safe: batch 1,
   accum 16, max_len 768→512 if OOM).
2. Evaluate on `data/stage1/test.jsonl` + manual CLI checks:
   discovery questions, language matching, no price quotes,
   general-conversation retention.
3. Only if eval passes: mark adapter VERIFIED, save config+hashes.
   Do NOT merge to GGUF yet. Do NOT touch V4/V5/V5.1.

## Status: DATASET READY — training NOT started
