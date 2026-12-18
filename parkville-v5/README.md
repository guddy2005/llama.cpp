# Parkville V5 — Multilingual Incremental Real-Estate Intelligence

Trilingual (English / Devanagari Hindi / Romanized Hinglish) conversational
model for House of Hiranandani + Parkville sales, built on continual
learning: LoRA adapters + experience replay + measured promotion.

## Layout

- `configs/config.yaml` — single config source
- `ingestion/` — houseofhiranandani.com crawler (robots.txt-aware) -> raw JSONL
- `knowledge/` — chunker, embeddings (multilingual-e5), FAISS retriever
- `kb_runtime/` — migrated live KB-first voice agent runtime (kb_proxy,
  facts.json, nightly KB refresh). Self-contained; paths unchanged.
- `dataset/` — validator (schema/dedup/lang/category), balancer
- `continual_learning/` — replay buffer, dataset mixer, adapter lineage,
  checkpoint manager
- `evaluation/` — heuristic eval suite + regression gate
- `incremental_train.py` — LoRA/QLoRA trainer (CPU fp32 or CUDA 4-bit)
- `train.py` — V5.0 initial run wrapper
- `export/` — merge adapter -> HF -> GGUF quantize

## Quick start

```bash
# 1. ingest website knowledge
python -m ingestion.crawler --base https://www.houseofhiranandani.com \
    --out data/raw/hoh_pages.jsonl --from-sitemap --max-pages 400

# 2. build retrieval index
python -m knowledge.embeddings --records data/raw/hoh_pages.jsonl

# 3. validate + balance training data
python -m dataset.validator data/validated/v5.jsonl data/validated/v5_v.jsonl
python -m dataset.balancer --input data/validated/v5_v.jsonl \
    --output data/train/v5_initial.jsonl

# 4. initial training (CPU: BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct)
BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct VERSION=V5.0 \
    EPOCHS=3 LR=1e-4 python incremental_train.py

# 5. evaluate + promote/reject
python -m evaluation.evaluate --candidate v5.0

# 6. export GGUF
python -m export.merge_adapter --base Qwen/Qwen2.5-1.5B-Instruct \
    --adapter models/adapters/stable --out models/merged/v5
python -m export.convert_gguf --model models/merged/v5 \
    --out models/gguf/v5-q8_0.gguf --quant q8_0
```

## Incremental update

```bash
python -m dataset.validator new_data.jsonl data/validated/v5.1_v.jsonl
python -m continual_learning.dataset_mixer \
    --new data/validated/v5.1_v.jsonl --output data/train/v5.1_mixed.jsonl
PARENT_ADAPTER=models/adapters/stable VERSION=V5.1 \
    TRAIN_DATA=data/train/v5.1_mixed.jsonl python incremental_train.py
python -m evaluation.evaluate --candidate v5.1
```

## Rules

- V4 artifacts are protected — see `docs/PHASE1_AUDIT.md`, backup at
  `../v4-backup/`.
- Candidates never overwrite stable; promotion requires eval pass.
- Facts come from the KB/RAG layer; the LLM handles language + conversation.
- No fabricated property data — unverified info must be marked as such.
