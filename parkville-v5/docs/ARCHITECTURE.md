# V5 Architecture

## Design principles

1. **KB-first inference, LLM for language** — verified facts come from the
   knowledge base (RAG over `knowledge/` + curated `kb/facts.json` lineage).
   The LLM handles conversation, paraphrase, multi-question decomposition,
   and chit-chat. It is never the sole source of property facts.
2. **Parameter-efficient continual learning** — LoRA adapters, never full
   retraining. One adapter per milestone; stable/candidate separation.
3. **Experience replay** — every incremental run mixes NEW + REPLAY +
   language-balanced sampling. Replay buffer is a persistent JSONL store.
4. **Measurable promotion** — candidates are evaluated against the stable
   checkpoint; regression beyond thresholds => rejected, stable untouched.

## Directory map

```
parkville-v5/
  configs/config.yaml        single source of truth
  ingestion/                 website -> raw knowledge (crawler, sitemap, extractor)
  knowledge/                 chunks, embeddings, retriever, source tracker
  dataset/                   jsonl validation, dedup, language detect, balance
  continual_learning/        replay buffer, mixer, incremental trainer,
                             adapter + checkpoint managers, rollback
  evaluation/                language / multi-intent / context / domain /
                             forgetting evals + report generator
  inference/                 HF loader, conversation manager, response engine
  export/                    merge adapter, GGUF convert/quantize
  models/{base,adapters,checkpoints}
  data/{raw,processed,validated,replay,train,validation,test}
  reports/  logs/  tests/  docs/
```

## Versioning

`V5` base -> `V5.1` general convo -> `V5.2` HoH knowledge ->
`V5.3` Parkville specialization -> `V5.4` multi-question -> `V6` consolidated.

Each milestone = one LoRA adapter dir + manifest JSON:

```json
{
  "version": "V5.3",
  "adapter": "models/adapters/candidates/v5.3",
  "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
  "parent": "V5.2",
  "dataset_manifest": "data/validated/v5.3.jsonl",
  "replay_samples": 800,
  "config": "configs/config.yaml",
  "eval_report": "reports/v5.3_eval.json",
  "status": "candidate|stable|rejected",
  "created": "ISO-8601"
}
```

Promotion rule: candidate becomes stable only if `evaluate.py` passes all
thresholds in `config.yaml:regression_thresholds`.

## Continual learning flow

```
new_dataset.jsonl
   -> dataset/validator.py      (schema, dedup, language label, category)
   -> data/validated/<ver>.jsonl
dataset_mixer.py
   -> NEW + sample(replay_buffer, replay_ratio)
   -> language_balancer.py      (equal en/hi-dev/hi-ro share)
   -> data/train/<ver>_mixed.jsonl
incremental_train.py
   -> load base + parent adapter (or stable)
   -> QLoRA/LoRA train
   -> save candidate adapter + checkpoint
   -> register in adapter_manager (lineage: parent recorded)
evaluate.py
   -> run evals vs stable checkpoint
   -> PASS -> promote to stable; FAIL -> keep stable, archive candidate
```

## Multi-question handling

Two layers:

1. `inference/response_engine.py` decomposes compound queries into
   sub-questions (rule-based split on ,/?/aur/and + LLM fallback).
2. Each sub-question is routed: KB lookup first (knowledge retriever),
   then LLM. Coverage tracker ensures every detected sub-question is
   answered, clarified, or explicitly marked "no verified info".

## Knowledge / RAG

- `ingestion/` crawls houseofhiranandani.com respecting robots.txt and
  crawl-delay; stores raw pages with URL + fetch date.
- `knowledge/chunker.py` semantic-chunks; `embeddings.py` produces vectors
  (sentence-transformers, multilingual-e5 or similar small model);
  `retriever.py` FAISS/hnsw or cosine fallback; every chunk keeps
  source_url/title/project/date for citation and re-verification.

## Honest limits

- CPU-only hardware => base <=1.5B. A 1.5B model will NOT have
  House-of-Hiranandani breadth memorized; RAG carries factual load.
- Forgetting is measured, not claimed solved. Replay + low LR + few epochs
  are the mitigation; evals decide promotion.
