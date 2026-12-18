# Phase 1 — Existing Project Audit

Date: 2026-12-18

## Protected version: V4

V4 is a Qwen2.5-0.5B-Instruct LoRA fine-tune for the Parkville voice sales agent.

### V4 artifacts (verified, backed up)

| Artifact | Path | Size | Status |
|---|---|---|---|
| Production GGUF (q8_0) | `parkville-ft/parkville-qwen05b-v4-q8_0.gguf` | 531 MB | Verified: GGUF v3 header OK, loads and generates via llama-cli |
| Master GGUF (f16) | `parkville-ft/parkville-qwen05b-v4-f16.gguf` | 994 MB | Verified: GGUF v3 header OK |
| LoRA adapter + tokenizer | `parkville-ft/parkville-lora-final-v4/` | 45 MB | `base_model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct` |
| Merged HF model | `parkville-ft/parkville-merged-v4/` | 1.9 GB | Regenerable from adapter + base; NOT backed up |
| Duplicate GGUF | `llama.cpp/models/parkville-qwen05b-v4-q8_0.gguf` | 531 MB | Same file as above |

### Backup location

`C:\Users\cpc\Desktop\work\v4-backup\`
- `gguf/` — both v4 GGUFs (verified copies)
- `adapter/` — full adapter dir (adapter_model.safetensors, tokenizer, config)

To restore the merged HF model: `python export_model.py` equivalent merge of
`v4-backup/adapter` onto `Qwen/Qwen2.5-0.5B-Instruct`.

## Other existing assets (NOT obsolete — keep)

- `parkville-pipeline/` — current production KB-first voice agent stack:
  - `kb/facts.json` — 34 verified facts (trilingual)
  - `kb_lookup.py`, `kb_proxy.py` (port 8400), `scrape.py`, `nightly_kb.sh`
  - `agent_dataset_hand.jsonl` (430 rows), `agent_dataset_200.jsonl` (215-row curated subset)
  - `train.py`, `export_model.py`, `verify.py`, `run_all.py`, `build_kb.py`
- `models/Qwen2.5-3B-Instruct.Q4_K_M.gguf` (1.9 GB) — base 3B model already downloaded locally; candidate V5 base for GGUF inference.
- Server-side (`/home/guddy/llama.cpp`): v5/v6 GGUFs, llama.cpp build, running kb_proxy. CPU-only.

## Obsolete artifacts — DELETION MANIFEST (pending confirmation)

Nothing below has been deleted yet. Sizes are approximate.

### parkville-ft/ — superseded GGUFs (~3.2 GB)
- `parkville-qwen05b-f16.gguf` + `parkville-qwen05b-q8_0.gguf` (v1, 1.5 GB)
- `parkville-qwen05b-v2-f16.gguf` + `parkville-qwen05b-v2-q8_0.gguf` (1.5 GB)
- `parkville-qwen05b-v3-f16.gguf` + `parkville-qwen05b-v3-q8_0.gguf` (1.5 GB)
- `parkville-merged-v2/`, `parkville-merged-v3/` (merged HF, regenerable)

### parkville-ft/ — superseded adapters (~135 MB each)
- `parkville-lora/`, `parkville-lora-v2/`, `parkville-lora-v3/`, `parkville-draft-final/`, `parkville-lora-final/` (if exists), `parkville-lora-final-v2/`, `parkville-lora-final-v3/`
- `parkville-merged/`, `parkville-merged-v4/` (1.9 GB — regenerable, confirm before delete)

### llama.cpp/models/ — stale copies (~1.1 GB)
- `parkville-qwen05b-q8_0.gguf` (v1)
- `parkville-qwen05b-v3-q8_0.gguf`
- KEEP `parkville-qwen05b-v4-q8_0.gguf` and `Qwen2.5-3B-Instruct.Q4_K_M.gguf`

### Stray files
- `llama.cpp/nul`, `llama.cpp/parkville-code.bundle.lock`, `work/nul`
- `parkville-pipeline/_sel.json`, `_clean_dataset.py`, `_gen_rows*.py`, `_fix_ro.py`
- `__pycache__/` dirs

## Source coverage note (2026-10-18)

Sitemap audit of houseofhiranandani.com (547 URLs): **no Parkville or
Oragadam pages exist on the corporate site.** Parkville knowledge therefore
rests on curated `kb_runtime/kb/facts.json` (34 facts) +
`kb_runtime/scraped_facts.json`. Additional sources needed for deeper
Parkville coverage (property portals, brochures, RERA filings).

## Known constraint

Local disk C: has ~8.5 GB free after backup. Full-parameter or large-model
HF weights (7B ≈ 15 GB, 3B ≈ 6 GB) will not fit alongside existing artifacts.
V5 large-model training should run on Google Colab GPU per project spec;
this machine can host inference GGUFs and the KB pipeline.
