# Phase 2 — Base Model Comparison for V5

Date: 2026-10-18 (hardware audit 2026-10-18)

## Hardware reality (verified on this machine)

- OS: Windows, no NVIDIA GPU (`torch.cuda.is_available() == False`)
- RAM: sufficient for <=3B inference; training is CPU-only
- Disk: ~22 GB free after cleanup
- Server (`guddy@192.168.47.196`): CPU-only Linux, llama.cpp built

Implication: full fine-tuning or QLoRA of >=3B on CPU is not practical
(estimated days per run, bitsandbytes unsupported on Windows CPU).
LoRA on CPU works for <=1.5B (proven: v4/v6 runs).

## Candidates

| Model | Params | Hindi/Hinglish | Context | License | Local CPU train | Local CPU infer (GGUF) | Colab T4 train |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.5B | decent | 32k | Apache 2.0 | yes (~20 min) | fast (~20 t/s) | yes |
| Qwen2.5-1.5B-Instruct | 1.5B | good | 32k | Apache 2.0 | yes (~1-2 h small data) | ok (~8-10 t/s q4) | yes |
| Qwen2.5-3B-Instruct | 3B | very good | 32k | Apache 2.0 | impractical | slow (~3-5 t/s q4) | yes (QLoRA tight but ok) |
| Qwen2.5-7B-Instruct | 7B | excellent | 32k | Apache 2.0 | no | very slow | yes (QLoRA, ~15 GB VRAM) |
| Gemma-2-9B-it | 9B | good multilingual, weaker Hindi than Qwen | 8k | Gemma license (commercial ok w/ terms) | no | very slow | tight on T4 |
| Sarvam-1 / Indic models | varies | best Hindi, weak English mix | varies | varies | no | GGUF support limited | varies |
| Llama-3.1-8B | 8B | weaker Hindi/Hinglish | 128k | Llama community license | no | very slow | yes |

## Recommendation

1. **If staying local-only (no GPU anywhere):** Qwen2.5-1.5B-Instruct LoRA.
   3x params vs current 0.5B, proven trainable on this pipeline, GGUF
   q4_K_M ~1 GB, usable CPU inference. Expect modest gains; the KB-first
   architecture remains the real fix for factual accuracy.
2. **If Colab GPU is acceptable for training runs:** Qwen2.5-3B-Instruct QLoRA.
   Q4_K_M GGUF already downloaded locally for inference testing.
   7B only if L4/A100 available.
3. Qwen beats Gemma/Llama for Hindi+Hinglish per community benchmarks;
   Sarvam is Hindi-strong but lacks the conversational/mixed-language
   breadth and llama.cpp GGUF maturity needed here.

## Decision needed

- Local-only => V5 base = Qwen2.5-1.5B-Instruct (LoRA, fp32/bf16 on CPU).
- Colab allowed => V5 base = Qwen2.5-3B-Instruct (QLoRA).
