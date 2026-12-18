"""Merge a LoRA adapter into the base model -> HF dir for GGUF conversion.

Usage:
  python -m export.merge_adapter --base Qwen/Qwen2.5-1.5B-Instruct \
      --adapter models/adapters/stable --out models/merged/v5_stable
"""
import argparse
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base)
    import os
    dtype_name = os.environ.get("DTYPE", "fp32")
    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[dtype_name]
    if not torch.cuda.is_available() and dtype == torch.float32:
        print("[merge] WARNING: fp32 on CPU needs ~2x model size RAM; "
              "use DTYPE=fp16 for large models", file=sys.stderr)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype)
    model = PeftModel.from_pretrained(model, a.adapter)
    merged = model.merge_and_unload()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    print(f"merged -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
