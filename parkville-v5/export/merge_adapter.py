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
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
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
