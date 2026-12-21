#!/usr/bin/env python3
"""Quick eval: base model vs LoRA adapter on test_v1.jsonl.

Generates answers for N test prompts with and without the adapter
and prints them side by side for manual scoring. CPU inference only.

Usage:
  python3.9 finetune/eval_adapter.py \
      --model Qwen/Qwen2.5-1.5B-Instruct \
      --adapter finetune/adapters/foundation_v1 \
      --data data/foundation/test_v1.jsonl --n 12
"""
import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=180)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    # pick diverse rows: prefer multi-turn + single, spread across file
    rows = rows[::max(1, len(rows) // args.n)][:args.n]

    prompts = []
    questions = []
    for r in rows:
        msgs = r["messages"]
        hist = msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs
        try:
            p = tok.apply_chat_template(hist, tokenize=False,
                                        add_generation_prompt=True)
        except Exception:
            p = "\n".join(f"{m['role']}: {m['content']}" for m in hist)
        gold = msgs[-1]["content"] if msgs[-1]["role"] == "assistant" else ""
        prompts.append((p, gold))
        questions.append(next((m["content"] for m in reversed(msgs)
                               if m["role"] == "user"), ""))

    def load(with_adapter):
        m = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16)
        m.config.use_cache = True
        if with_adapter and args.adapter:
            m = PeftModel.from_pretrained(m, args.adapter)
        m.eval()
        return m

    results = {}
    for tag, use_ad in (("BASE", False), ("ADAPTER", True)):
        if use_ad and not args.adapter:
            continue
        model = load(use_ad)
        outs = []
        with torch.no_grad():
            for p, _ in prompts:
                ids = tok(p, return_tensors="pt",
                          truncation=True, max_length=1024)["input_ids"]
                gen = model.generate(
                    ids, max_new_tokens=args.max_new, do_sample=False,
                    pad_token_id=tok.pad_token_id)
                outs.append(tok.decode(gen[0][ids.shape[1]:],
                                        skip_special_tokens=True).strip())
        results[tag] = outs
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    for i, (p, gold) in enumerate(prompts):
        print("=" * 70)
        print("Q:", questions[i][:200])
        print("GOLD:", gold[:200])
        for tag in results:
            print(f"{tag}:", results[tag][i][:300])
        print()


if __name__ == "__main__":
    main()
