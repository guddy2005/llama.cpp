"""CPU LoRA fine-tuning smoke benchmark.

Measures real s/step and peak RAM for a candidate model before
committing to a full training run. Run on the server:

    pip install transformers peft datasets accelerate
    python3.9 parkville-v5/finetune/cpu_bench.py --model Qwen/Qwen2.5-3B-Instruct --steps 20

Saves nothing except a small LoRA adapter in --out dir (optional).
"""
import argparse
import json
import time
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from datasets import Dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", default="/tmp/lora_bench")
    ap.add_argument("--dtype", default="bf16",
                    choices=["bf16", "fp32"],
                    help="bf16 = half memory, works on CPU; fp32 = 2x RAM")
    args = ap.parse_args()

    print(f"model={args.model} steps={args.steps} seq={args.seq_len}")
    print(f"torch={torch.__version__} threads={torch.get_num_threads()}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # synthetic examples shaped like chat training rows
    rows = []
    base_q = "What is Parkville and what configurations are available? " * 4
    base_a = ("Parkville offers 2 BHK SmartFit homes of 1070 sq ft saleable "
              "area starting at 65 lakhs plus taxes. ") * 8
    for i in range(args.steps + 4):
        text = (f"<|im_start|>user\n{base_q}{i}<|im_end|>\n"
                f"<|im_start|>assistant\n{base_a}{i}<|im_end|>\n")
        enc = tok(text, truncation=True, max_length=args.seq_len,
                  padding="max_length", return_tensors="pt")
        rows.append({"input_ids": enc["input_ids"][0].tolist(),
                     "labels": enc["input_ids"][0].tolist(),
                     "attention_mask": enc["attention_mask"][0].tolist()})
    ds = Dataset.from_list(rows)

    t0 = time.time()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype,
        attn_implementation="eager")
    model.config.use_cache = False
    print(f"load_time={time.time()-t0:.1f}s")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "v_proj", "k_proj",
                                      "o_proj", "gate_proj", "up_proj",
                                      "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    model.train()
    model.enable_input_require_grads()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable_params={n_params/1e6:.1f}M")

    def collate(batch):
        return {k: torch.stack([torch.tensor(b[k]) for b in batch])
                for k in batch[0]}

    opt = torch.optim.AdamW([p for p in model.parameters()
                             if p.requires_grad], lr=1e-4)

    peak_mb = 0
    step_times = []
    for i in range(args.steps):
        batch = collate([rows[i % len(rows)]])
        t = time.time()
        out = model(**batch)
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t
        step_times.append(dt)
        try:
            import resource
            peak_mb = max(peak_mb,
                          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        except Exception:
            pass
        if (i + 1) % 5 == 0:
            print(f"step {i+1}/{args.steps} loss={loss.item():.3f} "
                  f"{dt:.1f}s/step peak_rss={peak_mb:.0f}MB", flush=True)

    avg = sum(step_times) / len(step_times)
    print(json.dumps({
        "model": args.model,
        "avg_step_s": round(avg, 2),
        "peak_rss_mb": round(peak_mb),
        "est_3h_steps": int(10800 / avg),
        "est_examples_2ep": int(10800 / avg / 2),
    }))


if __name__ == "__main__":
    main()
