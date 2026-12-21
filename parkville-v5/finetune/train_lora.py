#!/usr/bin/env python3
"""CPU LoRA fine-tuning for House of Hiranandani sales agent.

Design goals for a ~90 min window on 8-core Xeon:
- FP32 (no BF16 support on this CPU)
- batch_size=1, gradient accumulation, gradient checkpointing
- Hard time budget: stops cleanly and saves adapter before deadline
- Checkpoints every N steps so a crash loses at most N steps

Usage:
  python3.9 finetune/train_lora.py \
      --model Qwen/Qwen2.5-3B-Instruct \
      --data data/foundation \
      --out finetune/adapters/foundation_v1 \
      --max-minutes 80 --epochs 2
"""
import argparse
import json
import os
import random
import time

import torch
from torch.utils.data import Dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True,
                   help="dir containing foundation_v1.jsonl etc, or a "
                        "single .jsonl path")
    p.add_argument("--out", required=True)
    p.add_argument("--max-minutes", type=float, default=80.0,
                   help="hard stop: save adapter and exit")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--seq-len", type=int, default=768)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--smoke", type=int, default=0,
                   help="only use N train rows (speed test)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bf16",
                   choices=["bf16", "fp32"],
                   help="bf16 halves RAM on CPU; fp32 needs ~2x")
    return p.parse_args()


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ChatDataset(Dataset):
    """Tokenize chat messages with the model's own chat template."""

    def __init__(self, rows, tokenizer, max_len):
        self.items = []
        for r in rows:
            msgs = r["messages"]
            try:
                text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                # fallback: plain concat
                text = "\n".join(f"{m['role']}: {m['content']}"
                                 for m in msgs)
            ids = tokenizer(text, truncation=True,
                            max_length=max_len,
                            add_special_tokens=False)["input_ids"]
            if len(ids) < 8:
                continue
            self.items.append(ids)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids = self.items[i]
        # causal LM: labels = input_ids, ignore padding via collator
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        ids = b["input_ids"]
        pad = maxlen - len(ids)
        input_ids.append(torch.cat([ids, torch.full((pad,), pad_id)]))
        labels.append(torch.cat([ids, torch.full((pad,), -100)]))
        attn.append(torch.cat([torch.ones(len(ids), dtype=torch.long),
                               torch.zeros(pad, dtype=torch.long)]))
    return {"input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attn)}


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)

    t0 = time.time()
    deadline = t0 + args.max_minutes * 60

    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              Trainer, TrainingArguments,
                              get_cosine_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model

    # ---- data ----
    if os.path.isdir(args.data):
        train_path = os.path.join(args.data, "foundation_v1.jsonl")
    else:
        train_path = args.data
    train_rows = load_jsonl(train_path)
    if args.smoke:
        train_rows = train_rows[:args.smoke]
    print(f"train rows: {len(train_rows)}", flush=True)

    # ---- model ----
    print(f"loading {args.model} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = ChatDataset(train_rows, tok, args.seq_len)
    print(f"tokenized examples: {len(ds)}", flush=True)

    # ---- training ----
    steps_per_epoch = (len(ds) + args.grad_accum * args.batch_size - 1) \
        // (args.grad_accum * args.batch_size)
    total_steps = int(steps_per_epoch * args.epochs)
    warmup = max(10, total_steps // 20)

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=(args.dtype == "bf16"), fp16=False,
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
        # resume-safe: keeps latest checkpoint
        save_strategy="steps",
    )

    class TimeBudgetCallback(__import__("transformers").TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() > deadline:
                print(f"\n[TIME BUDGET] {args.max_minutes}min reached at "
                      f"step {state.global_step} - stopping", flush=True)
                control.should_training_stop = True
            return control

    trainer = Trainer(
        model=model, args=targs, train_dataset=ds,
        data_collator=lambda b: collate(b, tok.pad_token_id),
        callbacks=[TimeBudgetCallback()])

    est_min = total_steps * 4 / 60  # rough 4s/step guess, refined live
    print(f"planned steps: {total_steps} (~{est_min:.0f}min at 4s/step), "
          f"budget {args.max_minutes}min", flush=True)

    trainer.train()

    # ---- save adapter ----
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_meta.json"), "w") as f:
        json.dump({"model": args.model, "rows": len(train_rows),
                   "epochs": args.epochs, "seq_len": args.seq_len,
                   "lr": args.lr, "lora_r": args.lora_r,
                   "train_seconds": round(time.time() - t0, 1),
                   "global_step": trainer.state.global_step}, f, indent=2)
    print(f"\nDONE in {(time.time()-t0)/60:.1f}min -> {args.out}",
          flush=True)


if __name__ == "__main__":
    main()
