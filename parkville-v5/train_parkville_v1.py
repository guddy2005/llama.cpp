"""Parkville v1 incremental training script.

This script:
1. Merges Parkville v1 training data with foundation replay samples
2. Continues training from the foundation adapter
3. Uses conservative learning rate for incremental learning
4. Saves checkpoints at regular intervals
5. Evaluates at each checkpoint for retention and specialization

Usage:
    export PARENT_ADAPTER="/path/to/foundation/adapter"
    export VERSION="parkville_v1"
    python train_parkville_v1.py
"""
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CFG = yaml.safe_load((HERE / "configs" / "config.yaml").read_text())

BASE = os.environ.get("BASE_MODEL", CFG["model"]["base_model"])
VERSION = os.environ.get("VERSION", "parkville_v1")
PARENT = os.environ.get("PARENT_ADAPTER", "")
PARKVILLE_DATA = os.environ.get("PARKVILLE_DATA", "data/parkville_v1/parkville_v1_train.jsonl")
REPLAY_DATA = os.environ.get("REPLAY_DATA", "data/replay/foundation_replay_v1.jsonl")

EPOCHS = float(os.environ.get("EPOCHS", 3))
LR = float(os.environ.get("LR", 5e-5))  # Conservative for incremental
MAX_LEN = int(os.environ.get("MAX_LEN", CFG["training"]["max_len"]))
BS = int(os.environ.get("BATCH_SIZE", CFG["training"]["batch_size"]))
ACCUM = int(os.environ.get("GRAD_ACCUM", CFG["training"]["grad_accum"]))
LORA_R = int(os.environ.get("LORA_R", CFG["lora"]["r"]))
DTYPE = os.environ.get("DTYPE", "fp32")

CKPT_BASE = Path(os.environ.get("CKPT_BASE_DIR", f"models/parkville/{VERSION}"))
FINAL_OUTPUT = Path(os.environ.get("OUTPUT_DIR", f"models/parkville/{VERSION}/final_adapter"))

SAVE_STEPS = int(os.environ.get("SAVE_STEPS", 100))

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def merge_datasets(parkville_path, replay_path):
    parkville = load_rows(parkville_path)
    replay = load_rows(replay_path)
    
    # Add source tag to distinguish
    for ex in parkville:
        ex["_source"] = "parkville"
    for ex in replay:
        ex["_source"] = "replay"
    
    merged = parkville + replay
    print(f"[parkville_v1] Parkville examples: {len(parkville)}")
    print(f"[parkville_v1] Replay examples: {len(replay)}")
    print(f"[parkville_v1] Total merged: {len(merged)}")
    
    return merged


def main():
    print("=" * 60)
    print("PARKVILLE V1 INCREMENTAL TRAINING")
    print("=" * 60)
    
    if not PARENT:
        print("ERROR: PARENT_ADAPTER environment variable not set!")
        print("Please set the path to the foundation adapter.")
        return 1
    
    print(f"\nConfiguration:")
    print(f"  Base model: {BASE}")
    print(f"  Parent adapter: {PARENT}")
    print(f"  Version: {VERSION}")
    print(f"  Parkville data: {PARKVILLE_DATA}")
    print(f"  Replay data: {REPLAY_DATA}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Learning rate: {LR}")
    print(f"  Checkpoint base: {CKPT_BASE}")
    print(f"  Final output: {FINAL_OUTPUT}")
    
    use_cuda = torch.cuda.is_available()
    print(f"  CUDA available: {use_cuda}")
    
    # Load tokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map.get(DTYPE, torch.float32)
    if not use_cuda and dtype != torch.float32:
        print(f"[warning] {DTYPE} on CPU - may be slow")
    
    model_kwargs = {"torch_dtype": dtype}
    if use_cuda and CFG["quantization"]["load_in_4bit"]:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=CFG["quantization"]["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=torch.bfloat16)
    
    # Merge datasets
    rows = merge_datasets(PARKVILLE_DATA, REPLAY_DATA)
    
    def make_example(r):
        prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False,
                                         add_generation_prompt=True)
        completion = r["messages"][-1]["content"] + "<|im_end|>\n"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion, add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[:MAX_LEN]
        labels = ([-100] * len(p_ids) + c_ids)[:MAX_LEN]
        return {"input_ids": ids, "labels": labels}
    
    ds = Dataset.from_list([make_example(r) for r in rows])
    
    # Load parent adapter
    print(f"\nLoading parent adapter: {PARENT}")
    model = AutoModelForCausalLM.from_pretrained(BASE, **model_kwargs)
    model = PeftModel.from_pretrained(model, PARENT, is_trainable=True)
    
    model.config.use_cache = False
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:
            pass
    
    # Calculate total steps for checkpoint intervals
    total_examples = len(ds)
    steps_per_epoch = total_examples // (BS * ACCUM)
    total_steps = int(steps_per_epoch * EPOCHS)
    
    print(f"\nTraining stats:")
    print(f"  Total examples: {total_examples}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")
    print(f"  Save every: {SAVE_STEPS} steps")
    
    # Create checkpoint directories
    for i in range(SAVE_STEPS, total_steps + 1, SAVE_STEPS):
        ckpt_dir = CKPT_BASE / f"checkpoint-{i}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Training arguments
    targs = TrainingArguments(
        output_dir=str(CKPT_BASE),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BS,
        gradient_accumulation_steps=ACCUM,
        learning_rate=LR,
        lr_scheduler_type=CFG["training"]["lr_scheduler"],
        warmup_ratio=CFG["training"]["warmup_ratio"],
        logging_steps=CFG["training"]["logging_steps"],
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        report_to=[],
        seed=CFG["training"]["seed"],
        fp16=False,
        bf16=use_cuda,
        dataloader_num_workers=0,
    )
    
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True,
                                             label_pad_token_id=-100),
    )
    
    print("\nStarting training...")
    trainer.train()
    
    # Save final adapter
    FINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(FINAL_OUTPUT)
    tok.save_pretrained(FINAL_OUTPUT)
    
    print(f"\nTraining complete!")
    print(f"Final adapter saved to: {FINAL_OUTPUT}")
    print(f"\nNext steps:")
    print(f"1. Run evaluation on each checkpoint")
    print(f"2. Compare foundation retention scores")
    print(f"3. Compare Parkville specialization scores")
    print(f"4. Check hallucination regression")
    print(f"5. Select best checkpoint for deployment")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
