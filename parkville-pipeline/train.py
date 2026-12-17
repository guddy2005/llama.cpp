"""Fresh LoRA training from base Qwen2.5-1.5B-Instruct on parkville_dataset.jsonl.

Outputs to NEW directories (does not touch parkville-ft draft folders):
  parkville-voice-lora    - checkpoint dir
  parkville-voice-final   - adapter + tokenizer
"""
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

HERE = Path(__file__).parent
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DATA = Path(os.environ.get("TRAIN_DATA", HERE / "parkville_dataset.jsonl"))
NAME = os.environ.get("MODEL_NAME", "parkville-voice")
CKPT = HERE / f"{NAME}-lora"
FINAL = HERE / f"{NAME}-final"
MAX_LEN = int(os.environ.get("MAX_LEN", "384"))
EPOCHS = int(os.environ.get("EPOCHS", "6"))
LR = float(os.environ.get("LR", "2e-4"))
BATCH = int(os.environ.get("BATCH_SIZE", "2"))
ACCUM = int(os.environ.get("GRAD_ACCUM", "8"))

tok = AutoTokenizer.from_pretrained(MODEL)

rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]

def make_example(r):
    prompt = tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
    completion = r["messages"][-1]["content"] + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + c_ids)[:MAX_LEN]
    return {"input_ids": ids, "labels": labels}

ds = Dataset.from_list([make_example(r) for r in rows])

model = AutoModelForCausalLM.from_pretrained(MODEL)
model.config.use_cache = False

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=str(CKPT),
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    logging_steps=10,
    save_strategy="no",
    report_to=[],
    bf16=False,
    dataloader_num_workers=0,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)
trainer.train()
model.save_pretrained(str(FINAL))
tok.save_pretrained(str(FINAL))
print(f"saved to {FINAL}")
