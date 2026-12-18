"""V5 incremental LoRA/QLoRA trainer.

- Loads base model fresh each run (no full FT state carried over).
- Optionally loads parent adapter for sequential adaptation.
- QLoRA (4-bit) auto-enabled only when CUDA is available; CPU runs use
  fp32 LoRA.
- Saves adapter to models/adapters/candidates/<VERSION>/ and registers
  lineage via AdapterManager.

Env overrides (same style as parkville-pipeline/train.py):
  BASE_MODEL, TRAIN_DATA, VERSION, PARENT_ADAPTER, EPOCHS, LR,
  MAX_LEN, BATCH_SIZE, GRAD_ACCUM, LORA_R, OUTPUT_DIR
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
DATA = os.environ.get("TRAIN_DATA", "data/train/v5_mixed.jsonl")
VERSION = os.environ.get("VERSION", "V5.0")
PARENT = os.environ.get("PARENT_ADAPTER", "")
EPOCHS = float(os.environ.get("EPOCHS", CFG["training"]["epochs"]))
LR = float(os.environ.get("LR", CFG["training"]["learning_rate"]))
MAX_LEN = int(os.environ.get("MAX_LEN", CFG["training"]["max_len"]))
BS = int(os.environ.get("BATCH_SIZE", CFG["training"]["batch_size"]))
ACCUM = int(os.environ.get("GRAD_ACCUM", CFG["training"]["grad_accum"]))
LORA_R = int(os.environ.get("LORA_R", CFG["lora"]["r"]))
DTYPE = os.environ.get("DTYPE", "fp32")  # fp32 | fp16 | bf16
OUT = Path(os.environ.get("OUTPUT_DIR",
                          f"models/adapters/candidates/{VERSION.lower()}"))
CKPT = Path(os.environ.get("CKPT_DIR", f"models/checkpoints/{VERSION.lower()}"))

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)


def load_rows(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    import torch
    use_cuda = torch.cuda.is_available()
    print(f"[v5] base={BASE} data={DATA} version={VERSION} cuda={use_cuda}",
          flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype_map = {"fp32": torch.float32, "fp16": torch.float16,
                 "bf16": torch.bfloat16}
    dtype = dtype_map.get(DTYPE, torch.float32)
    if not use_cuda and dtype != torch.float32:
        print(f"[v5] WARNING: {DTYPE} on CPU - ops may be slow/unsupported",
              flush=True)
    model_kwargs = {"torch_dtype": dtype}
    if use_cuda and CFG["quantization"]["load_in_4bit"]:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=CFG["quantization"]["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=torch.bfloat16)

    rows = load_rows(DATA)
    print(f"[v5] {len(rows)} training rows", flush=True)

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

    if PARENT:
        print(f"[v5] loading parent adapter: {PARENT}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(BASE, **model_kwargs)
        model = PeftModel.from_pretrained(model, PARENT, is_trainable=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE, **model_kwargs)
        lcfg = LoraConfig(
            r=LORA_R,
            lora_alpha=CFG["lora"]["alpha"],
            lora_dropout=CFG["lora"]["dropout"],
            target_modules=CFG["lora"]["target_modules"],
            task_type=CFG["lora"]["task_type"],
        )
        model = get_peft_model(model, lcfg)

    model.config.use_cache = False
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception:
            pass

    targs = TrainingArguments(
        output_dir=str(CKPT),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BS,
        gradient_accumulation_steps=ACCUM,
        learning_rate=LR,
        lr_scheduler_type=CFG["training"]["lr_scheduler"],
        warmup_ratio=CFG["training"]["warmup_ratio"],
        logging_steps=CFG["training"]["logging_steps"],
        save_strategy="no",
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
    trainer.train()

    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)

    # register lineage
    from continual_learning.adapter_manager import AdapterManager
    mgr = AdapterManager("models/adapters")
    parent_ver = ""
    if PARENT:
        for m in reversed(mgr.manifests):
            if PARENT in m.get("adapter", ""):
                parent_ver = m["version"]
                break
    entry = mgr.register_candidate(
        version=VERSION,
        adapter_dir=str(OUT),
        base_model=BASE,
        parent=parent_ver or os.environ.get("PARENT_VERSION", ""),
        dataset_manifest=DATA,
        config={"epochs": EPOCHS, "lr": LR, "max_len": MAX_LEN,
                "lora_r": LORA_R, "replay": os.environ.get("REPLAY_SAMPLES", "")},
        replay_samples=int(os.environ.get("REPLAY_SAMPLES", "0") or 0),
    )
    print(f"[v5] candidate registered: {entry['version']} -> {OUT}", flush=True)
    print(f"[v5] NEXT: python -m evaluation.evaluate --candidate {VERSION}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
