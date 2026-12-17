"""Post-training verification: files exist + quick generation sanity check."""
import json
import os
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
DATA = HERE / "parkville_dataset.jsonl"
NAME = os.environ.get("MODEL_NAME", "parkville-voice")
FINAL = HERE / f"{NAME}-final"
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DEV = re.compile(r"[\u0900-\u097F]")

print("STEP 5/6: verify outputs")
ok = True

# 1. dataset file
if DATA.exists():
    n = sum(1 for _ in open(DATA, encoding="utf-8"))
    print(f"  dataset: {DATA.name} exists, {n} rows")
else:
    print("  dataset MISSING"); ok = False

# 2. adapter files
need = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json"]
missing = [f for f in need if not (FINAL / f).exists()]
if missing:
    print(f"  adapter MISSING: {missing}"); ok = False
else:
    print(f"  adapter: {FINAL.name} complete ({', '.join(need)})")

if not ok:
    sys.exit(1)

# 3. quick generation check (3 prompts, one per language mode)
tok = AutoTokenizer.from_pretrained(str(FINAL))
base = AutoModelForCausalLM.from_pretrained(BASE)
model = PeftModel.from_pretrained(base, str(FINAL))
model.eval()

SYSTEM = ("You are a helpful voice sales assistant for the Parkville community at "
          "Hiranandani Parks, Oragadam. Rules: match the caller's language and script - "
          "English callers get English, Roman Hindi callers get Roman Hindi, Devanagari "
          "Hindi callers get pure Devanagari Hindi. Keep replies short and natural, maximum "
          "22 words, easy to understand on a voice call. Never state prices or possession "
          "dates yourself; suggest the Sales Manager or a site visit instead. Never add "
          "unconfirmed project or builder names. End every reply with a clear call to "
          "action to visit the site or connect with the Sales Manager.")

for label, p in [("EN", "What is Parkville?"),
                 ("RO", "2 BHK flat hai kya?"),
                 ("DEVA", "पार्कविल क्या है?")]:
    text = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=60, do_sample=False)
    reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"  [{label}] Q: {p}\n        A: {reply}")
print("verify done")
