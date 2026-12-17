"""Merge the trained LoRA adapter into the base model and export GGUF.

Produces models/parkville-voice-q8_0.gguf in the repo root, ready for
llama-cli / llama-server / speculative decoding.

Usage: python export_model.py [--name parkville-voice] [--quant q8_0]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent
MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ensure_sentencepiece_stub(env):
    """If sentencepiece is not installed, give the converter a stub module.

    The Qwen2 vocab path then raises FileNotFoundError (no tokenizer.model)
    and falls back to tokenizer.json via the gpt2 vocab builder.
    """
    try:
        import sentencepiece  # noqa: F401
        return env
    except ImportError:
        pass
    stub_dir = tempfile.mkdtemp(prefix="sp_stub_")
    (Path(stub_dir) / "sentencepiece.py").write_text(
        "class SentencePieceProcessor:\n    pass\n", encoding="utf-8")
    env = dict(env)
    env["PYTHONPATH"] = stub_dir + os.pathsep + env.get("PYTHONPATH", "")
    print("  sentencepiece missing -> using tokenizer.json fallback stub")
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=os.environ.get("MODEL_NAME", "parkville-voice"),
                    help="output name (adapter dir suffix and gguf filename)")
    ap.add_argument("--quant", default=os.environ.get("QUANT", "q8_0"),
                    help="GGUF quantization")
    args = ap.parse_args()

    adapter = HERE / f"{args.name}-final"
    merged = HERE / f"{args.name}-merged"
    gguf = REPO / "models" / f"{args.name}-{args.quant}.gguf"

    if not (adapter / "adapter_model.safetensors").exists():
        print(f"FAILED: adapter not found at {adapter} - run train.py first")
        return 1

    print(f"STEP 5/5: export model -> {gguf}")

    # 1) merge LoRA into base (re-merge if adapter is newer than merged dir)
    adapter_marker = adapter / "adapter_model.safetensors"
    merged_marker = merged / "model.safetensors"
    stale = (not merged_marker.exists()
             or adapter_marker.stat().st_mtime > merged_marker.stat().st_mtime)
    if not stale:
        print(f"  merged model already exists: {merged}")
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"  merging {adapter.name} into {MODEL}")
        base = AutoModelForCausalLM.from_pretrained(MODEL)
        model = PeftModel.from_pretrained(base, str(adapter))
        model = model.merge_and_unload()
        model.save_pretrained(str(merged))
        AutoTokenizer.from_pretrained(str(adapter)).save_pretrained(str(merged))
        print(f"  merged -> {merged}")

    # 2) convert to GGUF
    gguf.parent.mkdir(exist_ok=True)
    env = ensure_sentencepiece_stub(os.environ.copy())
    cmd = [
        sys.executable, str(REPO / "convert_hf_to_gguf.py"), str(merged),
        "--outfile", str(gguf), "--outtype", args.quant,
    ]
    print(f"  converting -> {gguf}")
    r = subprocess.run(cmd, cwd=REPO, env=env)
    if r.returncode != 0:
        print(f"FAILED: gguf conversion (exit {r.returncode})")
        return r.returncode

    size_mb = gguf.stat().st_size / 1e6
    print(f"  GGUF written: {gguf} ({size_mb:.0f} MB)")
    print("\nTest with:")
    print(f"  ./build/bin/llama-cli -m {gguf.relative_to(REPO)} \\")
    print('    -sys "You are a helpful voice sales assistant for Parkville at '
          'Hiranandani Parks, Oragadam."')
    return 0


if __name__ == "__main__":
    sys.exit(main())
