"""GGUF conversion + quantization for supported architectures.

Qwen2.5 is supported by convert_hf_to_gguf.py in the parent llama.cpp repo.

Usage:
  python -m export.convert_gguf --model models/merged/v5_stable \
      --out models/gguf/v5-f16.gguf --quant q8_0
"""
import argparse
import subprocess
import sys
from pathlib import Path

LLAMA_CPP = Path(__file__).resolve().parent.parent.parent  # llama.cpp root
CONVERTER = LLAMA_CPP / "convert_hf_to_gguf.py"
QUANTIZE = LLAMA_CPP / "build" / "bin" / ("llama-quantize.exe"
                                        if sys.platform == "win32"
                                        else "llama-quantize")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged HF dir")
    ap.add_argument("--out", required=True, help="output gguf path")
    ap.add_argument("--quant", default="q8_0",
                    choices=["f16", "q8_0", "q4_k_m", "q5_k_m"])
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    f16 = out.with_name(out.stem + "-f16.gguf")
    if not f16.exists():
        print(f"[gguf] converting {a.model} -> {f16}", flush=True)
        subprocess.run([sys.executable, str(CONVERTER), a.model,
                        "--outfile", str(f16)], check=True)

    if a.quant == "f16":
        print(f"[gguf] done: {f16}")
        return 0

    if not QUANTIZE.exists():
        print(f"[gguf] llama-quantize not found at {QUANTIZE}; "
              f"f16 written, quantize manually", file=sys.stderr)
        return 0

    print(f"[gguf] quantizing {f16} -> {out} ({a.quant})", flush=True)
    subprocess.run([str(QUANTIZE), str(f16), str(out), a.quant], check=True)
    print(f"[gguf] done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
