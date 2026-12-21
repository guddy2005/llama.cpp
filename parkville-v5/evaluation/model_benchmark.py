"""Benchmark a GGUF model via llama-server OpenAI-compatible endpoint.

Usage:
    python -m evaluation.model_benchmark --url http://127.0.0.1:8080 \
        --model-name qwen3-4b --out reports/bench_qwen3-4b.json

Reads data/eval/model_benchmark_prompts.jsonl, sends each prompt (with optional
conversation context), records latency and response text, then auto-scores:
  - language match (script detection for hi, ASCII for en/ro)
  - keyword presence
  - JSON validity for toolcall category
"""

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "eval" / "model_benchmark_prompts.jsonl"

DEV_RE = re.compile(r"[ऀ-ॿ]")


def detect_lang(text):
    if DEV_RE.search(text):
        return "hi"
    # crude latin ratio; ro/en both latin - distinguish by Devanagari absence
    # and Hinglish markers vs English function words
    lower = text.lower()
    hing = len(re.findall(r"\b(hai|hain|ka|ki|ke|kya|mera|tumhara|acha|nahi|batao|karna|chahta|wala)\b", lower))
    eng = len(re.findall(r"\b(the|is|are|and|you|your|can|will|what|how|for)\b", lower))
    if hing > eng:
        return "ro"
    return "en"


def lang_ok(resp, expect):
    got = detect_lang(resp)
    if expect == "hi":
        return "hi" if DEV_RE.search(resp) else False
    if expect == "en":
        return got == "en" and not DEV_RE.search(resp)
    if expect == "ro":
        return got == "ro" and not DEV_RE.search(resp)
    return True


def get_model_id(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as r:
            data = json.loads(r.read())
        return data["data"][0]["id"]
    except Exception:
        return "local"


def chat(url, messages, model="local", max_tokens=220, temperature=0.3, timeout=300):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    return data["choices"][0]["message"]["content"], dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=220)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(PROMPTS, encoding="utf-8")]
    model_id = get_model_id(args.url)
    print("model id:", model_id)
    results = []
    lat = []
    for row in rows:
        messages = ([{"role": "system", "content": "You are a helpful multilingual real-estate sales assistant for House of Hiranandani."}]
                    + row.get("context", [])
                    + [{"role": "user", "content": row["prompt"]}])
        try:
            resp, dt = chat(args.url, messages, model=model_id, max_tokens=args.max_tokens)
        except Exception as e:
            resp, dt = f"__ERROR__ {e}", 0.0
        lat.append(dt)
        checks = {
            "lang_ok": lang_ok(resp, row.get("expect_lang", "en")),
            "keywords": all(k.lower() in resp.lower() for k in row.get("keywords", [])),
            "no_dev_for_nonhi": not (row.get("expect_lang") != "hi" and DEV_RE.search(resp)),
        }
        if row["category"] == "toolcall":
            try:
                json.loads(resp.strip().strip("`").removeprefix("json").strip())
                checks["json_valid"] = True
            except Exception:
                checks["json_valid"] = False
        results.append({
            "id": row["id"], "category": row["category"], "lang": row["lang"],
            "prompt": row["prompt"], "response": resp, "latency_s": round(dt, 2),
            "checks": checks,
        })
        print(f"[{row['id']:>16}] {dt:5.1f}s lang={checks['lang_ok']} kw={checks['keywords']} :: {resp[:80]!r}")

    n = len(results)
    summary = {
        "model": args.model_name,
        "total": n,
        "lang_accuracy": round(sum(1 for r in results if r["checks"]["lang_ok"]) / n, 3),
        "keyword_hit_rate": round(sum(1 for r in results if r["checks"]["keywords"]) / n, 3),
        "dev_leak_rate": round(sum(1 for r in results if not r["checks"]["no_dev_for_nonhi"]) / n, 3),
        "latency_avg_s": round(statistics.mean(lat), 2),
        "latency_p95_s": round(sorted(lat)[int(0.95 * n) - 1], 2),
        "errors": sum(1 for r in results if r["response"].startswith("__ERROR__")),
    }
    out = Path(args.out) if args.out else ROOT / "reports" / f"bench_{args.model_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    sys.exit(main())
