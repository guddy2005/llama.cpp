"""Latency profiler for the Parkville sales agent.

Measures per-request:
  - request/processing time
  - prompt token count, prompt eval time
  - generation time, generated token count, tok/s
  - retrieval latency (optional, --rag)
  - time to first token (streaming probe)
  - end-to-end total

Usage:
  python -m evaluation.latency_profiler --url http://127.0.0.1:8472 \
      --out reports/latency_qwen3.json [--rag] [--prompts N]
"""

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "eval" / "model_benchmark_prompts.jsonl"


def post(url, path, body, timeout=600, stream=False):
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    if stream:
        ttft = None
        tokens = 0
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except Exception:
                    continue
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    tokens += 1
        return {"ttft_s": ttft, "stream_tokens": tokens,
                "total_s": time.time() - t0}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return {"response": data, "total_s": time.time() - t0}


def get_model_id(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return "local"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8472")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prompts", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--rag", action="store_true", help="include retrieval latency")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(PROMPTS, encoding="utf-8")]
    # mix of en/hi/ro, short and long prompts
    pick = rows[: args.prompts]
    model_id = get_model_id(args.url)
    print("model:", model_id, "| prompts:", len(pick))

    retriever = None
    if args.rag:
        sys.path.insert(0, str(ROOT))
        from knowledge.hybrid_retriever import HybridRetriever
        retriever = HybridRetriever()
        retriever.ensure()

    results = []
    for row in pick:
        messages = ([{"role": "system", "content": "You are a helpful multilingual real-estate sales assistant for House of Hiranandani."}]
                    + row.get("context", [])
                    + [{"role": "user", "content": row["prompt"]}])

        ret_ms = None
        if retriever is not None:
            t = time.time()
            retriever.search(row["prompt"], k=5, parkville=True)
            ret_ms = round((time.time() - t) * 1000, 1)

        # non-streaming call -> server returns timings
        res = post(args.url, "/v1/chat/completions", {
            "model": model_id, "messages": messages,
            "max_tokens": args.max_tokens, "temperature": 0.3, "stream": False})
        timings = res["response"].get("timings", {})
        usage = res["response"].get("usage", {})

        # TTFT probe on first prompt only per language to save time
        ttft = None
        if row["id"] in ("en_greet", "hi_greet", "ro_greet"):
            s = post(args.url, "/v1/chat/completions", {
                "model": model_id, "messages": messages,
                "max_tokens": 60, "temperature": 0.3, "stream": True}, stream=True)
            ttft = round(s["ttft_s"], 2) if s["ttft_s"] else None

        entry = {
            "id": row["id"], "lang": row["lang"],
            "retrieval_ms": ret_ms,
            "total_s": round(res["total_s"], 2),
            "prompt_tokens": timings.get("prompt_n") or usage.get("prompt_tokens"),
            "prompt_eval_s": round((timings.get("prompt_ms") or 0) / 1000, 2),
            "gen_tokens": timings.get("predicted_n") or usage.get("completion_tokens"),
            "gen_s": round((timings.get("predicted_ms") or 0) / 1000, 2),
            "tok_per_s": timings.get("predicted_per_second"),
            "ttft_s": ttft,
        }
        entry["e2e_s"] = round(entry["total_s"] + (ret_ms or 0) / 1000, 2)
        results.append(entry)
        print(json.dumps(entry))

    def agg(key):
        vals = [r[key] for r in results if r.get(key) is not None]
        if not vals:
            return None
        vals = sorted(vals)
        return {"avg": round(statistics.mean(vals), 2),
                "p50": round(vals[len(vals) // 2], 2),
                "p95": round(vals[int(0.95 * len(vals)) - 1], 2),
                "min": round(vals[0], 2), "max": round(vals[-1], 2)}

    summary = {
        "model_id": model_id,
        "prompts": len(results),
        "max_tokens": args.max_tokens,
        "e2e_s": agg("e2e_s"),
        "total_s": agg("total_s"),
        "prompt_eval_s": agg("prompt_eval_s"),
        "gen_s": agg("gen_s"),
        "tok_per_s_avg": round(statistics.mean(
            [r["tok_per_s"] for r in results if r.get("tok_per_s")]), 1),
        "ttft_s": agg("ttft_s"),
        "retrieval_ms": agg("retrieval_ms"),
        "prompt_tokens_avg": round(statistics.mean(
            [r["prompt_tokens"] for r in results if r.get("prompt_tokens")]), 0),
        "gen_tokens_avg": round(statistics.mean(
            [r["gen_tokens"] for r in results if r.get("gen_tokens")]), 0),
    }
    out = Path(args.out) if args.out else ROOT / "reports" / "latency_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    sys.exit(main())
