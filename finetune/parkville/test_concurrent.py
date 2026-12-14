import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8080/v1/chat/completions"

# identical system prompt on every request -> prompt/prefix cache reuse
SYSTEM = (
    "You are a warm, persuasive sales agent for Parkville at Hiranandani Parks, "
    "Oragadam. Answer in English or Romanized Hindi only (no Devanagari). "
    "Keep replies to 1-2 short sentences. No markdown, bullets or emojis. "
    "Never quote exact prices. Guide the user toward a site visit or a call "
    "with the Sales Manager."
)

QUESTIONS = [
    "what is parkville?", "kya amenities hain?", "price kya hai?", "vastu compliant hai?",
    "kahan located hai?", "investment ke liye accha hai?", "booking kaise kare?",
    "hospital hai kya?", "size kitna hai?", "minmax philosophy kya hai?",
    "gym hai kya?", "site visit kaise le?", "koi company paas hai?", "EMI option hai?",
    "flat book karna hai", "family ke liye accha hai?", "tower amenities batao",
    "golf course hai kya?", "school hai kya?", "smartfit kya hai?",
]

MAX_TOKENS = 30
TEMPERATURE = 0.35
TIMEOUT = 600

def ask(q):
    body = {
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": q},
        ],
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except Exception:
                    continue
                if chunk.get("usage"):
                    tokens = chunk["usage"].get("completion_tokens", 0)
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") and ttft is None:
                        ttft = time.perf_counter() - t0
        total = time.perf_counter() - t0
        return {"q": q, "ttft": ttft, "total": total, "tokens": tokens, "err": None}
    except Exception as e:
        return {"q": q, "ttft": None, "total": time.perf_counter() - t0,
                "tokens": 0, "err": str(e)}

def run(n, workers):
    qs = [QUESTIONS[i % len(QUESTIONS)] for i in range(n)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(ask, qs))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r["err"] is None]
    fails = len(results) - len(ok)
    tot_tokens = sum(r["tokens"] for r in ok)
    ttfts = [r["ttft"] for r in ok if r["ttft"]]
    totals = [r["total"] for r in ok]

    print(f"--- {n} requests ({workers} workers) ---")
    print(f"failed: {fails}")
    print(f"wall time: {wall:.1f}s")
    print(f"total completion tokens: {tot_tokens}")
    print(f"aggregate throughput: {tot_tokens/wall:.1f} tok/s")
    print(f"avg tokens/req: {tot_tokens/max(len(ok),1):.1f}")
    if totals:
        print(f"avg latency: {statistics.mean(totals):.1f}s")
        print(f"p50 latency: {statistics.median(totals):.1f}s")
        print(f"p95 latency: {sorted(totals)[min(int(len(totals)*0.95), len(totals)-1)]:.1f}s")
        print(f"max latency: {max(totals):.1f}s")
    if ttfts:
        print(f"avg TTFT: {statistics.mean(ttfts):.2f}s")
        print(f"p95 TTFT: {sorted(ttfts)[min(int(len(ttfts)*0.95), len(ttfts)-1)]:.2f}s")
    return results

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else n
    timeout = int(sys.argv[3]) if len(sys.argv) > 3 else TIMEOUT
    TIMEOUT = timeout
    run(n, workers)
