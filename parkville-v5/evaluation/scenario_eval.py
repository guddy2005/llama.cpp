"""Scenario regression eval for the Parkville agent endpoint.

Runs the 13 sales scenarios in English, Hindi(Devanagari) and
Hinglish(Roman) and checks per response:
  - exactly one response body (no numbered candidate lists)
  - no internal markers / retrieval dumps
  - language match (devanagari question -> devanagari answer, etc.)
  - latency stats (p50/p95/avg)

Usage:
    python3.9 evaluation/scenario_eval.py --url http://127.0.0.1:8474
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.request

SCENARIOS = [
    "What flat configurations (1, 2 or 3 BHK) are available and their "
    "starting prices?",
    "When is the expected possession date and is it under construction?",
    "What is the exact location and distance from railway station?",
    "What payment plans and which banks approve home loans?",
    "Can you send me the brochure on WhatsApp?",
    "What is the RERA registration number?",
    "What additional charges like GST and stamp duty apply?",
    "What offers are running and what is the booking amount?",
    "What are the maintenance and security charges?",
    "Which floors are available and what are the views?",
    "Is there a sample flat and do you provide pickup and drop?",
    "Is the flat furnished and what fittings are included?",
    "What is the cancellation and refund policy?",
]

# hindi + hinglish variants of a representative subset (full matrix
# would be 39 calls; keep runtime sane on CPU)
HI_VARIANTS = {
    0: "पार्कविल में कौन-कौन से फ्लैट्स (1, 2 या 3 BHK) उपलब्ध हैं और "
       "उनकी शुरुआती कीमत क्या है?",
    4: "क्या आप WhatsApp पर ब्रोशर भेज सकते हैं?",
    10: "क्या सैंपल फ्लैट है और पिकअप-ड्रॉप सुविधा है?",
}
RO_VARIANTS = {
    0: "Parkville mein kaunse BHK flats available hain aur starting "
       "price kya hai?",
    4: "kya aap whatsapp pe brochure bhej sakte ho?",
    10: "kya sample flat hai aur pickup drop facility hai?",
}

LEAK_MARKERS = ("[Parkville fact", "Parkville fact:", "VERIFIED CONTEXT",
                "CONVERSATION SO FAR", "intent", "tier", "confidence",
                "subquestions", "(Note:")
NUMBERED_RE = re.compile(r"^\s*\d+\.\s+\S", re.M)
DEV_RE = re.compile(r"[ऀ-ॿ]")
RO_RE = re.compile(
    r"\b(hai|hain|kya|ka|ki|ke|mein|se|par|batao|chahiye|nahi|wala|"
    r"liye|aur|milega|raha|tha|thi|accha|theek|sakta|sakti)\b", re.I)


def chat(url, q):
    body = json.dumps({"message": q}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read().decode())
    return out, round((time.time() - t0) * 1000)


def check_lang(resp, variant):
    if variant == "en":
        return "ok" if not DEV_RE.search(resp) else "devanagari-in-en"
    if variant == "hi":
        return "ok" if DEV_RE.search(resp) else "no-devanagari"
    # hinglish: must not be pure devanagari; ideally has roman hindi
    if DEV_RE.search(resp):
        return "devanagari-in-ro"
    return "ok" if RO_RE.search(resp) or len(resp.split()) <= 8 \
        else "maybe-english"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8474")
    args = ap.parse_args()

    rows = []
    for i, en_q in enumerate(SCENARIOS):
        for variant, q in (("en", en_q),
                           ("hi", HI_VARIANTS.get(i)),
                           ("ro", RO_VARIANTS.get(i))):
            if q is None:
                continue
            try:
                r, wall = chat(args.url, q)
            except Exception as e:
                rows.append({"q": q[:40], "variant": variant,
                             "error": str(e)})
                continue
            resp = r.get("response", "")
            issues = []
            if NUMBERED_RE.search(resp):
                issues.append("numbered-list")
            if any(m.lower() in resp.lower() for m in LEAK_MARKERS):
                issues.append("leak-marker")
            # duplicate sentence check
            sents = [s.strip() for s in re.split(r"[.!?]\s+", resp) if s]
            if len(sents) != len(set(s.lower() for s in sents)):
                issues.append("duplicate-sentence")
            lang_st = check_lang(resp, variant)
            if lang_st != "ok":
                issues.append(f"lang:{lang_st}")
            rows.append({"q": q[:45], "variant": variant,
                         "tier": r.get("tier"), "ms": r.get("latency_ms"),
                         "wall": wall, "issues": issues,
                         "resp": resp[:160]})
            print(f"[{variant}] {q[:45]!r:50} -> "
                  f"{r.get('tier','?'):8} {r.get('latency_ms','?')}ms "
                  f"{'ISSUES:' + ','.join(issues) if issues else 'ok'}")

    lat = [x["wall"] for x in rows if "wall" in x]
    if lat:
        lat.sort()
        print(f"\nlatency ms: p50={lat[len(lat)//2]} "
              f"p95={lat[int(len(lat)*0.95)-1] if len(lat)>1 else lat[-1]} "
              f"avg={round(statistics.mean(lat))} max={lat[-1]}")
    bad = [x for x in rows if x.get("issues") or x.get("error")]
    print(f"\n{len(rows)} runs, {len(bad)} with issues")
    for b in bad[:10]:
        print(" -", b.get("q"), b.get("issues") or b.get("error"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
