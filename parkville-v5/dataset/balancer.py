"""Language balancer: produce a mixed JSONL with target language ratios.

Usage:
    python -m dataset.balancer --input data/validated/v5.jsonl \
        --output data/train/v5_mixed.jsonl --ratios en=0.4,hi-dev=0.4,hi-ro=0.2
"""
import argparse
import json
import random
from collections import defaultdict


def parse_ratios(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def balance(in_path: str, out_path: str, ratios: dict, seed: int = 42):
    rng = random.Random(seed)
    by_lang = defaultdict(list)
    with open(in_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            by_lang[obj.get("_lang", "en")].append(line)

    total_target = sum(len(v) for v in by_lang.values())
    # cap each language at its available count, fill remainder proportionally
    picked = []
    for lang, frac in ratios.items():
        want = int(total_target * frac)
        pool = by_lang.get(lang, [])
        rng.shuffle(pool)
        picked.extend(pool[:want])

    # fill leftover slots from remaining pools round-robin
    leftovers = defaultdict(list)
    used = set(id(x) for x in picked)
    for lang, pool in by_lang.items():
        for line in pool:
            if id(line) not in used:
                leftovers[lang].append(line)
    for lang in sorted(leftovers):
        rng.shuffle(leftovers[lang])
    li = 0
    while len(picked) < total_target:
        added = False
        for lang in sorted(leftovers):
            if leftovers[lang]:
                picked.append(leftovers[lang].pop())
                added = True
        if not added:
            break

    rng.shuffle(picked)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in picked:
            obj = json.loads(line)
            for k in list(obj):
                if k.startswith("_"):
                    del obj[k]
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return len(picked)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ratios", default="en=0.4,hi-dev=0.4,hi-ro=0.2")
    a = ap.parse_args()
    n = balance(a.input, a.output, parse_ratios(a.ratios))
    print(f"balanced {n} rows -> {a.output}")
