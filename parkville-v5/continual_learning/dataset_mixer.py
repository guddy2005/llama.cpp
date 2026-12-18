"""Dataset mixer: NEW data + replay sample -> balanced training JSONL.

Never trains on the latest dataset alone.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset.balancer import balance, parse_ratios
from continual_learning.replay_buffer import ReplayBuffer


def mix(new_path: str, out_path: str, buffer_path: str,
        replay_ratio: float = 0.4, seed: int = 42,
        min_per_lang: int = 20) -> dict:
    new_rows = [json.loads(l) for l in open(new_path, encoding="utf-8") if l.strip()]
    buf = ReplayBuffer(buffer_path, seed=seed)

    n_replay = int(len(new_rows) * replay_ratio / max(1e-9, 1 - replay_ratio))
    replay = buf.sample(n_replay, min_per_lang=min_per_lang)

    # write combined validated file (with _meta) then strip via balancer
    tmp = Path(out_path).with_suffix(".combined.jsonl")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in new_rows + replay:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_out = balance(str(tmp), out_path,
                    {"en": 0.4, "hi-dev": 0.4, "hi-ro": 0.2}, seed=seed)
    tmp.unlink(missing_ok=True)

    # add NEW rows into the buffer for future sessions
    buf.add(new_rows)
    return {"new": len(new_rows), "replay": len(replay),
            "mixed_out": n_out, "buffer_stats": buf.stats()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--buffer", default="data/replay/buffer.jsonl")
    ap.add_argument("--replay-ratio", type=float, default=0.4)
    ap.add_argument("--min-per-lang", type=int, default=20)
    a = ap.parse_args()
    print(json.dumps(mix(a.new, a.output, a.buffer, a.replay_ratio,
                        min_per_lang=a.min_per_lang), indent=2))
