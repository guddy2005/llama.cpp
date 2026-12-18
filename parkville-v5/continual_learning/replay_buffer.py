"""Persistent experience replay buffer.

Stores validated rows (with _lang/_category metadata) across training
sessions. Sampling is stratified by language and category so replay does
not collapse to the newest dataset's distribution.
"""
import json
import random
from collections import defaultdict
from pathlib import Path


class ReplayBuffer:
    def __init__(self, path: str, max_size: int = 2000, seed: int = 42):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_size = max_size
        self.rng = random.Random(seed)
        self.rows: list[dict] = []
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self.rows = [json.loads(l) for l in f if l.strip()]

    def add(self, rows: list[dict]) -> int:
        """Append rows (validated format). Dedup by _hash. Returns added."""
        have = {r.get("_hash") for r in self.rows}
        added = 0
        for r in rows:
            h = r.get("_hash")
            if h and h in have:
                continue
            self.rows.append(r)
            if h:
                have.add(h)
            added += 1
        if len(self.rows) > self.max_size:
            # keep stratified: reservoir-sample per language
            by_lang = defaultdict(list)
            for r in self.rows:
                by_lang[r.get("_lang", "en")].append(r)
            kept = []
            per = max(1, self.max_size // max(1, len(by_lang)))
            for lang, pool in by_lang.items():
                self.rng.shuffle(pool)
                kept.extend(pool[:per])
            self.rows = kept[: self.max_size]
        self._save()
        return added

    def sample(self, n: int, min_per_lang: int = 0) -> list[dict]:
        """Stratified sample: guarantee min_per_lang per language, rest random."""
        by_lang = defaultdict(list)
        for r in self.rows:
            by_lang[r.get("_lang", "en")].append(r)
        out = []
        for lang, pool in by_lang.items():
            self.rng.shuffle(pool)
            take = min(len(pool), min_per_lang)
            out.extend(pool[:take])
            pool[:] = pool[take:]
        rest = [r for pool in by_lang.values() for r in pool]
        self.rng.shuffle(rest)
        out.extend(rest[: max(0, n - len(out))])
        self.rng.shuffle(out)
        return out[:n]

    def stats(self) -> dict:
        by_lang = defaultdict(int)
        by_cat = defaultdict(int)
        for r in self.rows:
            by_lang[r.get("_lang", "en")] += 1
            by_cat[r.get("_category", "other")] += 1
        return {"total": len(self.rows), "by_lang": dict(by_lang),
                "by_cat": dict(by_cat)}

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
