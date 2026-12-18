"""Lightweight BM25 keyword index over knowledge chunks.

Pure-python Okapi BM25 - no external deps. Built once from
knowledge/index/chunks.jsonl, saved as JSON for fast reload.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-zA-Zऀ-ॿ]+|\d+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        self.doc_tokens: list[Counter] = []
        self.doc_len: list[int] = []
        self.avgdl = 0.0
        self.df: Counter = Counter()
        self.N = 0
        self.chunks: list[dict] = []

    @classmethod
    def build(cls, chunks: list[dict]) -> "BM25Index":
        idx = cls()
        idx.chunks = chunks
        idx.N = len(chunks)
        idx.docs = []
        idx.doc_tokens = []
        idx.doc_len = []
        for c in chunks:
            toks = tokenize(c.get("content", ""))
            idx.docs.append(toks)
            idx.doc_tokens.append(Counter(toks))
            idx.doc_len.append(len(toks))
            for t in set(toks):
                idx.df[t] += 1
        idx.avgdl = sum(idx.doc_len) / max(idx.N, 1)
        return idx

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q_terms = [t for t in tokenize(query) if self.df.get(t, 0) > 0]
        if not q_terms or not self.N:
            return []
        scores = []
        for i, tf in enumerate(self.doc_tokens):
            dl = self.doc_len[i] or 1
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self._idf(t)
                s += idf * (f * (self.k1 + 1)) / \
                    (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]

    def save(self, path: str):
        Path(path).write_text(json.dumps({
            "chunks": self.chunks,
            "docs": self.docs,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "df": dict(self.df),
            "N": self.N,
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = cls()
        idx.chunks = d["chunks"]
        idx.docs = d["docs"]
        idx.doc_tokens = [Counter(t) for t in idx.docs]
        idx.doc_len = d["doc_len"]
        idx.avgdl = d["avgdl"]
        idx.df = Counter(d["df"])
        idx.N = d["N"]
        return idx
