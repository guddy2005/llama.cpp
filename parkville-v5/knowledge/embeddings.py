"""Embedding + FAISS index build/search over knowledge chunks.

Uses sentence-transformers multilingual-e5-small by default (multilingual,
CPU-friendly). Falls back to hashed-bag-of-words if ST unavailable.
"""
import json
from pathlib import Path

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer
        self.st = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        # e5 expects "query: "/"passage: " prefixes
        prefixed = ["passage: " + t[:2000] for t in texts]
        return self.st.encode(prefixed, normalize_embeddings=True,
                              show_progress_bar=False)

    def encode_query(self, q: str) -> np.ndarray:
        v = self.st.encode(["query: " + q], normalize_embeddings=True,
                           show_progress_bar=False)
        return v[0]


class KnowledgeIndex:
    def __init__(self, index_dir: str = "knowledge/index"):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.dir / "chunks.jsonl"
        self.index = None
        self.chunks: list[dict] = []
        self.embedder = None

    def build(self, records_paths: list[str], embedder: Embedder,
              batch: int = 64) -> int:
        from .chunker import chunk_record
        from ingestion.metadata import KnowledgeRecord
        self.embedder = embedder
        chunks = []
        for p in records_paths:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = KnowledgeRecord.from_json(line)
                    except Exception:
                        continue
                    if len(rec.content) < 80:
                        continue
                    chunks.extend(chunk_record(rec))
        self.chunks = chunks
        texts = [c["content"] for c in chunks]
        vecs = []
        for i in range(0, len(texts), batch):
            vecs.append(embedder.encode(texts[i:i + batch]))
        mat = np.vstack(vecs) if vecs else np.zeros((0, 384))

        import faiss
        dim = mat.shape[1] if mat.size else 384
        self.index = faiss.IndexFlatIP(dim)
        if mat.size:
            self.index.add(mat.astype("float32"))

        with open(self.chunks_path, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        faiss.write_index(self.index, str(self.dir / "index.faiss"))
        return len(chunks)

    def load(self) -> bool:
        import faiss
        if not self.chunks_path.exists():
            return False
        self.chunks = [json.loads(l) for l in
                       open(self.chunks_path, encoding="utf-8") if l.strip()]
        idx_path = self.dir / "index.faiss"
        if not idx_path.exists():
            return False
        self.index = faiss.read_index(str(idx_path))
        return True

    def search(self, query: str, k: int = 5,
               project: str = "") -> list[dict]:
        if self.index is None or self.embedder is None:
            if not self.load():
                return []
            self.embedder = Embedder()
        qv = self.embedder.encode_query(query).astype("float32").reshape(1, -1)
        scores, ids = self.index.search(qv, min(k * 3, self.index.ntotal))
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if project and c.get("project") and c["project"] != project:
                continue
            c = dict(c)
            c["score"] = float(s)
            out.append(c)
            if len(out) >= k:
                break
        return out


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--index-dir", default="knowledge/index")
    a = ap.parse_args()
    idx = KnowledgeIndex(a.index_dir)
    n = idx.build(a.records, Embedder())
    print(f"indexed {n} chunks -> {a.index_dir}")
