"""Retriever: query -> ranked knowledge chunks with provenance.
Wraps KnowledgeIndex; filters by project/category/language when useful.
"""
from .embeddings import KnowledgeIndex, Embedder


class Retriever:
    def __init__(self, index_dir: str = "knowledge/index"):
        self.index = KnowledgeIndex(index_dir)
        self.embedder = None

    def ensure(self):
        if self.index.index is None:
            if not self.index.load():
                raise RuntimeError("knowledge index not built")
            self.embedder = Embedder()
            self.index.embedder = self.embedder

    def search(self, query: str, k: int = 5, project: str = "",
               category: str = "", min_score: float = 0.0) -> list[dict]:
        self.ensure()
        hits = self.index.search(query, k=k * 2, project=project)
        out = []
        for h in hits:
            if category and h.get("category") != category:
                continue
            if h.get("score", 0) < min_score:
                continue
            out.append(h)
            if len(out) >= k:
                break
        return out

    def context_block(self, query: str, k: int = 4, project: str = "",
                      max_chars: int = 3000) -> str:
        """Format hits as a citation-ready context string for prompts."""
        hits = self.search(query, k=k, project=project)
        parts = []
        total = 0
        for h in hits:
            cite = f"[{h['page_title'] or h['source_url']}]"
            block = f"{cite}\n{h['content']}"
            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts)
