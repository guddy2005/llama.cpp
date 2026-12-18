"""Retriever: query -> ranked knowledge chunks with provenance.
Wraps KnowledgeIndex; filters by project/category/language when useful.
"""
import re

from .embeddings import KnowledgeIndex, Embedder

# Queries with none of these terms AND a weak top score are treated as
# off-domain (weather, jokes, chit-chat) and get no injected context.
DOMAIN_RE = re.compile(
    r"parkville|hiranandani|पार्कविल|पार्क विल|हीरानंदानी|"
    r"\bbhk\b|flats?|apartments?|society|township|tower|"
    r"flat|मकान|अपार्टमेंट|फ्लैट|टाउनशिप|सोसायटी|टावर|"
    r"price|cost|kitna|kitne|kitni|बिक्री|कीमत|दाम|"
    r"booking|visit|possession|loan|emi|parking|gym|school|"
    r"hospital|maintenance|offer|invest|tnrera|rera|vastu|"
    r"booking|बुकिंग|विज़िट|भेंट|कब",
    re.I)
MIN_SCORE = 0.83
OFFDOMAIN_TOP = 0.85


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

    def relevant(self, query: str) -> bool:
        """Cheap gate: domain keyword present, or retrieval is confident."""
        if DOMAIN_RE.search(query):
            return True
        hits = self.search(query, k=1, min_score=OFFDOMAIN_TOP)
        return bool(hits)

    def context_block(self, query: str, k: int = 4, project: str = "",
                      max_chars: int = 3000) -> str:
        """Format hits as a citation-ready context string for prompts.
        Returns "" when the query is off-domain or scores are weak, so
        callers can skip RAG injection entirely."""
        if not self.relevant(query):
            return ""
        hits = self.search(query, k=k, project=project, min_score=MIN_SCORE)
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
