"""Hybrid retriever: FAISS semantic + BM25 keyword, fused with RRF.

Adds on top of knowledge.embeddings.KnowledgeIndex:
  - project/entity filtering (Parkville vs other HoH projects)
  - content dedupe
  - confidence levels for grounded answering
"""
from __future__ import annotations

import re
from pathlib import Path

from .embeddings import KnowledgeIndex, Embedder
from .bm25 import BM25Index, tokenize

RRF_K = 60

# named non-Parkville projects that must never answer Parkville queries
OTHER_PROJECT_RE = re.compile(
    r"chartwell|chatsworth|clarendon|savannah|woodsville|meridian|"
    r"glenwood|riverton|crestview|orchid|fern|willow|maple", re.I)
PARKVILLE_RE = re.compile(r"park\s*ville|parkvilla|पार्कविल|पार्क विल", re.I)

# explicit off-topic topics: never retrieve for these
OFFDOMAIN_RE = re.compile(
    r"mausam|weather|temperature|barish|rain|cricket|match|score|"
    r"phone number|mobile number|aaj kya|joke|meme|song|movie|"
    r"biryani|recipe|khana banana|cricket|football|politics|"
    r"aaj ka news|news|stock|bitcoin|crypto|"
    r"मौसम|बारिश|क्रिकेट|चुटकुला|फ़ोन नंबर|खाना|नतीजा|समाचार",
    re.I)

# domain gate: queries with no real-estate signal at all should not
# retrieve (weather, cricket, phone number, recipes, jokes...)
DOMAIN_RE = re.compile(
    r"parkville|hiranandani|पार्कविल|पार्क विल|हीरानंदानी|"
    r"\bbhk\b|flats?|apartments?|society|township|tower|"
    r"मकान|अपार्टमेंट|फ्लैट|टाउनशिप|सोसायटी|टावर|"
    r"price|cost|kitna|kitne|kitni|बिक्री|कीमत|दाम|"
    r"booking|visit|possession|loan|emi|parking|gym|school|"
    r"hospital|maintenance|offer|invest|tnrera|rera|vastu|"
    r"बुकिंग|विज़िट|भेंट|कब|कितना|कितने|कितनी|क्या|kya|hai|"
    r"batao|bataiye|chahiye|karna|samjhao|details|information|"
    r"location|address|near|distance|size|area|carpet|floor|"
    r"amenit|facility|facilities|project|builder|tower|wing|"
    r"सुविधा|क्लब|गोल्फ|पूल|जिम|स्कूल|अस्पताल",
    re.I)

# confidence thresholds on fused RRF score (tuned by rag_eval)
CONF_HIGH = 0.030
CONF_MED = 0.015


class HybridRetriever:
    def __init__(self, index_dir: str = "knowledge/index"):
        self.dir = Path(index_dir)
        self.index = KnowledgeIndex(index_dir)
        self.bm25_path = self.dir / "bm25.json"
        self.bm25: BM25Index | None = None
        self.embedder: Embedder | None = None

    # ---- loading -----------------------------------------------------
    def ensure(self):
        if self.index.index is None and not self.index.load():
            raise RuntimeError("knowledge index not built")
        if self.bm25 is None:
            if self.bm25_path.exists():
                self.bm25 = BM25Index.load(str(self.bm25_path))
            else:
                self.bm25 = BM25Index.build(self.index.chunks)
                self.bm25.save(str(self.bm25_path))
        if self.embedder is None:
            self.embedder = Embedder()
            self.index.embedder = self.embedder

    @classmethod
    def build_bm25(cls, index_dir: str = "knowledge/index") -> int:
        """Pre-build BM25 sidecar from existing chunks.jsonl."""
        p = Path(index_dir)
        chunks = [json_loads(l) for l in
                  open(p / "chunks.jsonl", encoding="utf-8") if l.strip()]
        bm = BM25Index.build(chunks)
        bm.save(str(p / "bm25.json"))
        return len(chunks)

    # ---- filtering ---------------------------------------------------
    @staticmethod
    def _project_of(chunk: dict) -> str:
        return (chunk.get("project") or "").strip()

    @staticmethod
    def _is_kb_record(chunk: dict) -> bool:
        # facts_records.jsonl chunks are curated KB answers served by the
        # kb_lookup fast-path; they contain trilingual keyword dumps and
        # must never reach the LLM as retrieval context
        return (chunk.get("source_url") or "").startswith("kb://")

    def _allowed(self, chunk: dict, want_parkville: bool) -> bool:
        proj = self._project_of(chunk)
        if want_parkville:
            return proj == "Parkville"
        # non-Parkville queries: exclude chunks explicitly tagged to
        # other projects; keep general/company ("" ) chunks
        if proj and proj != "Parkville":
            return False
        content = chunk.get("content", "")
        # also drop pages dominated by other-project names
        return not OTHER_PROJECT_RE.search(chunk.get("page_title", ""))

    # ---- search ------------------------------------------------------
    def search(self, query: str, k: int = 5, parkville: bool = None,
               min_conf: str = "low") -> list[dict]:
        """Return fused, filtered, deduped hits with confidence."""
        # explicit off-topic topics: skip retrieval entirely (fast path)
        if OFFDOMAIN_RE.search(query):
            return []
        self.ensure()
        if parkville is None:
            parkville = bool(PARKVILLE_RE.search(query))

        # candidate pool: semantic top-N ids + bm25 top-N
        sem_ids = self._sem_ids(query, k * 4)
        bm_hits = self.bm25.search(query, k=k * 4)
        bm_rank = {i: r for r, (i, _) in enumerate(bm_hits)}
        sem_rank = {cid: r for r, cid in enumerate(sem_ids)}

        # fuse via RRF over chunk indices (chunks list is shared)
        fused = {}
        for rank, cid in enumerate(sem_rank):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        for cid, rank in bm_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        # off-domain gate: no real-estate signal + weak retrieval -> none
        domain_q = bool(DOMAIN_RE.search(query)) or parkville
        best_score = max(fused.values()) if fused else 0.0
        if not domain_q and best_score < CONF_HIGH:
            return []

        hits = []
        seen_content = set()
        for cid, score in sorted(fused.items(), key=lambda x: -x[1]):
            c = self.index.chunks[cid]
            if self._is_kb_record(c):
                continue
            if not self._allowed(c, parkville):
                continue
            key = re.sub(r"\W+", "", c.get("content", "").lower())[:80]
            if key in seen_content:
                continue
            seen_content.add(key)
            c = dict(c)
            c["score"] = float(score)
            c["semantic_rank"] = sem_rank.get(cid)
            c["bm25_rank"] = bm_rank.get(cid)
            c["confidence"] = self.confidence(score)
            hits.append(c)
            if len(hits) >= k:
                break
        return hits

    def _sem_ids(self, query: str, k: int) -> list[int]:
        qv = self.embedder.encode_query(query).astype("float32").reshape(1, -1)
        scores, ids = self.index.index.search(qv, min(k * 3, self.index.index.ntotal))
        return [int(i) for i in ids[0] if i >= 0]

    @staticmethod
    def confidence(score: float) -> str:
        if score >= CONF_HIGH:
            return "high"
        if score >= CONF_MED:
            return "medium"
        return "low"

    def context_block(self, query: str, k: int = 4, parkville: bool = None,
                      max_chars: int = 3000, min_conf: str = "low") -> tuple[str, str]:
        """Returns (context_text, best_confidence). Empty ctx => low."""
        hits = self.search(query, k=k, parkville=parkville)
        if not hits:
            return "", "low"
        best = hits[0]["confidence"]
        if best == "low" and min_conf != "low":
            return "", best
        parts, total = [], 0
        for h in hits:
            cite = f"[{h.get('page_title') or h.get('source_url')}]"
            block = f"{cite}\n{h['content']}"
            if total + len(block) > max_chars:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts), best


def json_loads(line: str) -> dict:
    import json as _j
    try:
        return _j.loads(line)
    except Exception:
        return {}
