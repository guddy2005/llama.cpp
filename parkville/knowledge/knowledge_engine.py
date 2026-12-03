"""Knowledge engine: wraps the existing RAG retriever.

Adds what the raw retriever lacks for agent use:
  - context expansion for anaphoric follow-ups ("wahan", "schools bhi?")
  - structured results with entry ids, categories and source refs
  - source-conflict detection (e.g. two different prices in the KB)

It does not re-implement retrieval; FAQRetriever/BM25Backend do that.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from rag.knowledge_base import FAQ, load_faqs
from rag.retriever import FAQRetriever, ScoredFAQ

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FAQS_PATH = BASE_DIR / "knowledge_base" / "kb.json"

# Amounts like "65 lakhs", "₹65L", "57.22 lakh", "1.2 crore"
_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)\s*"
    r"(lakh|lakhs|lac|lacs|crore|cr)\b", re.IGNORECASE)

# Categories whose answers must never contradict each other.
_CONFLICT_CATEGORIES = {"pricing"}


@dataclass(frozen=True)
class KnowledgeResult:
    question: str
    answer: str
    score: float
    entry_id: str = ""
    category: str = ""
    source: str = ""
    conflict: bool = False


@dataclass
class KnowledgeResponse:
    results: list[KnowledgeResult] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    low_confidence: bool = False

    @property
    def has_answer(self) -> bool:
        return bool(self.results)

    def format_facts(self) -> str:
        """Compact FACTS block for the prompt."""
        if not self.results:
            return "(no verified facts retrieved)"
        lines = []
        for r in self.results:
            lines.append(f"Q: {r.question}\nA: {r.answer}")
        if self.conflicts:
            lines.append(
                "CONFLICT WARNING: " + "; ".join(self.conflicts)
                + ". Do not state any single figure as confirmed; "
                  "say the team will confirm the exact detail.")
        return "\n\n".join(lines)

    def sources(self) -> str:
        return ", ".join(sorted({r.source for r in self.results if r.source}))


def _price_values(text: str) -> set[float]:
    """Extract normalized lakh-values from free text."""
    values = set()
    for m in _AMOUNT_RE.finditer(text):
        num = float(m.group(1).replace(",", ""))
        unit = m.group(2).lower()
        lakh = num * 100 if unit.startswith("cr") else num
        values.add(round(lakh, 2))
    return values


class KnowledgeEngine:
    """Retrieval + verification layer over the Parkville FAQ base."""

    def __init__(self, faqs_path: str | Path = DEFAULT_FAQS_PATH,
                 top_k: int = 3, min_score: float = 0.5,
                 retriever: FAQRetriever | None = None):
        if retriever is None:
            retriever = FAQRetriever(load_faqs(faqs_path), min_score=min_score)
        self.retriever = retriever
        self.top_k = top_k
        # map match_text -> FAQ for metadata lookup
        self._by_question = {f.question: f for f in retriever.faqs}

    def retrieve(self, query: str, *, context_terms: str = "",
                 top_k: int | None = None) -> KnowledgeResponse:
        """Retrieve verified facts for a query.

        `context_terms` are appended to the query so anaphoric follow-ups
        ("wahan schools hain?") resolve against the last topic.
        """
        effective = query if not context_terms else f"{query} {context_terms}"
        scored = self.retriever.retrieve(
            effective, top_k=top_k or self.top_k)

        results = []
        for s in scored:
            faq = self._by_question.get(s.question)
            results.append(KnowledgeResult(
                question=s.question, answer=s.answer, score=s.score,
                entry_id=faq.entry_id if faq else "",
                category=faq.category if faq else "",
                source=faq.source if faq else ""))

        conflicts = self._detect_conflicts(results)
        if conflicts:
            results = [KnowledgeResult(**{**r.__dict__, "conflict": True})
                       if r.category in _CONFLICT_CATEGORIES else r
                       for r in results]

        return KnowledgeResponse(
            results=results, conflicts=conflicts,
            low_confidence=not results)

    def _detect_conflicts(self, results: list[KnowledgeResult]) -> list[str]:
        """Flag when KB entries in a conflict-prone category state
        different figures for the same attribute. Compares across ALL
        entries of the category, not only the retrieved ones."""
        warnings = []
        hit_categories = {r.category for r in results}
        for cat in _CONFLICT_CATEGORIES & hit_categories:
            values = set()
            for faq in self.retriever.faqs:
                if faq.category == cat:
                    values |= _price_values(faq.answer)
            if len(values) > 1:
                warnings.append(
                    f"{cat} sources disagree on value(s): "
                    + ", ".join(f"Rs {v:g} lakh" for v in sorted(values)))
        return warnings
