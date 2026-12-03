import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .knowledge_base import FAQ

_TOKEN_RE = re.compile(r"[a-z0-9ऀ-ॿ]+")

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "i", "you", "we", "they",
    "me", "my", "your", "our", "their", "it", "its", "this", "that", "these",
    "those", "there", "here", "what", "which", "who", "whom", "whose", "when",
    "where", "why", "how", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "of", "in", "on", "at", "to", "for", "with",
    "about", "as", "by", "from", "or", "and", "but", "if", "then", "so",
    "than", "too", "very", "just", "not", "no", "yes",
    "tell", "exactly", "really", "actually", "please", "hi", "hello", "hey",
    # Hindi/Hinglish function words (no retrieval signal)
    "hai", "hain", "ha", "ka", "ki", "ke", "ko", "se", "par", "per", "aur",
    "kya", "nahi", "nahin", "nahin", "mein", "mai", "ne", "ye", "wo", "yeh",
    "woh", "tha", "thi", "the", "ho", "hun", "hoon", "tera", "mera", "apna",
    "koi", "sab", "bahut", "zyada", "kam", "thoda", "itna", "utna", "saare",
    "wala", "wali", "waale", "raha", "rahi", "gaya", "gayi", "dena", "lena",
    "batao", "bataye", "batana", "chahiye", "accha", "achha", "theek",
    "sahi", "galat", "bhai", "ji", "suno", "dekho", "ji", "na", "han", "hanji",
    # Devanagari function words (no retrieval signal)
    "है", "हैं", "क्या", "में", "से", "और", "को", "पर", "करें", "करना", "मिलेगा",
    "दीजिए", "बताइए", "बताओ", "होगा", "था", "थे", "thi", "यह", "वह", "ये",
    "वो", "नहीं", "ना", "जी", "भी", "तो", "ही", "या", "अपना", "मेरा", "तेरा",
    "किया", "लिए", "तक", "द्वारा", "बारे", "साथ", "बिना", "बहुत", "कुछ",
})

# Real-estate paraphrases mapped to canonical terms used in the FAQs.
_SYNONYMS = {
    "flat": "apartment", "flats": "apartment",
    "apartments": "apartment", "apartment": "apartment",
    "home": "apartment", "homes": "apartment",
    "residence": "apartment", "residences": "apartment",
    "smart": "smartfit",
    "cost": "price", "costs": "price", "pricing": "price",
    "rate": "price", "rates": "price",
    "charge": "price", "charges": "price",
    "sqft": "sq ft",
    "college": "school",
    "clinic": "hospital", "doctor": "hospital",
    "booking": "book", "reserve": "book", "reservation": "book",
    "facility": "amenities", "facilities": "amenities",
    "pool": "swimming pool",
    "gym": "gymnasium",
    "invest": "investment", "investor": "investment",
    "address": "location", "area": "location",
    "project": "location", "located": "location",
}


def _tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.extend(_SYNONYMS.get(raw, raw).split())
    return tokens


def _normalize(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


class RetrievalBackend(Protocol):
    """Interface for scoring FAQs against a query.

    Implementations return one relevance score per FAQ, higher = better.
    BM25Backend is the default; an embedding backend can be added later
    without changing FAQRetriever callers.
    """

    def score_all(self, query: str, faqs: list[FAQ]) -> list[float]: ...


@dataclass(frozen=True)
class ScoredFAQ:
    question: str
    answer: str
    score: float


class BM25Backend:
    """BM25 ranker with separate question/answer fields.

    Question matches are weighted higher than answer matches. Includes
    stopword removal, domain synonyms, and a bonus when the query text
    appears verbatim inside an FAQ question.
    """

    ANSWER_WEIGHT = 0.25
    QUESTION_MATCH_BONUS = 3.0
    # Boost for definitional queries ("what is X", "tell me about X")
    # toward FAQs whose question starts with "What is".
    DEFINITIONAL_BONUS = 1.5
    _DEFINITIONAL_RE = re.compile(
        r"^\s*(tell me about|what is|what's|whats|describe|overview of)\b", re.IGNORECASE
    )

    def __init__(self, faqs: list[FAQ]):
        self._faqs = faqs
        self._question_index = _BM25Index([_tokenize(f.match_text) for f in faqs])
        self._answer_index = _BM25Index([_tokenize(f.answer) for f in faqs])
        self._norm_questions = [_normalize(f.match_text) for f in faqs]

    def score_all(self, query: str, faqs: list[FAQ]) -> list[float]:
        if faqs is not self._faqs:
            raise ValueError("BM25Backend is bound to the FAQ list it was built with")

        q_scores = self._question_index.score_all(query)
        a_scores = self._answer_index.score_all(query)
        norm_query = _normalize(query)
        definitional = bool(self._DEFINITIONAL_RE.match(query))

        combined = []
        for i, (q, a) in enumerate(zip(q_scores, a_scores)):
            score = q + self.ANSWER_WEIGHT * a
            if score <= 0:
                combined.append(0.0)
                continue
            if norm_query and norm_query in self._norm_questions[i]:
                score += self.QUESTION_MATCH_BONUS
            if definitional and self._norm_questions[i].startswith("what is"):
                score += self.DEFINITIONAL_BONUS
            combined.append(score)
        return combined


class _BM25Index:
    """Minimal BM25 ranker over a fixed document set."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / len(docs) if docs else 0.0

        self.doc_freq: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        for doc in docs:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            self.doc_freq.update(tf.keys())

        self.n_docs = len(docs)

    def _idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score_all(self, query: str) -> list[float]:
        query_tokens = _tokenize(query)
        scores = []
        for i in range(self.n_docs):
            tf = self.term_freqs[i]
            dl = self.doc_lens[i]
            denom_norm = 1 - self.b + self.b * dl / self.avgdl if self.avgdl else 1.0

            score = 0.0
            for term in query_tokens:
                f = tf.get(term, 0)
                if f:
                    score += self._idf(term) * (f * (self.k1 + 1)) / (f + self.k1 * denom_norm)
            scores.append(score)
        return scores


class FAQRetriever:
    """Ranks FAQs by relevance to a customer question.

    Usage:
        retriever = FAQRetriever(load_faqs("faqs.json"))
        results = retriever.retrieve("How much does a flat cost?")

    `backend` is pluggable (default BM25Backend). `min_score` is the
    relevance threshold: results below it are dropped so unrelated
    questions return an empty list instead of a weak match.
    """

    def __init__(self, faqs: list[FAQ], backend: RetrievalBackend | None = None,
                 min_score: float = 0.5):
        if not faqs:
            raise ValueError("FAQRetriever requires at least one FAQ")
        self.faqs = faqs
        self.backend = backend if backend is not None else BM25Backend(faqs)
        self.min_score = min_score

    def retrieve(self, question: str, top_k: int = 3,
                 min_score: float | None = None) -> list[ScoredFAQ]:
        threshold = self.min_score if min_score is None else min_score
        scores = self.backend.score_all(question, self.faqs)

        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        results = []
        for i in ranked[:top_k]:
            if scores[i] < threshold:
                break
            faq = self.faqs[i]
            results.append(ScoredFAQ(question=faq.question, answer=faq.answer, score=scores[i]))
        return results
