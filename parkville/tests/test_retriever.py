"""Retrieval tests. Run: python parkville/tests/test_retriever.py"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import FAQRetriever, load_faqs


FAQS_PATH = Path(__file__).resolve().parents[1] / "knowledge_base" / "faqs.json"

# (query, substring expected in the top-1 FAQ question)
MATCH_CASES = [
    # canonical questions (verbatim-ish)
    ("What is Parkville at Hiranandani Parks?", "What is Parkville at Hiranandani Parks?"),
    ("What is unique about the SmartFit apartments at Parkville?", "SmartFit apartments"),
    ("What is the size and price range of Parkville apartments?", "size and price range"),
    ("Are the homes Vastu compliant?", "Vastu compliant"),
    ("What amenities are available within the Parkville towers?", "within the Parkville towers"),
    ("What are the township-level amenities available at Hiranandani Parks?", "township-level amenities"),
    ("Where is Parkville located?", "Where is Parkville located?"),
    ("Is this the same location where Hiranandani's project is already there?", "same location"),
    ("What is the MinMax philosophy at Parkville?", "MinMax philosophy"),
    ("Is Parkville a good investment?", "good investment"),
    ("How do I book a home at Parkville?", "book a home"),
    ("Which schools are there at Hiranandani Parks?", "Which schools"),
    ("Which hospital is there at Hiranandani Parks?", "Which hospital"),
    # paraphrased / differently-worded questions
    ("Tell me about Parkville", "What is Parkville at Hiranandani Parks?"),
    ("What makes these apartments smart?", "SmartFit apartments"),
    ("How big are the flats and what do they cost?", "size and price range"),
    ("Do the homes follow Vastu rules?", "Vastu compliant"),
    ("What facilities are inside the towers?", "within the Parkville towers"),
    ("What does the bigger township offer residents?", "township-level amenities"),
    ("Where exactly is this project?", "Where is Parkville located?"),
    ("Is this the same Hiranandani site?", "same location"),
    ("Explain the MinMax concept", "MinMax philosophy"),
    ("Should I buy here as an investment?", "good investment"),
    ("How can I reserve an apartment?", "book a home"),
    ("Which schools are in the township?", "Which schools"),
    ("What hospital serves the residents?", "Which hospital"),
]

# questions with no answer in the knowledge base: must return nothing
UNRELATED_CASES = [
    "What is the weather today?",
    "Who won the cricket match last night?",
    "How do I reset my wifi router?",
    "What is the capital of France?",
    "Do you offer pet-friendly units?",
    "What is the cancellation policy for bookings?",
]


def main() -> int:
    faqs = load_faqs(FAQS_PATH)
    assert len(faqs) == 13, f"expected 13 FAQs, got {len(faqs)}"

    retriever = FAQRetriever(faqs)
    failures = 0

    print("== match cases ==")
    for query, expected in MATCH_CASES:
        results = retriever.retrieve(query, top_k=1)
        if not results:
            print(f"FAIL  {query!r}: no results above threshold")
            failures += 1
            continue
        top = results[0]
        ok = expected.lower() in top.question.lower()
        status = "ok  " if ok else "FAIL"
        print(f"{status} {query!r} -> {top.question!r} (score={top.score:.2f})")
        if not ok:
            failures += 1

    print("\n== unrelated cases (expect empty) ==")
    for query in UNRELATED_CASES:
        results = retriever.retrieve(query, top_k=3)
        leaked = [r.question for r in results]
        status = "ok  " if not leaked else "FAIL"
        print(f"{status} {query!r} -> {len(results)} result(s) {leaked if leaked else ''}")
        if leaked:
            failures += 1

    print("\n== result shape ==")
    r = retriever.retrieve("How much does a flat cost?", top_k=1)[0]
    assert isinstance(r.question, str) and isinstance(r.answer, str) and isinstance(r.score, float)
    print(f"question={r.question!r}\nanswer={r.answer!r}\nscore={r.score:.2f}")

    print(f"\n{len(MATCH_CASES) + len(UNRELATED_CASES) - failures}/{len(MATCH_CASES) + len(UNRELATED_CASES)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
