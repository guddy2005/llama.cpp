"""Regression tests for agent intent routing, language consistency,
context-leak sanitization and retrieval filtering."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "kb_runtime"))
sys.path.insert(0, str(ROOT / "inference"))

from kb_lookup import KnowledgeBase  # noqa: E402
from decompose import decompose, split_questions  # noqa: E402
from inference.rag_answerer import sanitize, REFUSAL  # noqa: E402
from knowledge.hybrid_retriever import HybridRetriever  # noqa: E402

KB = KnowledgeBase()

INTENT_CASES = [
    # (query, expected_fact_id_substring)
    ("What is Parkville?", "what_is_parkville"),
    ("Parkville kya hai?", "what_is_parkville"),
    ("पार्कविल क्या है?", "what_is_parkville"),
    ("What amenities does Parkville offer?", "amenities"),
    ("Parkville kya-kya amenities deta hai?", "amenities"),
    ("पार्कविल में क्या-क्या सुविधाएं हैं?", "amenities"),
    ("Are there other projects besides Parkville?", "other_projects"),
    ("Parkville ke alawa aur kya projects hain?", "other_projects"),
    ("Kya Parkville ke alawa koi aur project hai?", "other_projects"),
    ("parkville ke alawa?", "other_projects"),
    ("Is Parkville Vastu compliant?", "vastu"),
    ("Kya ye Vastu compliant hai?", "vastu"),
    ("क्या ये वास्तु अनुपालित है?", "vastu"),
    ("Is Parkville good for investment?", "investment"),
    ("Kya Parkville investment ke liye accha hai?", "investment"),
    ("क्या पार्कविल निवेश के लिए अच्छा है?", "investment"),
    ("Can I book a site visit?", "site_visit"),
    ("Site visit book kar sakta hoon?", "site_visit"),
    ("क्या मैं साइट विज़िट बुक कर सकता हूँ?", "site_visit"),
]

EDGE_CASES = [
    ("Thank you", "thanks"),
    ("Hi", "greeting"),
    ("hi", "greeting"),
    ("नमस्ते", "greeting"),
    ("Kya amenities hain?", "amenities"),
    # misspellings
    ("parkvilla price kya hai?", None),          # must not crash; any fact ok
    ("chartwel project details?", "proj_chartwell"),
    ("clarendor tower?", "clarendon"),
]


def test_intent_routing():
    for q, want in INTENT_CASES:
        r = KB.answer(q)
        assert r is not None, f"no match: {q}"
        assert want in r["id"], f"{q} -> {r['id']} (want {want})"


def test_edge_cases():
    for q, want in EDGE_CASES:
        r = KB.answer(q)
        if want is None:
            continue
        assert r is not None, f"no match: {q}"
        assert want in r["id"], f"{q} -> {r['id']} (want {want})"


def test_no_weak_fragment_split():
    # 'aur project hai' must not split off 'project hai' as a sub-question
    subs = [s["text"] for s in decompose(
        "Kya Parkville ke alawa koi aur project hai")]
    assert len(subs) == 1, subs
    subs = split_questions("price kya hai aur amenities batao")
    assert len(subs) == 2, subs  # legit multi-question still splits


def test_language_consistency():
    dev = KB.answer("पार्कविल क्या है?")
    assert dev and dev["lang"] == "de"
    assert any("पार्क" in dev["answer"] or "पार्कविल" in dev["answer"]
               for _ in [0])
    ro = KB.answer("parkville kya hai?")
    assert ro and ro["lang"] == "ro"
    en = KB.answer("what is parkville?")
    assert en and en["lang"] == "en"


def test_sanitize_strips_internal_markers():
    dirty = ("1. [Parkville fact: thanks]\n"
             "Parkville fact: thank, thanks, thank you. English: hi\n"
             "2. real answer\n(Note: not confirmed)")
    clean = sanitize(dirty)
    assert "Parkville fact" not in clean
    assert "[Parkville" not in clean
    assert "(Note:" not in clean
    assert "real answer" in clean


def test_kb_records_excluded_from_retrieval():
    assert HybridRetriever._is_kb_record(
        {"source_url": "kb://facts.json/x"})
    assert not HybridRetriever._is_kb_record(
        {"source_url": "https://www.houseofhiranandani.com/x"})
    assert not HybridRetriever._is_kb_record({})


def test_refusal_has_no_markers():
    for v in REFUSAL.values():
        assert "fact" not in v.lower() and "[" not in v
