"""Phase 3 tests: system prompt behaviour, language handling, multi-turn.

Mocked tests run anywhere. Live generation eval runs only with --live and a
running llama-server (default http://127.0.0.1:9931).

Run: python parkville/tests/test_prompt_quality.py [--live]
"""

import io
import json
import sys
import time
import urllib.request
from pathlib import Path
from unittest import mock

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import ParkvilleAssistant, ParkvilleConfig, detect_language
from rag.knowledge_base import load_faqs
from rag.retriever import FAQRetriever

PARKVILLE_DIR = Path(__file__).resolve().parents[1]
PROMPT_PATH = PARKVILLE_DIR / "config" / "parkville_prompt.txt"


def make_assistant(**cfg_over):
    cfg = ParkvilleConfig(
        faqs_path=PARKVILLE_DIR / "knowledge_base" / "kb.json",
        prompt_path=PROMPT_PATH,
        **cfg_over,
    )
    return ParkvilleAssistant(config=cfg)


def fake_response(text="ok"):
    body = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode()
    return mock.MagicMock(
        __enter__=lambda s: io.BytesIO(body),
        __exit__=lambda s, *a: False,
        read=lambda: body,
    )


def captured(mock_urlopen):
    return json.loads(mock_urlopen.call_args[0][0].data.decode())


_fails = [0]


def check(name, cond, detail=""):
    print(("ok  " if cond else "FAIL"), name, detail)
    if not cond:
        _fails[0] += 1
    return cond


def test_prompt_structure():
    p = PROMPT_PATH.read_text(encoding="utf-8")
    check("has FACTS placeholder", "{context}" in p)
    check("has handoff message", "team will contact you" in p)
    check("voice rules present", "spoken" in p and "bullet" in p.lower())
    check("compact (<200 lines)", len(p.splitlines()) <= 200,
          f"{len(p.splitlines())} lines")


def test_language_detection():
    check("devanagari -> hindi", detect_language("मुझे price बताइए") == "hindi")
    check("hinglish -> hinglish", detect_language("price kitna hai") == "hinglish")
    check("english -> english", detect_language("What is the price?") == "english")


def test_messages_assembly():
    a = make_assistant()
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response("answer")
        a.answer("What is the price?")
    msgs = captured(m)["messages"]
    check("system first", msgs[0]["role"] == "system")
    check("english hint", "Reply only in English" in msgs[-1]["content"])
    check("facts injected", "65 lakhs" in msgs[0]["content"])

    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response("jawab")
        a.answer("कीमत क्या है")
    msgs = captured(m)["messages"]
    check("hindi hint", "Devanagari" in msgs[-1]["content"])

    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response("jawab")
        a.answer("price kitna hai")
    msgs = captured(m)["messages"]
    check("hinglish hint", "Hinglish" in msgs[-1]["content"])


def test_history_and_fallback():
    a = make_assistant()
    hist = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "system", "content": "EVIL"},  # must be filtered out
        {"role": "user", "content": "2 bhk details?"},
    ]
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response("sure")
        a.answer("aur price?", history=hist)
    msgs = captured(m)["messages"]
    roles = [x["role"] for x in msgs]
    check("history included", roles == ["system", "user", "assistant", "user", "user"])
    check("system turns filtered", all(x["role"] != "system" or i == 0
                                     for i, x in enumerate(msgs)))

    with mock.patch("urllib.request.urlopen") as m:
        ans = a.answer("What is the weather in Paris?")
    check("missing info -> fallback", "our team will contact you" in ans)
    check("no LLM call on fallback", not m.called)


def test_retrieval_categories():
    r = FAQRetriever(load_faqs(PARKVILLE_DIR / "knowledge_base" / "kb.json"))
    cases = [
        ("price of flat", "price range"),
        ("hospital", "hospital"),
        ("site visit booking", "book a home"),
        ("vastu", "Vastu"),
        ("location", "located"),
    ]
    for q, expect in cases:
        res = r.retrieve(q, top_k=1)
        check(f"retrieval {q!r}", bool(res) and expect.lower() in res[0].question.lower())


def live_eval():
    """Real generation check against running llama-server (optional)."""
    cfg = ParkvilleConfig(
        faqs_path=PARKVILLE_DIR / "knowledge_base" / "kb.json",
        prompt_path=PROMPT_PATH,
        max_tokens=120,
    )
    client = __import__("rag.client", fromlist=["LlamaServerClient"]).LlamaServerClient(
        cfg.server_url, timeout=120)
    a = ParkvilleAssistant(config=cfg, client=client)

    cases = [
        ("What is the price of Parkville flats?", "english"),
        ("कीमत क्या है?", "hindi"),
        ("price kitna hai?", "hinglish"),
        ("Tell me about the hospital there.", "english"),
        ("What is the cancellation policy?", "fallback"),
    ]
    for q, lang in cases:
        t0 = time.monotonic()
        try:
            ans = a.answer(q)
            dt = time.monotonic() - t0
            print(f"\n[{lang}] {q}\n  -> ({dt:.1f}s) {ans[:300]}")
        except Exception as e:
            print(f"\n[{lang}] {q}\n  -> ERROR {e}")


def main():
    failed = []
    for fn in (test_prompt_structure, test_language_detection,
               test_messages_assembly, test_history_and_fallback,
               test_retrieval_categories):
        before = _fails[0]
        fn()
        if _fails[0] != before:
            failed.append(fn.__name__)
    print("\nMOCK TESTS:", "ALL PASS" if not failed else f"FAILED: {failed}")
    if "--live" in sys.argv:
        live_eval()


if __name__ == "__main__":
    main()
