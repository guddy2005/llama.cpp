"""Tests for ParkvilleAssistant with a mocked llama-server.

Run: python parkville/tests/test_client.py
No model or running server required.
"""

import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest import mock

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import ParkvilleAssistant, ParkvilleConfig
from rag.knowledge_base import FAQ
from rag.retriever import FAQRetriever

PARKVILLE_DIR = Path(__file__).resolve().parents[1]

FAKE_ANSWER = "Parkville offers 2 BHK homes starting at Rs 65 lakhs."


def make_config(**overrides) -> ParkvilleConfig:
    defaults = dict(
        faqs_path=PARKVILLE_DIR / "knowledge_base" / "faqs.json",
        prompt_path=PARKVILLE_DIR / "config" / "parkville_prompt.txt",
    )
    defaults.update(overrides)
    return ParkvilleConfig(**defaults)


def fake_response(payload: dict):
    body = json.dumps(payload).encode("utf-8")
    return mock.MagicMock(
        __enter__=lambda s: io.BytesIO(body),
        __exit__=lambda s, *a: False,
        read=lambda: body,
    )


def server_payload(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def captured_request(mock_urlopen):
    return json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))


def main() -> int:
    failures = 0

    def check(name, condition, detail=""):
        nonlocal failures
        status = "ok  " if condition else "FAIL"
        print(f"{status} {name} {detail}")
        if not condition:
            failures += 1

    # 1. happy path: retrieval -> prompt -> mocked generation
    assistant = ParkvilleAssistant(config=make_config())
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response(server_payload(FAKE_ANSWER))
        answer = assistant.answer("How much does a flat cost?")

    check("returns generated answer", answer == FAKE_ANSWER, f"-> {answer!r}")

    payload = captured_request(m)
    messages = payload["messages"]
    check("two chat messages", len(messages) == 2)
    check("system role first", messages[0]["role"] == "system")
    check("user question passed", messages[1]["role"] == "user"
          and messages[1]["content"].endswith("How much does a flat cost?"))
    system = messages[0]["content"]
    check("context contains price FAQ",
          "65 lakhs" in system and "size and price range" in system)
    check("context placeholder replaced", "{context}" not in system)
    check("generation params sent",
          payload["temperature"] == 0.3 and payload["max_tokens"] == 256
          and payload["stream"] is False)

    # 2. unrelated question -> fallback, no HTTP call
    with mock.patch("urllib.request.urlopen") as m:
        answer = assistant.answer("What is the weather today?")
    check("unrelated returns fallback",
          "our team will contact you" in answer, f"-> {answer!r}")
    check("fallback has no internal terms",
          all(t not in answer.lower() for t in
              ("knowledge base", "faq", "bm25", "retrieval", "llm")))
    check("no HTTP call on fallback", not m.called)

    # 3. connection error -> graceful message
    with mock.patch("urllib.request.urlopen",
                    side_effect=urllib.error.URLError("connection refused")):
        answer = assistant.answer("How much does a flat cost?")
    check("server down -> unavailable message",
          "unavailable" in answer.lower(), f"-> {answer!r}")

    # 4. timeout -> graceful message
    with mock.patch("urllib.request.urlopen", side_effect=TimeoutError()):
        answer = assistant.answer("How much does a flat cost?")
    check("timeout -> unavailable message", "unavailable" in answer.lower())

    # 5. malformed response -> graceful message
    with mock.patch("urllib.request.urlopen",
                    return_value=fake_response({"unexpected": "shape"})):
        answer = assistant.answer("How much does a flat cost?")
    check("bad response -> unavailable message",
          "unavailable" in answer.lower(), f"-> {answer!r}")

    # 6. custom fallback message respected
    cfg = make_config(fallback_message="CUSTOM FALLBACK")
    assistant2 = ParkvilleAssistant(config=cfg)
    check("custom fallback", assistant2.answer("weather?") == "CUSTOM FALLBACK")

    # 6b. fallback_hook fires only on fallback, for future lead capture
    hooked = []
    assistant_hooked = ParkvilleAssistant(
        config=make_config(), fallback_hook=hooked.append)
    assistant_hooked.answer("What is the weather today?")
    check("fallback_hook called on fallback",
          hooked == ["What is the weather today?"])
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response(server_payload(FAKE_ANSWER))
        assistant_hooked.answer("How much does a flat cost?")
    check("fallback_hook not called on answer", len(hooked) == 1)

    # 7. only top-k context is injected
    cfg = make_config(top_k=1)
    assistant3 = ParkvilleAssistant(config=cfg)
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response(server_payload("ok"))
        assistant3.answer("How much does a flat cost?")
    system = captured_request(m)["messages"][0]["content"]
    check("top_k=1 limits context", system.count("Q:") == 1,
          f"Q count={system.count('Q:')}")

    # 7b. greetings and thanks bypass retrieval and HTTP entirely
    for greeting in ["hi", "Hello!", "hiii", "good morning", "namaste"]:
        with mock.patch("urllib.request.urlopen") as m:
            out = assistant.answer(greeting)
        check(f"greeting {greeting!r} -> greeting message",
              "Parkville Assist" in out, f"-> {out!r}")
        check(f"greeting {greeting!r} made no HTTP call", not m.called)

    for thanks in ["thanks", "thank you", "bye"]:
        with mock.patch("urllib.request.urlopen") as m:
            out = assistant.answer(thanks)
        check(f"{thanks!r} -> thanks message", "welcome" in out.lower())
        check(f"{thanks!r} made no HTTP call", not m.called)

    # a greeting embedded in a real question must NOT be treated as small talk
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response(server_payload(FAKE_ANSWER))
        assistant.answer("hi, how much does a flat cost?")
    check("greeting + question goes to model", m.called)

    # 8. retriever/client injection (decoupled construction)
    faqs = [FAQ(question="What is Parkville?", answer="A residential cluster.")]
    retriever = FAQRetriever(faqs, min_score=0.0)
    with mock.patch("urllib.request.urlopen") as m:
        m.return_value = fake_response(server_payload("custom"))
        a = ParkvilleAssistant(config=make_config(), retriever=retriever)
        out = a.answer("Tell me about Parkville")
    check("injected retriever works", out == "custom")

    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILURES'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
