"""Live end-to-end debug for ParkvilleAssistant.

Requires llama-server running (default http://127.0.0.1:9931).
Run: python parkville/tests/debug_live.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.client import ParkvilleAssistant, ParkvilleConfig

QUESTIONS = [
    "what is parkville",
    "tell me range for 2 bhk",
]


def main() -> int:
    config = ParkvilleConfig()
    assistant = ParkvilleAssistant(config=config)

    print(f"server_url : {config.server_url}")
    print(f"top_k      : {config.top_k}")
    print(f"min_score  : {config.min_score}")
    print(f"prompt     : {config.prompt_path}")
    print(f"faqs       : {config.faqs_path}\n")

    for question in QUESTIONS:
        print("=" * 72)
        print(f"QUESTION: {question}")

        results = assistant.retriever.retrieve(
            question, top_k=config.top_k
        )

        print("\n--- RETRIEVAL ---")
        if not results:
            print("(no FAQ passed min_score -> fallback, no HTTP call)")
        for r in results:
            passed = r.score >= config.min_score
            print(f"  score={r.score:.2f}  passes_threshold={passed}")
            print(f"  Q: {r.question}")
            print(f"  A: {r.answer}")

        if results:
            messages = assistant._build_messages(question, results)
            print("\n--- SYSTEM PROMPT (sent to llama-server) ---")
            print(messages[0]["content"])
            print("\n--- USER MESSAGE ---")
            print(messages[1]["content"])

            print("\n--- MODEL RESPONSE ---")
            try:
                print(assistant.client.chat(
                    messages,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                ))
            except Exception as exc:
                print(f"(request failed: {exc})")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
