"""API endpoint tests with a fake assistant (no model/server needed).

Run: python parkville/tests/test_api.py
"""

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.app import create_app


class FakeAssistant:
    def __init__(self, answer="fake answer", exc=None):
        self._answer = answer
        self._exc = exc
        self.calls = []

    def answer(self, question: str) -> str:
        self.calls.append(question)
        if self._exc:
            raise self._exc
        return self._answer


def main() -> int:
    failures = 0

    def check(name, condition, detail=""):
        nonlocal failures
        status = "ok  " if condition else "FAIL"
        print(f"{status} {name} {detail}")
        if not condition:
            failures += 1

    # 1. happy path
    fake = FakeAssistant(answer="2 BHK start at Rs 65 lakhs.")
    client = TestClient(create_app(fake))
    resp = client.post("/api/chat", json={"question": "price of 2 bhk?"})
    check("200 on valid question", resp.status_code == 200)
    body = resp.json()
    check("success=true", body.get("success") is True)
    check("answer passed through", body.get("answer") == "2 BHK start at Rs 65 lakhs.")
    check("question forwarded to assistant", fake.calls == ["price of 2 bhk?"])

    # 2. whitespace-only question -> 400 success:false
    resp = client.post("/api/chat", json={"question": "   "})
    check("400 on whitespace question", resp.status_code == 400)
    check("success=false body", resp.json().get("success") is False)

    # 3. empty string -> rejected by validation
    resp = client.post("/api/chat", json={"question": ""})
    check("empty string rejected", resp.status_code in (400, 422))

    # 4. missing field -> 422
    resp = client.post("/api/chat", json={})
    check("missing question -> 422", resp.status_code == 422)

    # 5. malformed JSON -> 422
    resp = client.post("/api/chat", content="not json",
                       headers={"Content-Type": "application/json"})
    check("malformed JSON -> 422", resp.status_code == 422)

    # 6. assistant raises -> 500 success:false, no crash
    fake_err = FakeAssistant(exc=RuntimeError("boom"))
    client_err = TestClient(create_app(fake_err))
    resp = client_err.post("/api/chat", json={"question": "hello?"})
    check("assistant error -> 500", resp.status_code == 500)
    check("error body success=false", resp.json().get("success") is False)

    # 7. GET on endpoint -> 405
    resp = client.get("/api/chat")
    check("GET not allowed -> 405", resp.status_code == 405)

    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILURES'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
