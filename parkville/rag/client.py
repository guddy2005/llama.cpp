"""Parkville assistant: retrieval + prompt + llama-server generation.

Flow: customer question -> FAQ retrieval -> relevance check -> prompt
construction -> Qwen generation via llama-server's OpenAI-compatible API.

The knowledge base and prompt are independent of the inference engine;
point ParkvilleConfig.server_url at any llama-server instance.
"""

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .knowledge_base import load_faqs
from .retriever import FAQRetriever

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_PATH = BASE_DIR / "config" / "parkville_prompt.txt"
DEFAULT_FAQS_PATH = BASE_DIR / "knowledge_base" / "kb.json"

FALLBACK_MESSAGE = (
    "Thank you for your query! I've noted your question, and our team "
    "will contact you shortly to assist you with the details."
)

UNAVAILABLE_MESSAGE = (
    "I'm sorry, the assistant is temporarily unavailable. "
    "Please try again in a moment."
)

GREETING_MESSAGE = (
    "Hello! I'm Parkville Assist. How can I help you with Parkville "
    "at Hiranandani Parks today?"
)

THANKS_MESSAGE = "You're welcome! Let me know if you have any other questions about Parkville."

_GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|namaste|namaskar|pranam|good\s+(morning|afternoon|evening)"
    r"|good\s*day|shubh\s+(prabhat|din|sandhya|ratri))[\s!.,?]*$",
    re.IGNORECASE,
)

_THANKS_RE = re.compile(
    r"^\s*(thanks|thank\s*you|thx|ty|bye+|goodbye|alvida|alwida"
    r"|dhanyavad|dhanyawad|shukriya|shukriyaa|abhi\s+ke\s+liye\s+itna"
    r"|itna\s+hi|theek\s+hai|ok+|okay+)[\s!.,?]*$",
    re.IGNORECASE,
)


_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")

_HINGLISH_RE = re.compile(
    r"\b(kahan|kidhar|kya|kaise|kyun|kab|kitna|kitni|kitne|kitna|batao"
    r"|bataiye|bata|hai|hain|nahi|nahin|mein|mai|ka|ki|ke|aur|iska"
    r"|iski|uska|uski|mujhe|chahiye|accha|achha|theek|bhai|ji|sahi"
    r"|galat|bahut|zyada|kam|thoda|itna|utna|kaunsa|kaunsi|konsa"
    r"|konsi|suno|dekho|wala|wali|raha|rahi|gaya|gayi|dena|lena)\b",
    re.IGNORECASE,
)

_LANGUAGE_HINTS = {
    "hindi": "Reply only in Hindi using Devanagari script.",
    "hinglish": "Reply only in natural Hinglish using Roman script.",
    "english": "Reply only in English.",
}


def detect_language(text: str) -> str:
    """Classify a message as hindi (Devanagari), hinglish (Roman Hindi
    markers), or english. Runs per message so language switches work."""
    if _DEVANAGARI_RE.search(text):
        return "hindi"
    if _HINGLISH_RE.search(text):
        return "hinglish"
    return "english"


@dataclass
class ParkvilleConfig:
    """All tunables kept out of application logic."""

    server_url: str = "http://127.0.0.1:9931"
    prompt_path: Path = DEFAULT_PROMPT_PATH
    faqs_path: Path = DEFAULT_FAQS_PATH
    top_k: int = 3
    min_score: float = 0.5
    temperature: float = 0.3
    max_tokens: int = 256
    repeat_penalty: float = 1.1
    timeout_seconds: float = 180.0
    fallback_message: str = FALLBACK_MESSAGE
    greeting_message: str = GREETING_MESSAGE
    thanks_message: str = THANKS_MESSAGE


class LlamaServerClient:
    """Minimal OpenAI-compatible chat client for llama-server."""

    def __init__(self, server_url: str, timeout: float = 60.0):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int, repeat_penalty: float = 1.0) -> str:
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repeat_penalty": repeat_penalty,
            "stream": False,
            # Qwen3.5 is a reasoning model; disable thinking so max_tokens
            # goes to the actual answer, not hidden reasoning_content.
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
        }
        request = urllib.request.Request(
            f"{self.server_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_exc = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)
        else:
            raise last_exc

        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"unexpected llama-server response: {body!r}") from exc


class ParkvilleAssistant:
    """End-to-end: question -> retrieved context -> generated answer."""

    def __init__(self, config: ParkvilleConfig | None = None,
                 retriever: FAQRetriever | None = None,
                 client: LlamaServerClient | None = None,
                 fallback_hook=None):
        self.config = config or ParkvilleConfig()
        if retriever is None:
            retriever = FAQRetriever(load_faqs(self.config.faqs_path),
                                     min_score=self.config.min_score)
        self.retriever = retriever
        self.client = client or LlamaServerClient(
            self.config.server_url, self.config.timeout_seconds
        )
        self.fallback_hook = fallback_hook
        self._prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        return Path(self.config.prompt_path).read_text(encoding="utf-8")

    def _build_messages(self, question: str, results: list,
                        history: list[dict] | None = None) -> list[dict]:
        context = "\n\n".join(
            f"Q: {r.question}\nA: {r.answer}" for r in results
        )
        system = self._prompt_template.replace("{context}", context)
        hint = _LANGUAGE_HINTS[detect_language(question)]
        messages = [{"role": "system", "content": system}]
        if history:
            for turn in history[-8:]:
                role = turn.get("role")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": f"{hint}\n{question}"})
        return messages

    def _small_talk_response(self, question: str) -> str | None:
        if _GREETING_RE.match(question):
            return self.config.greeting_message
        if _THANKS_RE.match(question):
            return self.config.thanks_message
        return None

    def answer(self, question: str,
               history: list[dict] | None = None) -> str:
        small_talk = self._small_talk_response(question)
        if small_talk is not None:
            return small_talk

        results = self.retriever.retrieve(question, top_k=self.config.top_k)
        if not results:
            if self.fallback_hook is not None:
                self.fallback_hook(question)
            return self.config.fallback_message

        messages = self._build_messages(question, results, history)
        try:
            return self.client.chat(
                messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                repeat_penalty=self.config.repeat_penalty,
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return UNAVAILABLE_MESSAGE
