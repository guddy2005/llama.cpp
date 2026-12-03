"""Response generation for the agent.

Builds a compact prompt (system + history + labelled context) and calls
the llama-server chat API through the existing LlamaServerClient. All
LLM access is injectable so tests never need a running server.
"""

import json
import re
from pathlib import Path

from rag.client import (
    LlamaServerClient,
    ParkvilleConfig,
    UNAVAILABLE_MESSAGE,
)
from memory.models import SessionState

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_PATH = BASE_DIR / "config" / "agent_prompt.txt"

_LANGUAGE_HINTS = {
    "hindi": "Reply only in Hindi using Devanagari script.",
    "hinglish": "Reply only in natural Hinglish using Roman script.",
    "english": "Reply only in English.",
}

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_HINGLISH_RE = re.compile(
    r"\b(kahan|kidhar|kya|kaise|kyun|kab|kitna|kitni|kitne|batao"
    r"|bataiye|bata|hai|hain|nahi|nahin|mein|mai|ka|ki|ke|aur|iska"
    r"|iski|uska|uski|mujhe|chahiye|accha|achha|theek|bhai|ji|sahi"
    r"|galat|bahut|zyada|kam|thoda|itna|utna|kaunsa|kaunsi|konsa"
    r"|konsi|suno|dekho|wala|wali|raha|rahi|gaya|gayi|dena|lena)\b",
    re.IGNORECASE,
)


def detect_reply_language(text: str) -> str:
    """Same classification as rag.client.detect_language, kept local so
    the agent layer does not depend on assistant internals."""
    if _DEVANAGARI_RE.search(text):
        return "hindi"
    if _HINGLISH_RE.search(text):
        return "hinglish"
    return "english"


class ResponseGenerator:
    """Turns orchestrator inputs into a natural-language reply."""

    def __init__(self, client: LlamaServerClient | None = None,
                 config: ParkvilleConfig | None = None,
                 prompt_path: str | Path = DEFAULT_PROMPT_PATH,
                 memory_engine=None,
                 unavailable_message: str = UNAVAILABLE_MESSAGE):
        self.config = config or ParkvilleConfig()
        self.client = client or LlamaServerClient(
            self.config.server_url, self.config.timeout_seconds)
        self._template = Path(prompt_path).read_text(encoding="utf-8")
        self._memory = memory_engine
        self._unavailable = unavailable_message

    def build_messages(self, message: str, *, facts: str = "",
                       guidance: str = "", memory_summary: str = "",
                       history: list[dict] | None = None) -> list[dict]:
        system = (self._template
                  .replace("{facts}", facts or "(none)")
                  .replace("{guidance}", guidance or "(none)"))
        messages = [{"role": "system", "content": system}]
        for turn in (history or [])[-8:]:
            role = turn.get("role")
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        hint = _LANGUAGE_HINTS[detect_reply_language(message)]
        context_lines = [f"LANGUAGE: {hint}"]
        if memory_summary:
            context_lines.append(f"MEMORY: {memory_summary}")
        context_lines.append(f"CUSTOMER: {message}")
        messages.append({"role": "user", "content": "\n".join(context_lines)})
        return messages

    def generate(self, message: str, *, facts: str = "",
                 guidance: str = "", memory_summary: str = "",
                 history: list[dict] | None = None) -> str:
        """One LLM call. Returns UNAVAILABLE_MESSAGE on any failure."""
        messages = self.build_messages(
            message, facts=facts, guidance=guidance,
            memory_summary=memory_summary, history=history)
        try:
            text = self.client.chat(
                messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                repeat_penalty=self.config.repeat_penalty,
            )
        except Exception:
            return self._unavailable
        if not isinstance(text, str) or not text.strip():
            return self._unavailable
        return text
