"""Conversation memory: entity tracking, language preference, history.

Session-scoped — explicit state passed per call, not hidden in weights.
"""
import re
from collections import deque

LANG_WORDS = {
    "hi-dev": re.compile(r"[ऀ-ॿ]"),
    "hi-ro": re.compile(
        r"\b(hai|hain|kya|ka|ki|ke|mein|kitna|chahiye|nahi|aur|wala|liye|"
        r"batao|thik|acha)\b", re.I),
}

ENTITY_PATTERNS = [
    ("project", re.compile(r"park\s*ville|parkvilla|\b\w+\s+(?:project|"
                           r"residences|tower|enclave)\b", re.I)),
    ("config", re.compile(r"\b(\d\s*bhk|\d\s*bedroom|\d+\s*marla|"
                          r"\d+\s*sq\s*ft)\b", re.I)),
    ("budget", re.compile(r"(?:₹|rs\.?|inr)\s*[\d,]+|\b\d+(?:\.\d+)?\s*"
                          r"(?:lakh|lac|crore)\b", re.I)),
]


class ConversationState:
    def __init__(self, max_history: int = 10):
        self.history: deque = deque(maxlen=max_history * 2)
        self.entities: dict[str, str] = {}
        self.language: str | None = None
        self.topics: list[str] = []

    def observe_user(self, text: str):
        self.history.append({"role": "user", "content": text})
        for etype, pat in ENTITY_PATTERNS:
            m = pat.search(text)
            if m:
                self.entities[etype] = m.group(0).strip()
        lang = self.detect_lang(text)
        if lang:
            self.language = lang

    def observe_assistant(self, text: str):
        self.history.append({"role": "assistant", "content": text})

    @staticmethod
    def detect_lang(text: str) -> str | None:
        if LANG_WORDS["hi-dev"].search(text):
            return "hi-dev"
        if LANG_WORDS["hi-ro"].search(text):
            return "hi-ro"
        if re.search(r"[a-zA-Z]", text):
            return "en"
        return None

    def resolve_references(self, text: str) -> str:
        """Annotate obvious anaphora with tracked entities for the prompt.
        e.g. 'uska price' -> context note appended by caller."""
        out = text
        notes = []
        if re.search(r"\b(uska|iska|uski|iski|its|that|this|the same|"
                     r"wahi|वही|उसका|इसका)\b", text, re.I):
            for etype, val in self.entities.items():
                notes.append(f"reference '{etype}' -> {val}")
        return out, notes

    def prompt_context(self) -> str:
        """Short state summary injected into the system prompt."""
        parts = []
        if self.language:
            parts.append(f"preferred_language={self.language}")
        if self.entities:
            parts.append("entities=" + ",".join(
                f"{k}:{v}" for k, v in self.entities.items()))
        if self.topics:
            parts.append("recent_topics=" + ",".join(self.topics[-3:]))
        return "; ".join(parts)

    def messages_for_model(self, system: str) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        msgs.extend(self.history)
        return msgs
