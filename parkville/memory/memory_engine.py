"""Memory engine: per-session conversation state.

Wraps a SessionRepository and adds light-weight entity extraction so the
agent remembers budget, configuration, timeline and objections across
turns. No sensitive data (phone, email, payment info) is captured.
"""

import re
from datetime import datetime

from .models import ChatTurn, SessionState
from .repository import SessionRepository, create_repository, new_session_id

_AMOUNT_RE = re.compile(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(lakh|lac|lacs|crore|cr)?", re.I)
_NUM_LAKH_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:lakh|lac|lacs)\b", re.I)
_BHK_RE = re.compile(r"\b([1-4])\s*(?:bhk|bed|bedroom|bhk ka|ka flat)\b", re.I)

_INTEREST_SIGNALS = {
    "site_visit": ("site visit", "visit karna", "dekhna chahta", "tour",
                   "vishit darshan"),
    "callback": ("call kar", "call back", "callback", "manager se baat"),
    "details": ("details bhejo", "details share", "jankari", "brochure",
                "whatsapp", "send me the details", "send details",
                "details please", "share the details"),
}

_OBJECTION_SIGNALS = {
    "price": ("mehnga", "mahanga", "zyada hai", "bahut price", "expensive",
              "afford", "budget", "costly", "kitna lagega", "paisa"),
    "location": ("door", "far", "location", "wahan kahan", "area acha"),
    "timing": ("late", "time", "kab tak", "possession", "when ready"),
}

# Hinglish/Devanagari-style anaphors that refer to earlier context.
# Bare English words like "is"/"it" are deliberately excluded; short
# English follow-ups are handled separately by word count.
_ANAPHORA_RE = re.compile(
    r"\b(wahan|waha|yahan|vahan|uska|uski|iska|iski|usse|usko|isko"
    r"|usme|isme|inn|uss|yeh|ye|woh|wo)\b", re.I)


def _extract_entities(text: str) -> dict:
    """Pull coarse, non-sensitive facts from a customer message."""
    entities = {}
    m = _AMOUNT_RE.search(text) or _NUM_LAKH_RE.search(text)
    if m:
        num = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower() if m.lastindex and m.lastindex >= 2 else ""
        entities["budget_lakh"] = num * (100 if unit.startswith("cr") else 1)
    m = _BHK_RE.search(text)
    if m:
        entities["bhk"] = int(m.group(1))
    return entities


class MemoryEngine:
    """Loads and updates conversation memory per session."""

    def __init__(self, repository: SessionRepository | None = None):
        self._repo = repository or create_repository()

    @property
    def repository(self) -> SessionRepository:
        return self._repo

    def load(self, session_id: str) -> SessionState:
        state = self._repo.load(session_id)
        if state is None:
            state = SessionState(session_id=session_id)
            self._repo.save(state)
        return state

    def new_session(self) -> SessionState:
        return self.load(new_session_id())

    def record_turn(self, state: SessionState, user_text: str,
                    reply_text: str, *, intent: str = "",
                    topic: str = "", pending_goal: str | None = None,
                    stage: str | None = None) -> SessionState:
        """Persist one exchange and update conversational state.

        pending_goal: None keeps the current goal, "" clears it, any other
        string sets a new goal.
        """
        state.history.append(ChatTurn(role="user", content=user_text))
        state.history.append(ChatTurn(role="assistant", content=reply_text))
        state.last_intent = intent or state.last_intent
        if topic:
            state.last_topic = topic
        if pending_goal is not None:
            state.pending_goal = pending_goal
        if stage:
            state.stage = stage

        new_entities = _extract_entities(user_text)
        if new_entities:
            state.entities.update(new_entities)

        for pref, signals in _INTEREST_SIGNALS.items():
            if any(s in user_text.lower() for s in signals):
                if pref not in state.preferences:
                    state.preferences.append(pref)

        for obj, signals in _OBJECTION_SIGNALS.items():
            if any(s in user_text.lower() for s in signals):
                if obj not in state.objections:
                    state.objections.append(obj)

        state.touch()
        self._repo.save(state)
        self._repo.append_message(state.session_id, "user", user_text)
        self._repo.append_message(state.session_id, "assistant", reply_text)
        log = getattr(self._repo, "log_conversation", None)
        if log is not None:
            log(state.session_id, user_text, reply_text,
                intent=intent, stage=stage or "")
        return state

    def prompt_history(self, state: SessionState,
                       limit: int = 8) -> list[dict]:
        """Recent turns formatted for the LLM chat API."""
        return [{"role": t.role, "content": t.content}
                for t in state.history[-limit:]]

    def memory_summary(self, state: SessionState) -> str:
        """Compact one-line summary of what we know about the customer."""
        parts = []
        if state.entities.get("bhk"):
            parts.append(f"interested in {state.entities['bhk']} BHK")
        if state.entities.get("budget_lakh"):
            parts.append(f"budget around Rs {state.entities['budget_lakh']:g} lakh")
        if state.preferences:
            parts.append("interests: " + ", ".join(state.preferences))
        if state.objections:
            parts.append("objections: " + ", ".join(state.objections))
        if state.last_topic:
            parts.append(f"last topic: {state.last_topic}")
        return "; ".join(parts)

    @staticmethod
    def is_anaphoric(text: str) -> bool:
        """True when the message likely refers to earlier context."""
        return bool(_ANAPHORA_RE.search(text))
