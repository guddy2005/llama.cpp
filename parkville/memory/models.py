"""Data model for agent conversation memory.

Only non-sensitive conversation state is stored: message text, stage,
intent, and coarse preference signals. No phone numbers, emails, or
payment details are captured here.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

STAGES = (
    "opening",        # greeting / first contact
    "discovery",      # customer asking questions, exploring
    "value_build",    # benefits, location, investment pitch
    "objection",      # handling hesitation / objections
    "visit_cta",      # offering site visit
    "callback",       # sales manager call option
    "closed",         # polite close / not interested
)


@dataclass
class ChatTurn:
    role: str          # "user" | "assistant"
    content: str
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class SessionState:
    """Persistent per-customer conversation state."""

    session_id: str
    stage: str = "opening"
    last_intent: str = ""
    last_topic: str = ""          # last answered knowledge category/topic
    pending_goal: str = ""        # what the agent is waiting on, if anything
    entities: dict = field(default_factory=dict)   # budget, bhk, timeline, ...
    preferences: list = field(default_factory=list)
    objections: list = field(default_factory=list)
    history: list = field(default_factory=list)    # list[ChatTurn]
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc))

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)
