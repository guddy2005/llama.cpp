"""Structured decision made by the orchestrator for each message.

The decision is produced rule-first; an optional LLM classifier may fill
it for ambiguous messages. `from_mapping` validates untrusted input
(e.g. LLM JSON) before use.
"""

import json
from dataclasses import dataclass, field, fields
from typing import Any

INTENTS = (
    "greeting", "thanks", "goodbye",
    "ask_price", "ask_location", "ask_amenities", "ask_schools",
    "ask_hospital", "ask_booking", "ask_investment", "ask_size",
    "ask_vastu", "ask_project_status", "ask_minmax", "general_question",
    "price_objection", "hesitation", "send_details", "busy",
    "wants_callback", "not_interested", "visit_interest", "unknown",
)

GOALS = (
    "answer_customer_question",
    "handle_objection",
    "continue_sales_flow",
    "close_conversation",
    "acknowledge_and_defer",
)

RESPONSE_STRATEGIES = (
    "greet", "answer_question", "handle_objection", "offer_next_step",
    "close", "acknowledge", "fallback",
)


@dataclass
class AgentDecision:
    intent: str = "unknown"
    goal: str = "answer_customer_question"
    conversation_stage: str = "opening"
    entities: dict = field(default_factory=dict)
    knowledge_required: bool = False
    sales_guidance_required: bool = False
    response_strategy: str = "answer_question"
    resume_sales_flow: bool = False
    confidence: float = 1.0
    source: str = "rules"  # "rules" | "llm" | "fallback"

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


_ALLOWED = {f.name for f in fields(AgentDecision)}


def _coerce_str(value: Any, allowed: tuple[str, ...], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def decision_from_mapping(data: Any) -> AgentDecision:
    """Build a validated AgentDecision from untrusted data (LLM JSON)."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except (ValueError, TypeError):
            return AgentDecision(source="fallback")
    if not isinstance(data, dict):
        return AgentDecision(source="fallback")

    entities = data.get("entities")
    confidence = data.get("confidence", 1.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return AgentDecision(
        intent=_coerce_str(data.get("intent"), INTENTS, "unknown"),
        goal=_coerce_str(data.get("goal"), GOALS, "answer_customer_question"),
        conversation_stage=_coerce_str(
            data.get("conversation_stage"),
            ("opening", "discovery", "value_build", "objection",
             "visit_cta", "callback", "closed"),
            "discovery"),
        entities=entities if isinstance(entities, dict) else {},
        knowledge_required=bool(data.get("knowledge_required")),
        sales_guidance_required=bool(data.get("sales_guidance_required")),
        response_strategy=_coerce_str(
            data.get("response_strategy"), RESPONSE_STRATEGIES,
            "answer_question"),
        resume_sales_flow=bool(data.get("resume_sales_flow")),
        confidence=max(0.0, min(1.0, confidence)),
        source="llm",
    )
