"""Agent orchestrator: the central decision maker.

Pipeline per customer message:
  memory load -> language/small-talk -> intent + sales-signal detection
  -> structured AgentDecision -> knowledge retrieval (with context
  expansion) -> sales guidance -> one LLM generation call -> memory
  update -> reply.

Intent detection is deterministic first (regex over the approved sales
script's signal phrases plus knowledge-category keywords). An optional
compact LLM classifier handles genuinely ambiguous messages; its JSON
output is validated before use. At most one generation call per turn.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from knowledge.knowledge_engine import KnowledgeEngine
from memory.memory_engine import MemoryEngine
from memory.models import SessionState
from memory.repository import new_session_id
from rag import client as rag_client
from rag.client import (
    FALLBACK_MESSAGE,
    GREETING_MESSAGE,
    ParkvilleConfig,
    THANKS_MESSAGE,
    UNAVAILABLE_MESSAGE,
)
from sales.sales_engine import SalesEngine, SalesSignal
from .decision_schema import AgentDecision, decision_from_mapping
from .response_generator import (
    DEFAULT_PROMPT_PATH,
    ResponseGenerator,
    detect_reply_language,
)

# Follow-up context terms per knowledge category, used when a message is
# anaphoric ("wahan ...?", "aur batao") and lacks its own keywords.
_TOPIC_TERMS = {
    "location": "location Oragadam address where",
    "pricing": "price cost rate",
    "amenities": "amenities facilities clubhouse gym pool sports garden",
    "education": "school education curriculum cbse",
    "healthcare": "hospital clinic medical",
    "booking": "book visit site tour appointment",
    "investment": "investment roi rental yield",
    "configuration": "2 bhk smartfit size layout",
    "overview": "parkville project about",
    "philosophy": "minmax philosophy design",
    "project_status": "phase possession construction status rera",
    "compliance": "vastu compliant",
}

_OBJECTION_INTENTS = {
    "price_objection", "hesitation", "send_details", "busy",
    "wants_callback", "not_interested", "visit_interest",
}

_SALES_INTENTS = _OBJECTION_INTENTS | {"ask_booking"}

_GREETING_STAGE_REPLY = "Hello! What would you like to know about Parkville?"

_BUSY_REPLY = {
    "english": "No problem at all! Whenever you're free, just message me and I'll be glad to help with Parkville.",
    "hinglish": "Koi baat nahi! Jab aapko time mile, bas message kar dena, main Parkville ke baare mein help kar dungi.",
    "hindi": "कोई बात नहीं! जब आपको समय मिले, बस संदेश कर दें, मैं Parkville के बारे में मदद कर दूँगी।",
}

_NOT_INTERESTED_REPLY = {
    "english": "Thank you for letting me know. All the best, and feel free to reach out anytime if you'd like to know more about Parkville.",
    "hinglish": "Thank you batane ke liye. All the best! Agar kabhi Parkville ke baare mein jaanna ho to message kar dena.",
    "hindi": "बताने के लिए धन्यवाद। शुभकामनाएँ! अगर कभी Parkville के बारे में जानना हो तो संदेश कर दें।",
}


@dataclass
class AgentReply:
    answer: str
    session_id: str
    intent: str = ""
    stage: str = ""
    decision: dict = field(default_factory=dict)


@dataclass
class AgentConfig:
    faqs_path: str = ""
    agent_prompt_path: str = ""
    sales_script_path: str = ""
    top_k: int = 3
    min_score: float = 0.5
    temperature: float = 0.3
    max_tokens: int = 256
    repeat_penalty: float = 1.1
    timeout_seconds: float = 180.0
    server_url: str = "http://127.0.0.1:9931"
    history_limit: int = 8
    use_llm_classifier: bool = True
    fallback_message: str = FALLBACK_MESSAGE
    greeting_message: str = GREETING_MESSAGE
    thanks_message: str = THANKS_MESSAGE
    unavailable_message: str = UNAVAILABLE_MESSAGE


_INTENT_NAMES = {
    "greeting", "thanks", "goodbye", "ask_price", "ask_location",
    "ask_amenities", "ask_schools", "ask_hospital", "ask_booking",
    "ask_investment", "ask_size", "ask_vastu", "ask_project_status",
    "ask_minmax", "general_question", "price_objection", "hesitation",
    "send_details", "busy", "wants_callback", "not_interested",
    "visit_interest", "unknown",
}


class LlmIntentClassifier:
    """One compact LLM call that maps an ambiguous message to a
    validated AgentDecision. Only used when rules find nothing."""

    _PROMPT = (
        "You classify a customer message for a property sales agent. "
        "Reply with ONLY a JSON object: {\"intent\": one of "
        + ", ".join(sorted(_INTENT_NAMES))
        + ", \"goal\": \"answer_customer_question|handle_objection|"
        "continue_sales_flow|close_conversation|acknowledge_and_defer\", "
        "\"knowledge_required\": true|false, \"sales_guidance_required\": "
        "true|false, \"confidence\": 0..1}. Message: "
    )

    def __init__(self, client, max_tokens: int = 120):
        self.client = client
        self.max_tokens = max_tokens

    def classify(self, message: str) -> AgentDecision | None:
        try:
            raw = self.client.chat(
                [{"role": "user", "content": self._PROMPT + message}],
                temperature=0.0, max_tokens=self.max_tokens)
        except Exception:
            return None
        decision = decision_from_mapping(self._extract_json(raw))
        if decision.source != "llm" or decision.intent == "unknown":
            return None
        return decision

    @staticmethod
    def _extract_json(text: str):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except ValueError:
            return None


class ParkvilleAgent:
    """End-to-end text agent: message -> decision -> reply -> memory."""

    def __init__(self, config: AgentConfig | None = None,
                 knowledge: KnowledgeEngine | None = None,
                 memory: MemoryEngine | None = None,
                 sales: SalesEngine | None = None,
                 generator: ResponseGenerator | None = None,
                 classifier=None):
        self.config = config or AgentConfig()
        llm_config = ParkvilleConfig(
            server_url=self.config.server_url,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            repeat_penalty=self.config.repeat_penalty,
            timeout_seconds=self.config.timeout_seconds,
        )
        self.knowledge = knowledge or KnowledgeEngine(
            faqs_path=self.config.faqs_path or rag_client.DEFAULT_FAQS_PATH,
            top_k=self.config.top_k, min_score=self.config.min_score)
        self.memory = memory or MemoryEngine()
        self.sales = sales or SalesEngine(
            self.config.sales_script_path or
            str(Path(__file__).resolve().parents[1] / "config" / "sales_script.json"))
        self.generator = generator or ResponseGenerator(
            config=llm_config, memory_engine=self.memory,
            prompt_path=self.config.agent_prompt_path or DEFAULT_PROMPT_PATH,
            unavailable_message=self.config.unavailable_message)
        if classifier is None and self.config.use_llm_classifier:
            classifier = LlmIntentClassifier(self.generator.client)
        self.classifier = classifier

    # ------------------------------------------------------------------
    # intent detection
    # ------------------------------------------------------------------

    def _detect_intent(self, message: str, state: SessionState,
                       signal: SalesSignal | None) -> AgentDecision:
        text = message.strip()

        if rag_client._GREETING_RE.match(text):
            return AgentDecision(intent="greeting", goal="continue_sales_flow",
                                 conversation_stage=state.stage,
                                 response_strategy="greet",
                                 resume_sales_flow=bool(state.history))
        if rag_client._THANKS_RE.match(text):
            intent = "goodbye" if re.search(r"bye|alvida|alwida|goodbye", text, re.I) else "thanks"
            return AgentDecision(intent=intent, goal="close_conversation",
                                 conversation_stage="closed",
                                 response_strategy="close")

        question_intent = self.sales.detect_question_intent(text)

        if signal is not None:
            # "site visit kaise book karu" is a booking question, not just
            # visit interest - answer it with the booking facts
            if signal.name == "visit_interest" and question_intent == "ask_booking":
                signal_name = "ask_booking"
            else:
                signal_name = signal.name
            mapping = {
                "busy": ("busy", "acknowledge_and_defer", "acknowledge"),
                "not_interested": ("not_interested", "close_conversation", "close"),
                "send_details": ("send_details", "continue_sales_flow", "offer_next_step"),
                "wants_callback": ("wants_callback", "continue_sales_flow", "offer_next_step"),
                "hesitation": ("hesitation", "handle_objection", "handle_objection"),
                "price_objection": ("price_objection", "handle_objection", "handle_objection"),
                "visit_interest": ("visit_interest", "continue_sales_flow", "offer_next_step"),
                "ask_booking": ("ask_booking", "answer_customer_question",
                                "answer_question"),
            }
            intent, goal, strategy = mapping[signal_name]
            return AgentDecision(
                intent=intent, goal=goal, conversation_stage="objection",
                knowledge_required=intent.startswith("ask_"),
                sales_guidance_required=True, response_strategy=strategy,
                resume_sales_flow=True)

        if question_intent:
            goal = ("answer_customer_question" if question_intent.startswith("ask_")
                    else "continue_sales_flow")
            return AgentDecision(
                intent=question_intent, goal=goal,
                conversation_stage="discovery",
                knowledge_required=question_intent.startswith("ask_"),
                sales_guidance_required=question_intent == "ask_booking",
                response_strategy="answer_question",
                resume_sales_flow=state.stage not in ("opening", "closed"))

        # ambiguous or short follow-up: try the LLM classifier once,
        # then give up safely
        if self.classifier is not None and len(text) > 3:
            decision = self.classifier.classify(text)
            if decision is not None:
                decision.conversation_stage = state.stage or "discovery"
                decision.resume_sales_flow = bool(state.history)
                return decision

        if len(text.split()) <= 4 and state.last_topic:
            return AgentDecision(
                intent="general_question", goal="answer_customer_question",
                conversation_stage=state.stage or "discovery",
                knowledge_required=True, response_strategy="answer_question",
                resume_sales_flow=bool(state.history))

        return AgentDecision(intent="unknown", goal="answer_customer_question",
                             conversation_stage=state.stage or "discovery",
                             knowledge_required=True,
                             response_strategy="fallback",
                             source="fallback")

    # ------------------------------------------------------------------
    # stage / topic helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _next_stage(decision: AgentDecision, current: str) -> str:
        if decision.intent in ("price_objection", "hesitation"):
            return "objection"
        if decision.intent in ("visit_interest", "send_details",
                               "wants_callback", "ask_booking"):
            return "visit_cta"
        if decision.intent == "not_interested":
            return "closed"
        if decision.intent in ("ask_investment", "ask_amenities", "ask_size"):
            return "value_build"
        if decision.intent.startswith("ask_") or decision.intent == "general_question":
            return "discovery" if current == "opening" else current or "discovery"
        return current or "discovery"

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------

    def respond(self, session_id: str | None, message: str) -> AgentReply:
        message = (message or "").strip()
        if not session_id:
            session_id = new_session_id()
        state = self.memory.load(session_id)

        signal = self.sales.detect_signal(message)
        decision = self._detect_intent(message, state, signal)
        stage = self._next_stage(decision, state.stage)

        # knowledge retrieval (with anaphora expansion)
        facts, topic = "", ""
        knowledge_required = (
            decision.knowledge_required
            or decision.intent.startswith("ask_")
            or decision.intent in ("general_question", "unknown",
                                   "price_objection", "send_details",
                                   "visit_interest", "ask_booking"))
        if knowledge_required:
            context_terms = ""
            short_followup = len(message.split()) <= 4
            if (state.last_topic
                    and (self.memory.is_anaphoric(message) or short_followup)):
                context_terms = _TOPIC_TERMS.get(state.last_topic, state.last_topic)
            kr = self.knowledge.retrieve(
                message, context_terms=context_terms, top_k=self.config.top_k)
            # speculative intents need stronger evidence before we trust
            # retrieval; keyword intents keep the normal threshold
            speculative = decision.intent in ("general_question", "unknown")
            weak = (speculative and
                    (not kr.results or kr.results[0].score < 3.0))
            if kr.has_answer and not weak:
                facts = kr.format_facts()
                topic = kr.results[0].category or kr.results[0].entry_id
            elif (decision.intent.startswith("ask_")
                  or decision.intent in ("general_question", "unknown")):
                # verified answer missing: safe fallback, no LLM guesswork
                return self._finish(state, session_id, message, decision,
                                    stage, self.config.fallback_message,
                                    topic="", pending_goal="")

        # sales guidance
        guidance = ""
        if signal is not None or decision.intent in _SALES_INTENTS or stage != "discovery":
            guidance = self.sales.guidance_for(signal, stage)

        # template replies for pure conversational turns (no LLM cost)
        template = self._template_reply(message, decision, state)
        if template is not None:
            pg = self._pending_goal(decision)
            if not pg and decision.intent.startswith("ask_"):
                pg = ""
            elif not pg:
                pg = None
            return self._finish(state, session_id, message, decision,
                                stage, template, topic=topic,
                                pending_goal=pg)

        history = self.memory.prompt_history(state, self.config.history_limit)
        memory_summary = self.memory.memory_summary(state)
        answer = self.generator.generate(
            message, facts=facts, guidance=guidance,
            memory_summary=memory_summary, history=history)

        pg = self._pending_goal(decision)
        if not pg and decision.intent.startswith("ask_"):
            pg = ""  # customer moved on; clear any stale pending goal
        elif not pg:
            pg = None  # keep existing pending goal
        return self._finish(state, session_id, message, decision, stage,
                            answer, topic=topic, pending_goal=pg)

    # ------------------------------------------------------------------

    def _template_reply(self, message: str, decision: AgentDecision,
                        state: SessionState) -> str | None:
        lang = detect_reply_language(message)
        if decision.intent == "greeting":
            if not state.history:
                return self.config.greeting_message
            return _GREETING_STAGE_REPLY
        if decision.intent == "thanks":
            return self.config.thanks_message
        if decision.intent == "goodbye":
            return self.config.thanks_message
        if decision.intent == "busy":
            return _BUSY_REPLY[lang]
        if decision.intent == "not_interested":
            return _NOT_INTERESTED_REPLY[lang]
        return None

    @staticmethod
    def _pending_goal(decision: AgentDecision) -> str:
        return {
            "busy": "resume_conversation",
            "send_details": "customer_reviewing_details",
            "wants_callback": "offer_sales_manager_call",
            "visit_interest": "confirm_visit_slot",
            "hesitation": "reassure_and_offer_options",
            "price_objection": "address_budget_concern",
        }.get(decision.intent, "")

    def _finish(self, state: SessionState, session_id: str, message: str,
                decision: AgentDecision, stage: str, answer: str,
                topic: str, pending_goal: str | None) -> AgentReply:
        state = self.memory.record_turn(
            state, message, answer, intent=decision.intent,
            topic=topic, pending_goal=pending_goal, stage=stage)
        return AgentReply(
            answer=answer, session_id=session_id,
            intent=decision.intent, stage=state.stage,
            decision=decision.to_dict())
