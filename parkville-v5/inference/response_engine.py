"""Response engine: decompose -> route each sub-question (KB first,
LLM fallback) -> assemble one natural response with coverage tracking.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from inference.decompose import decompose, CoverageTracker  # noqa: E402
from inference.conversation_manager import ConversationState  # noqa: E402

UNKNOWN_PHRASES = {
    "en": "I don't have verified information on that yet.",
    "hi-dev": "इस बारे में मेरे पास अभी verified जानकारी नहीं है।",
    "hi-ro": "Iske baare mein mere paas abhi verified information nahi hai.",
}


class ResponseEngine:
    def __init__(self, retriever=None, llm=None, kb_lookup=None):
        """retriever: knowledge.Retriever | None
        llm: callable(prompt_messages)->str | None
        kb_lookup: callable(question)->(answer,lang,fact_id)|None"""
        self.retriever = retriever
        self.llm = llm
        self.kb_lookup = kb_lookup
        self.state = ConversationState()

    def _lang(self, text: str) -> str:
        return ConversationState.detect_lang(text) or "en"

    def answer_subquestion(self, q: dict, lang: str) -> tuple[str, str]:
        """Return (answer_text, status)."""
        # 1. curated KB
        if self.kb_lookup:
            try:
                res = self.kb_lookup(q["text"])
                if res and res[0]:
                    return res[0], "answered"
            except Exception:
                pass
        # 2. retrieval
        if self.retriever:
            try:
                ctx = self.retriever.context_block(q["text"], k=3,
                                                  project="Parkville")
                if ctx:
                    return ctx, "answered"
            except Exception:
                pass
        # 3. LLM fallback
        if self.llm:
            try:
                return self.llm(q["text"]), "answered"
            except Exception:
                pass
        return UNKNOWN_PHRASES.get(lang, UNKNOWN_PHRASES["en"]), "unknown"

    def respond(self, user_text: str) -> dict:
        self.state.observe_user(user_text)
        lang = self.state.language or self._lang(user_text)
        subs = decompose(user_text)
        tracker = CoverageTracker()
        tracker.add_questions(user_text)

        answers = []
        for i, q in enumerate(subs):
            text, status = self.answer_subquestion(q, lang)
            tracker.mark(i, status)
            answers.append((q, text, status))

        # assemble: single sub -> direct; multi -> numbered/flowing list
        if len(answers) == 1:
            body = answers[0][1]
        else:
            body = "\n".join(
                f"{j + 1}. {t}" for j, (_, t, _) in enumerate(answers))

        self.state.observe_assistant(body)
        return {
            "response": body,
            "language": lang,
            "subquestions": [{"text": q["text"], "intent": q["intent"],
                              "status": s} for q, _, s in answers],
            "coverage": tracker.coverage(),
            "context": self.state.prompt_context(),
        }
