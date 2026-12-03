"""Tests for the Parkville agent intelligence layer.

Covers orchestrator, memory, knowledge and sales engines with fake LLM
clients - no model server or MySQL needed.

Run: python -m pytest parkville/tests/test_agent.py
  or: python parkville/tests/test_agent.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.decision_schema import AgentDecision, decision_from_mapping
from agent.orchestrator import AgentConfig, LlmIntentClassifier, ParkvilleAgent
from agent.response_generator import ResponseGenerator
from api.app import create_app
from knowledge.knowledge_engine import KnowledgeEngine
from memory.memory_engine import MemoryEngine
from memory.repository import InMemoryRepository, create_repository, mysql_configured
from sales.sales_engine import SalesEngine

PARKVILLE_DIR = Path(__file__).resolve().parents[1]
FAKE_REPLY = "Sure, here is a helpful reply."
FALLBACK = ("Thank you for your query! I've noted your question, and our "
            "team will contact you shortly")


class FakeClient:
    """Stands in for LlamaServerClient; records prompts, returns text."""

    def __init__(self, text=FAKE_REPLY):
        self.text = text
        self.calls = []

    def chat(self, messages, temperature, max_tokens, repeat_penalty=1.0):
        self.calls.append({
            "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "repeat_penalty": repeat_penalty,
        })
        return self.text


def make_agent(client=None, session_repo=None, **config_overrides):
    client = client or FakeClient()
    config = AgentConfig(use_llm_classifier=False, **config_overrides)
    memory = MemoryEngine(session_repo or InMemoryRepository())
    generator = ResponseGenerator(client=client)
    agent = ParkvilleAgent(config, memory=memory, generator=generator)
    return agent, client, memory


def system_prompt_of(call):
    return call["messages"][0]["content"]


# ----------------------------------------------------------------------
# 1. greeting / opening
# ----------------------------------------------------------------------

def test_greeting_uses_template_no_llm():
    agent, client, _ = make_agent()
    reply = agent.respond(None, "hi")
    assert "Parkville" in reply.answer
    assert reply.intent == "greeting"
    assert reply.stage == "opening"
    assert client.calls == []


def test_second_greeting_does_not_repeat_full_intro():
    agent, client, _ = make_agent()
    agent.respond("s1", "hello")
    reply = agent.respond("s1", "hi")
    assert reply.intent == "greeting"
    assert reply.answer != agent.config.greeting_message


# ----------------------------------------------------------------------
# 2-5. knowledge questions
# ----------------------------------------------------------------------

def test_price_question_retrieves_pricing_facts():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "2BHK ka price kitna hai?")
    assert reply.intent == "ask_price"
    assert len(client.calls) == 1
    system = system_prompt_of(client.calls[0])
    assert "65" in system and "lakhs" in system.lower()


def test_location_question():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "Parkville kahan hai?")
    assert reply.intent == "ask_location"
    system = system_prompt_of(client.calls[0])
    assert "Oragadam" in system


def test_amenities_question():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "What amenities are there?")
    assert reply.intent == "ask_amenities"
    system = system_prompt_of(client.calls[0])
    assert "gymnasium" in system.lower() or "clubhouse" in system.lower()


def test_school_question_hinglish():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "wahan schools bhi hain?")
    assert reply.intent == "ask_schools"
    system = system_prompt_of(client.calls[0])
    assert "Orchids" in system or "Thriveni" in system


def test_hospital_question_devanagari():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "वहाँ अस्पताल है क्या?")
    assert reply.intent == "ask_hospital"
    system = system_prompt_of(client.calls[0])
    assert "Parvathy" in system


# ----------------------------------------------------------------------
# 6-8. objections and hesitation
# ----------------------------------------------------------------------

def test_price_objection_uses_sales_guidance():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "Price bahut zyada hai.")
    assert reply.intent == "price_objection"
    assert reply.stage == "objection"
    system = system_prompt_of(client.calls[0])
    assert "price_objection" in system or "objection" in system.lower()


def test_hesitation_handled():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "Let me think about it.")
    assert reply.intent == "hesitation"
    system = system_prompt_of(client.calls[0])
    assert "hesitation" in system.lower() or "think" in system.lower()


def test_send_details_sets_pending_goal():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "Send me the details please")
    assert reply.intent == "send_details"
    state = agent.memory.load(reply.session_id)
    assert state.pending_goal == "customer_reviewing_details"
    assert "site visit" in state.preferences or "details" in state.preferences


def test_busy_respected_with_template():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "Abhi busy hoon")
    assert reply.intent == "busy"
    assert client.calls == []  # no LLM spent on a deferral
    state = agent.memory.load(reply.session_id)
    assert state.pending_goal == "resume_conversation"


# ----------------------------------------------------------------------
# 9-10. multi-turn and resumption
# ----------------------------------------------------------------------

def test_multiturn_context_anaphora():
    agent, client, _ = make_agent()
    agent.respond("s1", "Parkville kahan hai?")
    reply = agent.respond("s1", "aur batao")
    assert reply.intent == "general_question"
    system = system_prompt_of(client.calls[-1])
    # context terms from last topic (location) must reach retrieval
    assert "Oragadam" in system or "location" in system.lower()


def test_conversation_resumes_after_busy():
    agent, client, _ = make_agent()
    agent.respond("s1", "Hi")
    agent.respond("s1", "Abhi busy hoon")
    reply = agent.respond("s1", "Theek hai, ab price bataiye")
    assert reply.intent == "ask_price"
    assert "65" in system_prompt_of(client.calls[-1])


def test_history_is_passed_to_llm():
    agent, client, _ = make_agent()
    agent.respond("s1", "Parkville kahan hai?")
    agent.respond("s1", "schools bhi hain?")
    msgs = client.calls[-1]["messages"]
    roles = [m["role"] for m in msgs]
    assert roles.count("user") >= 2 and "assistant" in roles


# ----------------------------------------------------------------------
# 11-12. unknown + languages
# ----------------------------------------------------------------------

def test_unknown_question_safe_fallback():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "What is the capital of France?")
    assert FALLBACK.split("!")[0] in reply.answer
    assert client.calls == []  # no LLM guesswork on unknown topics


def test_hindi_price_query():
    agent, client, _ = make_agent()
    reply = agent.respond("s1", "पार्कविल की कीमत क्या है?")
    assert reply.intent == "ask_price"
    assert "65" in system_prompt_of(client.calls[0])


def test_language_hint_in_prompt():
    agent, client, _ = make_agent()
    agent.respond("s1", "parkville kahan hai?")
    user_msg = client.calls[0]["messages"][-1]["content"]
    assert "Hinglish" in user_msg


# ----------------------------------------------------------------------
# 13. session isolation
# ----------------------------------------------------------------------

def test_session_isolation():
    agent, client, memory = make_agent()
    agent.respond("alice", "My budget is around 70 lakh for a 2 BHK")
    state_b = memory.load("bob")
    assert state_b.entities == {}
    assert state_b.history == []
    # bob's greeting is a fresh opening, not a continuation
    reply = agent.respond("bob", "hi")
    assert reply.answer == agent.config.greeting_message


def test_entities_remembered_within_session():
    agent, client, memory = make_agent()
    agent.respond("s1", "I am looking for a 2 BHK with budget 70 lakh")
    state = memory.load("s1")
    assert state.entities.get("bhk") == 2
    assert state.entities.get("budget_lakh") == 70


# ----------------------------------------------------------------------
# 14. conflicting source information
# ----------------------------------------------------------------------

def test_price_conflict_detected(tmp_path):
    kb = [
        {"id": "a", "category": "pricing",
         "question": "What is the price?",
         "answer": "Starts at 65 lakhs + taxes."},
        {"id": "b", "category": "pricing",
         "question": "How much does it cost?",
         "answer": "Starting price is 57.22 lakhs."},
        {"id": "c", "category": "location",
         "question": "Where is it?", "answer": "Oragadam."},
    ]
    path = tmp_path / "kb.json"
    path.write_text(json.dumps(kb), encoding="utf-8")
    engine = KnowledgeEngine(faqs_path=path)
    kr = engine.retrieve("what is the price?")
    assert kr.conflicts, "expected a pricing conflict warning"
    assert any(r.conflict for r in kr.results)
    facts = kr.format_facts()
    assert "CONFLICT WARNING" in facts


def test_no_conflict_with_single_price_source():
    engine = KnowledgeEngine()
    kr = engine.retrieve("price of 2 bhk?")
    assert not kr.conflicts


# ----------------------------------------------------------------------
# 15. invalid / empty LLM responses
# ----------------------------------------------------------------------

def test_empty_llm_response_becomes_unavailable():
    agent, client, _ = make_agent(client=FakeClient(text="   "))
    reply = agent.respond("s1", "What amenities are there?")
    assert "unavailable" in reply.answer.lower()


def test_llm_exception_becomes_unavailable():
    class BoomClient:
        def chat(self, *a, **k):
            raise TimeoutError("timed out")

    config = AgentConfig(use_llm_classifier=False)
    agent = ParkvilleAgent(
        config, memory=MemoryEngine(InMemoryRepository()),
        generator=ResponseGenerator(client=BoomClient()))
    reply = agent.respond("s1", "What amenities are there?")
    assert "unavailable" in reply.answer.lower()


def test_classifier_invalid_json_is_ignored():
    client = FakeClient(text="not json at all")
    classifier = LlmIntentClassifier(client, max_tokens=50)
    decision = classifier.classify("hmm tell me something")
    assert decision is None


def test_decision_from_mapping_validates():
    d = decision_from_mapping('{"intent": "bogus", "confidence": "x"}')
    assert d.intent == "unknown"
    assert d.confidence == 0.0
    d2 = decision_from_mapping('{"intent": "ask_price", "knowledge_required": true}')
    assert d2.intent == "ask_price" and d2.knowledge_required
    assert decision_from_mapping("garbage").source == "fallback"
    assert decision_from_mapping(None).source == "fallback"


# ----------------------------------------------------------------------
# repository selection
# ----------------------------------------------------------------------

def test_repository_defaults_to_memory_without_mysql_env(monkeypatch):
    monkeypatch.delenv("MYSQL_HOST", raising=False)
    monkeypatch.delenv("MYSQL_DATABASE", raising=False)
    assert not mysql_configured()
    assert isinstance(create_repository(), InMemoryRepository)


def test_memory_persists_across_engine_instances():
    repo = InMemoryRepository()
    agent1, _, _ = make_agent(session_repo=repo)
    agent1.respond("s9", "I need a 3 BHK")
    agent2, _, _ = make_agent(session_repo=repo)
    state = agent2.memory.load("s9")
    assert state.entities.get("bhk") == 3


# ----------------------------------------------------------------------
# API compatibility
# ----------------------------------------------------------------------

def test_api_chat_with_agent_session():
    from fastapi.testclient import TestClient
    agent, _, _ = make_agent()
    client = TestClient(create_app(agent=agent))
    resp = client.post("/api/chat", json={"question": "hi"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["session_id"]
    # second turn reuses session
    resp2 = client.post("/api/chat",
                        json={"question": "price?", "session_id": body["session_id"]})
    assert resp2.json()["session_id"] == body["session_id"]


def test_api_legacy_assistant_still_works():
    from fastapi.testclient import TestClient

    class FakeAssistant:
        def answer(self, question):
            return "legacy answer"

    client = TestClient(create_app(assistant=FakeAssistant()))
    resp = client.post("/api/chat", json={"question": "hello"})
    assert resp.json() == {"success": True, "answer": "legacy answer"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
