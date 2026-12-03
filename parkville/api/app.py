"""HTTP API layer for Parkville.

Thin wrapper: request validation, one call into either the legacy
ParkvilleAssistant or the new ParkvilleAgent orchestrator, JSON response
shaping. No retrieval, prompt, or generation logic lives here.
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from ..agent.orchestrator import AgentConfig, ParkvilleAgent
    from ..config.settings import check_llm_health, get_settings
    from ..memory.repository import check_database
    from ..rag.client import ParkvilleAssistant
except ImportError:  # imported as top-level `api` package (tests, scripts)
    from agent.orchestrator import AgentConfig, ParkvilleAgent
    from config.settings import check_llm_health, get_settings
    from memory.repository import check_database
    from rag.client import ParkvilleAssistant


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None


def _default_agent() -> ParkvilleAgent:
    """Build the orchestrator from centralized settings."""
    s = get_settings()
    config = AgentConfig(
        faqs_path=str(s.kb_path()),
        sales_script_path=str(s.script_path()),
        server_url=s.llm_base_url,
        timeout_seconds=s.llm_timeout,
        max_tokens=s.max_response_tokens,
        history_limit=s.max_history_turns,
    )
    return ParkvilleAgent(config)


def create_app(assistant: ParkvilleAssistant | None = None,
               agent: ParkvilleAgent | None = None) -> FastAPI:
    app = FastAPI(title="Parkville Assistant API")

    if agent is None and assistant is None:
        agent = _default_agent()
    legacy_assistant = agent is None

    @app.get("/api/health")
    def health():
        s = get_settings()
        return {
            "success": True,
            "app": s.app_name,
            "env": s.app_env,
            "config_warnings": s.missing_required(),
            "llm": check_llm_health(),
            "db": check_database(),
        }

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        question = req.question.strip()
        if not question:
            return JSONResponse(
                status_code=400,
                content={"success": False, "error": "question must not be empty"},
            )

        try:
            if legacy_assistant:
                answer = assistant.answer(question)
                return {"success": True, "answer": answer}

            reply = agent.respond(req.session_id, question)
        except Exception:
            return JSONResponse(
                status_code=500,
                content={"success": False, "error": "internal server error"},
            )
        return {
            "success": True,
            "answer": reply.answer,
            "session_id": reply.session_id,
        }

    return app


app = create_app()
