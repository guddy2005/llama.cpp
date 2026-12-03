"""Central configuration for the Parkville agent.

Loads variables from the repo-root .env via pydantic-settings. Database
credentials and the LLM endpoint live only here - never in source.

Usage:
    from config.settings import get_settings
    settings = get_settings()
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# .env sits at the repository root (two levels above parkville/config/).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _REPO_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE), env_file_encoding="utf-8",
        extra="ignore", case_sensitive=False)

    # app
    app_name: str = "Parkville AI Agent"
    app_env: str = "development"
    debug: bool = True

    # database (canonical names; MYSQL_* still accepted as aliases below)
    db_host: str = ""
    db_port: int = 3306
    db_name: str = ""
    db_user: str = ""
    db_password: str = ""

    # llama.cpp server (OpenAI-compatible endpoint)
    llm_base_url: str = "http://127.0.0.1:9931"
    llm_model: str = "qwen3.5-2b"
    llm_timeout: float = 120.0

    # agent tuning
    max_history_turns: int = 8
    max_response_tokens: int = 128

    # asset paths (relative to repo root unless absolute)
    knowledge_base_path: str = "parkville/knowledge_base/kb.json"
    sales_script_path: str = "parkville/config/sales_script.json"

    # legacy aliases used by memory.repository (MYSQL_*)
    mysql_host: str = ""
    mysql_port: int = 3306
    mysql_user: str = ""
    mysql_password: str = ""
    mysql_database: str = ""

    @field_validator("llm_timeout", "db_port", "mysql_port",
                     "max_history_turns", "max_response_tokens",
                     mode="before")
    @classmethod
    def _empty_to_default(cls, v, info):
        if v in ("", None):
            return {
                "db_port": 3306, "mysql_port": 3306, "llm_timeout": 120.0,
                "max_history_turns": 8, "max_response_tokens": 128,
            }[info.field_name]
        return v

    # -- derived helpers -------------------------------------------------

    @property
    def effective_db_host(self) -> str:
        return self.db_host or self.mysql_host

    @property
    def effective_db_port(self) -> int:
        return self.db_port or self.mysql_port

    @property
    def effective_db_name(self) -> str:
        return self.db_name or self.mysql_database

    @property
    def effective_db_user(self) -> str:
        return self.db_user or self.mysql_user

    @property
    def effective_db_password(self) -> str:
        return self.db_password or self.mysql_password

    @property
    def db_configured(self) -> bool:
        return bool(self.effective_db_host and self.effective_db_name
                    and self.effective_db_user)

    def kb_path(self) -> Path:
        return _resolve(self.knowledge_base_path)

    def script_path(self) -> Path:
        return _resolve(self.sales_script_path)

    def missing_required(self) -> list[str]:
        """Non-empty required fields that are unset."""
        missing = []
        if not self.effective_db_host:
            missing.append("DB_HOST")
        if not self.effective_db_name:
            missing.append("DB_NAME")
        if not self.effective_db_user:
            missing.append("DB_USER")
        return missing


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


@lru_cache
def get_settings() -> Settings:
    return Settings()


def check_llm_health(base_url: str | None = None,
                     timeout: float | None = None) -> dict:
    """Probe the llama-server. Tries /health, falls back to /v1/models.

    Returns {"ok": bool, "model": str|None, "error": str}. Never raises.
    """
    import json
    import urllib.error
    import urllib.request

    s = get_settings()
    base = (base_url or s.llm_base_url).rstrip("/")
    timeout = timeout if timeout is not None else s.llm_timeout
    result = {"ok": False, "url": base, "model": None, "error": ""}

    for path in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(base + path, method="GET")
            with urllib.request.urlopen(req, timeout=min(timeout, 10)) as resp:
                body = resp.read().decode("utf-8", "replace")
            result["ok"] = True
            if path == "/v1/models":
                try:
                    data = json.loads(body)
                    models = data.get("data", [])
                    result["model"] = models[0].get("id") if models else None
                except ValueError:
                    pass
            return result
        except urllib.error.HTTPError as exc:
            # /health may 404 on older servers; try next endpoint
            result["error"] = f"HTTP {exc.code} on {path}"
        except Exception as exc:
            result["error"] = f"{path}: {str(exc)[:200]}"
    return result
