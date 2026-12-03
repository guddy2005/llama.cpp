"""Session persistence: in-memory store and MySQL store.

MySQLRepository is used only when MYSQL_HOST is configured. Tables are
created lazily with CREATE TABLE IF NOT EXISTS, so no migration step is
required. All list/dict fields are stored as JSON text.
"""

import json
import os
import uuid
from typing import Protocol

from .models import ChatTurn, SessionState


def _env_first(*names: str, default: str = "") -> str:
    """First non-empty environment variable among `names`."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _state_to_row(state: SessionState) -> dict:
    return {
        "session_id": state.session_id,
        "stage": state.stage,
        "last_intent": state.last_intent,
        "last_topic": state.last_topic,
        "pending_goal": state.pending_goal,
        "entities": json.dumps(state.entities, ensure_ascii=False),
        "preferences": json.dumps(state.preferences, ensure_ascii=False),
        "objections": json.dumps(state.objections, ensure_ascii=False),
        "created_at": state.created_at,
        "updated_at": state.updated_at,
    }


def _loads(value, default):
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class SessionRepository(Protocol):
    def load(self, session_id: str) -> SessionState | None: ...
    def save(self, state: SessionState) -> None: ...
    def append_message(self, session_id: str, role: str,
                       content: str) -> None: ...
    def list_messages(self, session_id: str,
                      limit: int = 50) -> list[ChatTurn]: ...
    def log_conversation(self, session_id: str, user_message: str,
                         assistant_response: str, intent: str = "",
                         stage: str = "") -> None: ...


class InMemoryRepository:
    """Process-local store. Used for tests and as a fallback."""

    def __init__(self):
        self._states: dict[str, SessionState] = {}
        self._messages: dict[str, list[ChatTurn]] = {}
        self.conversations: list[dict] = []

    def load(self, session_id: str) -> SessionState | None:
        return self._states.get(session_id)

    def save(self, state: SessionState) -> None:
        self._states[state.session_id] = state
        self._messages.setdefault(state.session_id, [])

    def append_message(self, session_id: str, role: str,
                       content: str) -> None:
        self._messages.setdefault(session_id, []).append(
            ChatTurn(role=role, content=content))

    def list_messages(self, session_id: str,
                      limit: int = 50) -> list[ChatTurn]:
        return self._messages.get(session_id, [])[-limit:]

    def log_conversation(self, session_id: str, user_message: str,
                         assistant_response: str, intent: str = "",
                         stage: str = "") -> None:
        self.conversations.append({
            "session_id": session_id, "user_message": user_message,
            "assistant_response": assistant_response, "intent": intent,
            "conversation_stage": stage})


class MySQLRepository:
    """Persistent store backed by MySQL via PyMySQL.

    Connection settings come from DB_* environment variables (canonical)
    or the legacy MYSQL_* names. Tables are created lazily with
    CREATE TABLE IF NOT EXISTS - existing data is never touched.
    """

    _SCHEMA = (
        """CREATE TABLE IF NOT EXISTS agent_sessions (
            session_id VARCHAR(64) PRIMARY KEY,
            stage VARCHAR(32) NOT NULL DEFAULT 'opening',
            last_intent VARCHAR(64) NOT NULL DEFAULT '',
            last_topic VARCHAR(128) NOT NULL DEFAULT '',
            pending_goal VARCHAR(128) NOT NULL DEFAULT '',
            entities JSON NULL,
            preferences JSON NULL,
            objections JSON NULL,
            created_at DATETIME(6) NOT NULL,
            updated_at DATETIME(6) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
        """CREATE TABLE IF NOT EXISTS agent_messages (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            role VARCHAR(16) NOT NULL,
            content TEXT NOT NULL,
            created_at DATETIME(6) NOT NULL,
            INDEX idx_session (session_id, id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
        """CREATE TABLE IF NOT EXISTS conversations (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL,
            user_message TEXT NOT NULL,
            assistant_response TEXT NOT NULL,
            intent VARCHAR(64) NOT NULL DEFAULT '',
            conversation_stage VARCHAR(32) NOT NULL DEFAULT '',
            created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
            INDEX idx_session (session_id)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    )

    _REQUIRED_TABLES = ("agent_sessions", "agent_messages", "conversations")

    def __init__(self, host: str | None = None, port: int | None = None,
                 user: str | None = None, password: str | None = None,
                 database: str | None = None):
        env_host, env_port, env_user, env_pass, env_db = _db_params()
        self._host = host or env_host
        self._port = int(port or env_port)
        self._user = user or env_user
        self._password = password if password is not None else env_pass
        self._database = database or env_db
        self._conn = None
        self._ensure_schema()

    @property
    def enabled(self) -> bool:
        return bool(self._host and self._database and self._user)

    def _connect(self):
        import pymysql  # imported lazily so the module works without it
        return pymysql.connect(
            host=self._host, port=self._port, user=self._user,
            password=self._password, database=self._database,
            charset="utf8mb4", autocommit=True,
            cursorclass=pymysql.cursors.DictCursor)

    def _ensure_schema(self) -> None:
        if not self.enabled:
            return
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                for stmt in self._SCHEMA:
                    cur.execute(stmt)
        finally:
            conn.close()

    def _execute(self, sql: str, args=()):
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, args)
                return cur.fetchall() if cur.description else []
        finally:
            conn.close()

    def _execute_one(self, sql: str, args=()):
        rows = self._execute(sql, args)
        return rows[0] if rows else None

    def load(self, session_id: str) -> SessionState | None:
        row = self._execute_one(
            "SELECT * FROM agent_sessions WHERE session_id = %s", (session_id,))
        if row is None:
            return None
        history = [
            ChatTurn(role=m["role"], content=m["content"],
                     created_at=m["created_at"])
            for m in self._execute(
                "SELECT role, content, created_at FROM agent_messages "
                "WHERE session_id = %s ORDER BY id LIMIT 50", (session_id,))
        ]
        return SessionState(
            session_id=row["session_id"], stage=row["stage"],
            last_intent=row["last_intent"], last_topic=row["last_topic"],
            pending_goal=row["pending_goal"],
            entities=_loads(row.get("entities"), {}),
            preferences=_loads(row.get("preferences"), []),
            objections=_loads(row.get("objections"), []),
            history=history,
            created_at=row["created_at"], updated_at=row["updated_at"])

    def save(self, state: SessionState) -> None:
        row = _state_to_row(state)
        self._execute(
            "INSERT INTO agent_sessions (session_id, stage, last_intent, "
            "last_topic, pending_goal, entities, preferences, objections, "
            "created_at, updated_at) VALUES (%(session_id)s, %(stage)s, "
            "%(last_intent)s, %(last_topic)s, %(pending_goal)s, "
            "%(entities)s, %(preferences)s, %(objections)s, %(created_at)s, "
            "%(updated_at)s) ON DUPLICATE KEY UPDATE stage = %(stage)s, "
            "last_intent = %(last_intent)s, last_topic = %(last_topic)s, "
            "pending_goal = %(pending_goal)s, entities = %(entities)s, "
            "preferences = %(preferences)s, objections = %(objections)s, "
            "updated_at = %(updated_at)s", row)

    def append_message(self, session_id: str, role: str,
                       content: str) -> None:
        self._execute(
            "INSERT INTO agent_messages (session_id, role, content, "
            "created_at) VALUES (%s, %s, %s, UTC_TIMESTAMP(6))",
            (session_id, role, content))

    def list_messages(self, session_id: str,
                      limit: int = 50) -> list[ChatTurn]:
        rows = self._execute(
            "SELECT role, content, created_at FROM agent_messages "
            "WHERE session_id = %s ORDER BY id DESC LIMIT %s",
            (session_id, limit))
        return [ChatTurn(role=r["role"], content=r["content"],
                         created_at=r["created_at"])
                for r in reversed(rows)]

    def log_conversation(self, session_id: str, user_message: str,
                         assistant_response: str, intent: str = "",
                         stage: str = "") -> None:
        self._execute(
            "INSERT INTO conversations (session_id, user_message, "
            "assistant_response, intent, conversation_stage, created_at) "
            "VALUES (%s, %s, %s, %s, %s, UTC_TIMESTAMP(6))",
            (session_id, user_message, assistant_response, intent, stage))

    def check_health(self) -> dict:
        """Verify connectivity and that required tables exist."""
        result = {"ok": False, "database": self._database,
                  "tables": {}, "error": ""}
        try:
            rows = self._execute(
                "SELECT 1 AS ok")
            result["ok"] = bool(rows)
            tables = {
                r["Tables_in_" + self._database]
                if "Tables_in_" + self._database in r else
                list(r.values())[0]
                for r in self._execute("SHOW TABLES")
            }
            for t in self._REQUIRED_TABLES:
                result["tables"][t] = t in tables
            result["ok"] = result["ok"] and all(result["tables"].values())
        except Exception as exc:  # connection or query failure
            result["error"] = str(exc)[:300]
        return result


def _settings_db_params():
    """DB params from centralized settings (.env-aware), or None."""
    try:
        try:
            from config.settings import get_settings
        except ImportError:
            from ..config.settings import get_settings  # type: ignore
        s = get_settings()
        if s.effective_db_host and s.effective_db_name:
            return (s.effective_db_host, s.effective_db_port,
                    s.effective_db_user, s.effective_db_password,
                    s.effective_db_name)
    except Exception:
        pass
    return None


def _db_params():
    """(host, port, user, password, database) from settings or env."""
    params = _settings_db_params()
    if params:
        return params
    return (_env_first("DB_HOST", "MYSQL_HOST"),
            int(_env_first("DB_PORT", "MYSQL_PORT", default="3306")),
            _env_first("DB_USER", "MYSQL_USER"),
            _env_first("DB_PASSWORD", "MYSQL_PASSWORD"),
            _env_first("DB_NAME", "MYSQL_DATABASE"))


def mysql_configured() -> bool:
    host, _port, _user, _password, name = _db_params()
    return bool(host and name)


def create_repository() -> SessionRepository:
    """Pick the persistent store when MySQL is configured, else memory.

    If MySQL is configured but unreachable/misconfigured, fall back to
    in-memory so the agent still serves requests.
    """
    if mysql_configured():
        try:
            host, port, user, password, name = _db_params()
            return MySQLRepository(host=host, port=port, user=user,
                                   password=password, database=name)
        except Exception:
            pass
    return InMemoryRepository()


def check_database() -> dict:
    """Health probe for the configured database.

    Returns {"ok": bool, "configured": bool, ...}; never raises.
    """
    if not mysql_configured():
        return {"ok": False, "configured": False,
                "error": "DB_HOST/DB_NAME not configured"}
    try:
        repo = MySQLRepository()
        if not repo.enabled:
            return {"ok": False, "configured": False,
                    "error": "incomplete DB credentials"}
        return {"configured": True, **repo.check_health()}
    except Exception as exc:
        return {"ok": False, "configured": True,
                "error": str(exc)[:300]}


def new_session_id() -> str:
    return uuid.uuid4().hex
