"""Shared record schema for ingested knowledge.

Every record carries provenance so facts can be re-verified and cited.
"""
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import hashlib
import json


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def content_id(url: str, text: str) -> str:
    return hashlib.sha256(f"{url}|{text[:500]}".encode()).hexdigest()[:16]


@dataclass
class KnowledgeRecord:
    id: str
    source_url: str
    page_title: str = ""
    project: str = ""          # detected project name, "" if general/company
    category: str = ""         # company|project|community|amenity|location|...
    content: str = ""
    content_type: str = "page" # page|pdf|faq
    language: str = "en"
    fetched_at: str = field(default_factory=utcnow)
    verified_at: str = ""
    data_version: str = "v1"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "KnowledgeRecord":
        d = json.loads(line)
        return KnowledgeRecord(**{k: d.get(k, "") for k in
                                  ("id", "source_url", "page_title", "project",
                                   "category", "content", "content_type",
                                   "language", "fetched_at", "verified_at",
                                   "data_version")})
