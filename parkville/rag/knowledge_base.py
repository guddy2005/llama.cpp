import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FAQ:
    question: str
    answer: str
    entry_id: str = ""
    category: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    source: str = ""

    @property
    def text(self) -> str:
        return f"{self.question}\n{self.answer}"

    @property
    def match_text(self) -> str:
        """Text used for retrieval matching: question + aliases."""
        parts = [self.question, *self.aliases]
        return " ".join(parts)


def _entry_to_faq(entry: dict) -> FAQ:
    if "question" not in entry or "answer" not in entry:
        raise ValueError(f"knowledge base entry missing question/answer: {entry!r}")
    return FAQ(
        question=entry["question"],
        answer=entry["answer"],
        entry_id=entry.get("id", ""),
        category=entry.get("category", ""),
        aliases=tuple(entry.get("aliases", ())),
        source=entry.get("source", ""),
    )


def load_faqs(path: str | Path) -> list[FAQ]:
    """Load the knowledge base.

    Accepts both formats:
      - flat list of {"question", "answer"} (legacy faqs.json)
      - list of structured entries with id/category/aliases/source (kb.json)
      - {"entries": [...], ...} wrapper object
    """
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("entries", [])
    return [_entry_to_faq(e) for e in data]
