"""Structured extraction: project detection, categorization, language.

Parkville gets its own category so it can be weighted separately in
dataset mixing and retrieval.
"""
import re
from .metadata import KnowledgeRecord, content_id

PARKVILLE = re.compile(r"park\s*ville|parkvilla", re.I)
PROJECT_HINT = re.compile(
    r"(project|residences|residence|tower|enclave|county|heights|"
    r"greens|greens|orchid|oasis|regalia|soho|soho|mart|business park)",
    re.I)

CATEGORY_KEYWORDS = [
    ("company", ["about", "who we are", "history", "leadership", "philosophy",
                 "sustainability", "company", "group"]),
    ("project", ["project", "residence", "tower", "enclave", "floor plan",
                 "configuration", "bhk", "amenit", "possession", "handover"]),
    ("community", ["community", "neighbourhood", "neighborhood", "township",
                   "city", "district"]),
    ("location", ["location", "connectivity", "transport", "metro", "airport",
                  "road", "distance", "nearby"]),
    ("commercial", ["commercial", "office", "retail", "business", "mall",
                    "it park", "sez"]),
]


def detect_project(title: str, content: str) -> str:
    text = f"{title} {content[:2000]}"
    if PARKVILLE.search(text):
        return "Parkville"
    # generic: capitalized multi-word names near project keywords
    m = re.search(r"([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\s+"
                  r"(?:Project|Residences|Tower|Enclave|County|Heights|"
                  r"Greens|Oasis|Regalia|Orchid)", text)
    return m.group(1).strip() if m else ""


def categorize(url: str, title: str, content: str) -> str:
    if PARKVILLE.search(f"{url} {title} {content[:1500]}"):
        return "parkville"
    hay = f"{url} {title} {content[:2000]}".lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if any(k in hay for k in kws):
            return cat
    return "general"


def detect_language(text: str) -> str:
    if re.search(r"[ऀ-ॿ]", text):
        return "hi-dev"
    if re.search(r"\b(hai|hain|kya|ka|ki|ke|mein|kitna|chahiye|nahi|aur|wala|"
                 r"liye|batao|hai na|thik)\b", text.lower()):
        return "hi-ro"
    return "en"


def to_record(url: str, cleaned: dict, data_version: str = "v1") -> KnowledgeRecord:
    project = detect_project(cleaned["title"], cleaned["content"])
    category = categorize(url, cleaned["title"], cleaned["content"])
    lang = detect_language(cleaned["title"] + " " + cleaned["content"][:500])
    rec = KnowledgeRecord(
        id=content_id(url, cleaned["content"]),
        source_url=url,
        page_title=cleaned["title"],
        project=project,
        category=category,
        content=cleaned["content"],
        language=lang,
        data_version=data_version,
    )
    return rec
