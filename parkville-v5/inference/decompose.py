"""Multi-question decomposition + coverage tracking.

Splits compound customer messages into sub-questions, classifies intent,
and tracks which sub-questions got answered / clarified / marked unknown.
Rule-based first (fast, deterministic); LLM fallback optional later.
"""
import re

# clause boundaries: '?' always splits; ','/';' split only when the next
# clause starts with a question word or contains one early
QWORD = re.compile(
    r"(what|where|when|why|how|which|who|whose|can|could|is|are|does|do|"
    r"will|would|कहाँ|कब|क्यों|कैसे|कितना|कितने|कितनी|क्या|kya|kahan|kab|"
    r"kyun|kaise|kitna|kitne|kitni|hai|hain|batao|bataiye|tell|show|"
    r"mujhe|please|batao na)", re.I)

# strong question markers - bare 'hai/hain/is/are' don't count, so a
# trailing fragment like 'project hai' can't become its own sub-question
QSTRONG = re.compile(
    r"(what|where|when|why|how|which|who|whose|can|could|should|would|"
    r"will|क्या|क्य|कहाँ|कब|क्यों|कैसे|कितना|कितने|कितनी|kya|kahan|kab|"
    r"kyun|kaise|kitna|kitne|kitni|batao|bataiye|bataye|tell|show|"
    r"mujhe|please)", re.I)

INTENT_KEYWORDS = [
    ("price", ["price", "cost", "kitna", "keemat", "कीमत", "दाम", "lakh",
               "budget"]),
    ("location", ["where", "located", "location", "kahan", "kaha", "oragadam",
                  "distance", "पास", "address"]),
    ("config", ["bhk", "bedroom", "size", "sq ft", "carpet", "flats",
                "configuration", "floor", "tower", "vastu"]),
    ("amenities", ["amenit", "gym", "pool", "club", "swimming", "sports",
                   "playground", "garden", "temple"]),
    ("booking", ["book", "booking", "reserve", "allotment", "registration",
                 "बुक"]),
    ("possession", ["possession", "handover", "ready", "तारीख", "when will"]),
    ("loan", ["loan", "emi", "finance", "लोन"]),
    ("schools", ["school", "college", "स्कूल"]),
    ("healthcare", ["hospital", "doctor", "clinic", "मेडिकल"]),
    ("connectivity", ["metro", "station", "train", "airport", "bus", "road",
                      "मेट्रो", "रेल"]),
    ("investment", ["invest", "rent", "yield", "returns", "निवेश"]),
    ("documents", ["document", "papers", "kyc", "दस्तावेज"]),
    ("pets", ["pet", "dog", "cat", "पेट", "कुत्ता"]),
    ("rules", ["maintenance", "society", "rules", "tenant", "resale",
               "मेंटेनेंस", "नियम"]),
    ("sitevisit", ["visit", "विज़िट", "see", "floor plan"]),
    ("weather", ["weather", "मौसम", "बारिश"]),
]


def split_questions(text: str) -> list[str]:
    """Return list of sub-question strings (>=1)."""
    text = text.strip()
    if not text:
        return []
    # split on ? keeping delimiters out
    raw = [p.strip(" ?.،,;:") for p in re.split(r"[?？]+", text) if p.strip(" ?.،,;:")]
    if len(raw) <= 1:
        # try comma/and-split when clauses carry question words
        parts = re.split(r"[,;،]\s+|\s+(?:aur|and|or|ya|lekin|but|phir|then|"
                         r"also|bhi|uske|isko|uska|iska)\s+", text, flags=re.I)
        parts = [p.strip(" .,") for p in parts if p.strip(" .,")]
        # split only when EVERY part is a real question - otherwise
        # fragments like "1", "2", "or 3 BHK" become fake sub-questions
        if len(parts) > 1 and all(QWORD.search(p) for p in parts):
            # merge back weak trailing fragments ("... aur project hai"
            # must not split into "project hai")
            merged = []
            for p in parts:
                if (merged and len(p.split()) < 3
                        and not QSTRONG.search(p)):
                    merged[-1] += " " + p
                else:
                    merged.append(p)
            return merged
        return [text]
    # '?' split: merge trailing non-question fragments into previous
    out = []
    for p in raw:
        if out and not QWORD.search(p) and len(p.split()) <= 4:
            out[-1] += " " + p
        else:
            out.append(p)
    return out or [text]


def classify_intent(question: str) -> str:
    q = question.lower()
    for intent, kws in INTENT_KEYWORDS:
        if any(k in q for k in kws):
            return intent
    return "general"


def decompose(text: str) -> list[dict]:
    """Full decomposition: [{text, intent}] for every sub-question."""
    return [{"text": q, "intent": classify_intent(q)}
            for q in split_questions(text)]


class CoverageTracker:
    """Tracks per-sub-question status across a conversation."""

    STATUSES = ("pending", "answered", "clarified", "unknown", "declined")

    def __init__(self):
        self.items: list[dict] = []

    def add_questions(self, user_text: str):
        for q in decompose(user_text):
            self.items.append({**q, "status": "pending"})

    def mark(self, idx: int, status: str):
        if 0 <= idx < len(self.items) and status in self.STATUSES:
            self.items[idx]["status"] = status

    def mark_by_intent(self, intent: str, status: str):
        for it in self.items:
            if it["intent"] == intent and it["status"] == "pending":
                it["status"] = status

    def coverage(self) -> dict:
        total = len(self.items)
        done = sum(1 for i in self.items if i["status"] != "pending")
        return {"total": total, "resolved": done,
                "coverage": round(done / total, 3) if total else 1.0,
                "items": self.items}
