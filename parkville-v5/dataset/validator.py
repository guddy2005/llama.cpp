"""JSONL dataset validation: schema, dedup, language, category labels.

Input rows: {"messages":[{role,content},...]}
Output adds per-row metadata fields (underscore-prefixed, stripped before
training): _lang, _category, _n_questions, _turns, _hash.
"""
import hashlib
import json
import re
from pathlib import Path

DEV = re.compile(r"[ऀ-ॿ]")
RO_WORDS = re.compile(
    r"\b(hai|hain|kya|ka|ki|ke|mein|kitna|chahiye|nahi|aur|wala|liye|"
    r"batao|bataiye|thik|acha|accha|karein|kya hai|kitne|kitni)\b", re.I)
QWORD_START = re.compile(
    r"(?:^|[.!?]\s+|[,;]\s+)(what|where|when|why|how|which|who|whose|"
    r"कहाँ|कब|क्यों|कैसे|कितना|कितने|कितनी|क्या|kya|kahan|kab|kyun|kaise|"
    r"kitna|kitne|kitni|which|batao|bataiye|tell me|bataiye na)\b", re.I)


def count_questions(text: str) -> int:
    """Count real questions: '?'-terminated segments plus question-word
    segments in unpunctuated compound messages."""
    text = text.strip()
    if not text:
        return 0
    n = text.count("?")
    # segments after '?' or '.' that start with a question word
    parts = re.split(r"[?？]+", text)
    tail_questions = 0
    for p in parts[1:]:
        p = p.strip()
        if p and QWORD_START.search(p):
            tail_questions += 1
    # no '?' at all: count question-word clause starts
    if n == 0:
        return len(QWORD_START.findall(text)) or (1 if text else 0)
    return max(n + tail_questions, 1)

CATEGORIES = [
    "greeting", "identity", "company", "location", "config",
    "price", "loan", "possession", "booking", "sitevisit", "docs",
    "amenities", "schools", "healthcare", "society_rules", "pets",
    "investment", "connectivity", "weather", "chitchat", "multiq",
    "multiturn", "sales", "objection", "handover", "other",
]

CATEGORY_KEYWORDS = [
    ("multiq", None),  # detected by question count, handled separately
    ("multiturn", None),
    ("greeting", ["hi", "hello", "hey", "namaste", "नमस्ते", "हैलो", "शुभ",
                  "good morning", "good evening", "bye", "thank", "धन्यवाद",
                  "shukriya"]),
    ("identity", ["who are you", "aap kaun", "aapka naam", "your name",
                  "assistant", "ai ho"]),
    ("price", ["price", "kitna", "cost", "keemat", "कीमत", "दाम", "lakh",
               "expensive", "offer", "discount", "ऑफर", "छूट", "rate"]),
    ("loan", ["loan", "emi", "finance", "mortgage", "लोन"]),
    ("possession", ["possession", "handover", "तारीख", "ready", "construction",
                    "occupancy", "completion", "kab milega"]),
    ("booking", ["book", "booking", "reserve", "allotment", "agreement",
                 "registration", "बुक", "बुकिंग", "registration"]),
    ("sitevisit", ["site visit", "visit", "विज़िट", "floor plan", "demo"]),
    ("docs", ["document", "papers", "kyc", "दस्तावेज", "कागज़ात"]),
    ("amenities", ["amenit", "club", "golf", "pool", "gym", "clubhouse",
                   "temple", "garden", "sports", "swimming", "playground",
                   "jogging", "yoga", "badminton", "cricket", "library",
                   "party", "event", "coworking", "rooftop", "spa", "salon"]),
    ("schools", ["school", "orchids", "thriveni academy", "स्कूल", "playschool",
                 "day care", "tuition", "college", "university"]),
    ("healthcare", ["hospital", "parvathy", "doctor", "clinic", "pharmacy",
                    "diagnostic", "मेडिकल"]),
    ("society_rules", ["maintenance", "society", "rules", "bylaws", "tenant",
                       "transfer", "resale", "मेंटेनेंस", "नियम"]),
    ("pets", ["pet", "dog", "cat", "पेट", "कुत्ता", "बिल्ली"]),
    ("investment", ["invest", "rental", "yield", "returns", "appreciation",
                    "निवेश", "रिटर्न", "rent"]),
    ("connectivity", ["metro", "railway", "train", "station", "connectivity",
                      "transport", "airport", "bus", "road", "मेट्रो", "रेल",
                      "स्टेशन", "distance", "jobs", "salary", "company", "mnc",
                      "factory", "sez", "corridor", "population", "लोग",
                      "निवासी"]),
    ("location", ["kahan", "where", "located", "location", "oragadam",
                  "thriveni", "daimler", "address", "kaha", "पता"]),
    ("config", ["bhk", "bedroom", "bedrooms", "3bhk", "2bhk", "floors",
                "manzil", "tower", "टावर", "फ्लैट", "homes", "flats",
                "smartfit", "vastu", "minmax", "layout", "balcony",
                "guest room", "size", "sq ft", "sqft", "carpet", "area"]),
    ("company", ["house of hiranandani", "developer", "builder", "company",
                 "history", "who", "कंपनी", "builder"]),
    ("weather", ["mausam", "weather", "मौसम", "barish", "बारिश"]),
    ("chitchat", ["joke", "news", "kal", "ai", "human", "assistant",
                  "call back", "number", "phone", "contact"]),
    ("sales", ["family", "requirement", "budget", "discovery", "prefer",
               "looking for", "shift", "plan"]),
    ("objection", ["but", "however", "worry", "concern", "afraid", "risk",
                   "not sure", "doubt", "expensive", "far"]),
    ("handover", ["handover", "delivery", "possession", "ready", "तारीख"]),
]


def detect_language(text: str) -> str:
    if DEV.search(text):
        return "hi-dev"
    if RO_WORDS.search(text):
        return "hi-ro"
    return "en"


def classify_category(messages: list[dict]) -> str:
    conv = [m for m in messages if m.get("role") in ("user", "assistant")]
    if sum(1 for m in conv if m.get("role") == "user") > 1:
        return "multiturn"
    users = [m["content"] for m in messages if m.get("role") == "user"]
    user = users[0] if users else ""
    all_u = " ".join(users)
    if count_questions(all_u) >= 2:
        return "multiq"
    hay = user.lower()
    for cat, kws in CATEGORY_KEYWORDS:
        if kws is None:
            continue
        if any(k in hay for k in kws):
            return cat
    return "other"


def row_hash(messages: list[dict]) -> str:
    norm = " ".join(m["content"].lower().strip() for m in messages)
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def validate_row(obj) -> list[str]:
    errs = []
    if not isinstance(obj, dict) or "messages" not in obj:
        return ["missing messages"]
    msgs = obj["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        return ["messages must have >=2 entries"]
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in \
                ("system", "user", "assistant") \
                or not isinstance(m.get("content"), str) \
                or not m["content"].strip():
            errs.append("bad message entry")
            break
    if errs:
        return errs
    conv = [m for m in msgs if m["role"] in ("user", "assistant")]
    if len(conv) < 2 or conv[0]["role"] != "user" \
            or conv[-1]["role"] != "assistant":
        errs.append("conversation must start with user and end with assistant")
    return errs


def process_file(in_path: str, out_path: str) -> dict:
    seen = set()
    stats = {"in": 0, "out": 0, "dup": 0, "invalid": 0,
             "lang": {}, "cat": {}}
    with open(in_path, encoding="utf-8") as fi, \
            open(out_path, "w", encoding="utf-8") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            stats["in"] += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid"] += 1
                continue
            errs = validate_row(obj)
            if errs:
                stats["invalid"] += 1
                continue
            h = row_hash(obj["messages"])
            if h in seen:
                stats["dup"] += 1
                continue
            seen.add(h)
            all_text = " ".join(m["content"] for m in obj["messages"])
            obj["_lang"] = detect_language(all_text)
            obj["_category"] = classify_category(obj["messages"])
            users = [m["content"] for m in obj["messages"]
                     if m.get("role") == "user"]
            obj["_n_questions"] = count_questions(" ".join(users))
            obj["_turns"] = sum(1 for m in obj["messages"]
                                if m.get("role") == "user")
            obj["_hash"] = h
            fo.write(json.dumps(obj, ensure_ascii=False) + "\n")
            stats["out"] += 1
            stats["lang"][obj["_lang"]] = stats["lang"].get(obj["_lang"], 0) + 1
            c = obj["_category"]
            stats["cat"][c] = stats["cat"].get(c, 0) + 1
    return stats


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    a = ap.parse_args()
    print(json.dumps(process_file(a.input, a.output), indent=2, ensure_ascii=False))
