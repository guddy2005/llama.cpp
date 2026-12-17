"""Build parkville_dataset.jsonl automatically from two sources:

1. data/voice_train.jsonl - human-curated persona/conversation rows
2. kb/facts.json - single source of truth for facts; questions are
   auto-generated from each fact's keywords via trilingual templates

Generated file is git-ignored - never edit it by hand. Change sources,
re-run this script.

Cleaning rules per row:
- valid JSON with system/user/assistant messages
- assistant reply <= 22 words
- no price-like tokens (lakh, crore, rs, %, rupee)
- no replacement chars or garbled tokens
- user Devanagari <=> assistant Devanagari script match
- dedupe by normalized user prompt

After building, the file is re-validated line by line; any corrupt row
fails the build so a bad dataset never reaches training.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SRC = Path(os.environ.get("VOICE_TRAIN", HERE / "data" / "voice_train.jsonl"))
FACTS = Path(os.environ.get("FACTS_JSON", HERE / "kb" / "facts.json"))
OUT = HERE / "parkville_dataset.jsonl"

DEV = re.compile(r"[ऀ-ॿ]")
PRICE = re.compile(r"\b(lakh|lac|crore|rupees?|rs)\b|₹|%", re.IGNORECASE)
GARBLED = re.compile(r"�|Ã.|â€")
WORD = re.compile(r"[A-Za-zऀ-ॿ]+")

# New persona: answer fully; CTA only when the caller shows buying intent
# or asks about booking, pricing or possession.
SYSTEM = ("You are a helpful voice sales assistant for the Parkville community at "
          "Hiranandani Parks, Oragadam. Rules: match the caller's language and script - "
          "English callers get English, Roman Hindi callers get Roman Hindi, Devanagari "
          "Hindi callers get pure Devanagari Hindi. Keep replies short and natural, maximum "
          "22 words, easy to understand on a voice call. Answer the question fully and "
          "directly. Never state prices or possession dates yourself; suggest the Sales "
          "Manager or a site visit for those. Never add unconfirmed project or builder "
          "names. End with a call to action to visit the site or connect with the Sales "
          "Manager only when the caller shows buying intent or asks about booking, "
          "pricing or possession - otherwise just answer.")

# Question templates used to auto-generate training questions from fact
# keywords. Voice callers ask short keyword-style questions, so these
# templates mirror real queries.
TEMPLATES = {
    "en": ["What is {k}?", "Tell me about {k}.", "Can you tell me about {k}?"],
    "ro": ["{k} kya hai?", "{k} batao.", "{k} ke baare mein batao."],
    "de": ["{k} क्या है?", "{k} बताइए।", "{k} के बारे में बताइए।"],
}

# Keywords that are question scaffolding, not topics - never used to
# build a question.
STOP = {
    "what", "is", "the", "a", "an", "of", "in", "on", "for", "to", "and",
    "kya", "hai", "hain", "ka", "ki", "ke", "ko", "me", "mein", "par",
    "batao", "bataiye", "about", "exactly", "tell", "me", "can", "you",
    "क्या", "है", "हैं", "के", "की", "का", "को", "में", "पर", "बारे",
    "बताइए", "बताओ",
}

# Single-word keywords excluded only from question generation - they are
# useful for KB matching but produce unnatural questions ("What is book?").
# Multi-word keywords ("site visit", "sales team") and nouns ("booking",
# "price") are allowed: "price kya hai?" is a natural caller question.
Q_STOP = {
    "book", "visit", "site", "tour", "schedule", "contact", "number",
    "phone", "call", "application", "registration", "reserve",
    "other", "new", "available", "options", "detail", "details",
}

# Multi-word keywords that are question scaffolding, not topics.
Q_PHRASE_STOP = {
    "kya hai", "kya hain", "what is", "what are", "kitna hai",
    "kitni hai", "kahan hai", "kab hai", "kaise hai", "kyun hai",
    "क्या है", "क्या हैं", "कितना है", "कैसे है",
}

MAX_KEYWORDS_PER_FACT = int(os.environ.get("MAX_KEYWORDS", "2"))
MAX_TEMPLATES_PER_LANG = int(os.environ.get("MAX_TEMPLATES", "2"))


def row(u, a):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": u},
        {"role": "assistant", "content": a},
    ]}


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def usable_keyword(kw, for_question=False):
    kw = kw.strip()
    if len(kw) < 3:
        return False
    if kw.lower() in STOP:
        return False
    if for_question:
        kl = kw.lower()
        if " " not in kw and kl in Q_STOP:
            return False
        if kl in Q_PHRASE_STOP:
            return False
    # must contain letters (latin or devanagari), not pure punctuation/digits
    return bool(WORD.search(kw))


def fact_questions(fact):
    """Auto-generate (lang, question) pairs from a fact's keywords."""
    kws = [k for k in fact.get("keywords", []) if usable_keyword(k, for_question=True)]
    kws = kws[:MAX_KEYWORDS_PER_FACT]
    out = []
    for lang, templates in TEMPLATES.items():
        for k in kws:
            # devanagari keywords only feed the devanagari template;
            # latin keywords feed all three (romanized questions are fine)
            if lang != "de" and DEV.search(k):
                continue
            for t in templates[:MAX_TEMPLATES_PER_LANG]:
                out.append((lang, t.format(k=k)))
    return out


def check_row(r, seen):
    """Return drop reason or None."""
    try:
        msgs = r["messages"]
        assert len(msgs) == 3
        u, a = msgs[-2]["content"], msgs[-1]["content"]
    except Exception:
        return "bad_structure"
    if not isinstance(u, str) or not isinstance(a, str) or not a.strip():
        return "empty"
    if len(a.split()) > 22:
        return ">22_words"
    if PRICE.search(a):
        return "price_like"
    if GARBLED.search(a) or GARBLED.search(u):
        return "garbled"
    if bool(DEV.search(u)) != bool(DEV.search(a)):
        return "lang_mismatch"
    key = norm(u)
    if key in seen:
        return "duplicate"
    return None


def validate_file(path):
    """Re-parse the written dataset; raise on any corrupt row."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)  # raises on corrupt JSON
            msgs = r["messages"]
            assert len(msgs) == 3, f"line {i}: bad message count"
            assert msgs[0]["role"] == "system"
            assert msgs[-2]["role"] == "user" and msgs[-1]["role"] == "assistant"
            assert msgs[-1]["content"].strip(), f"line {i}: empty answer"
            n += 1
    return n


def main():
    print("STEP 3/6: build parkville_dataset.jsonl")

    rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    kept, dropped = [], {}
    seen = set()

    for r in rows:
        reason = check_row(r, seen)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        seen.add(norm(r["messages"][-2]["content"]))
        kept.append(r)
    print(f"  voice_train.jsonl: kept {len(kept)}/{len(rows)}; dropped {dropped}")

    # auto-generate fact rows from kb/facts.json (questions from keywords)
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    added = skipped = 0
    for fact in facts:
        answers = fact.get("answers", {})
        for lang, q in fact_questions(fact):
            a = answers.get(lang)
            if not a:
                skipped += 1
                continue
            r = row(q, a)
            reason = check_row(r, seen)
            if reason:
                dropped[f"fact_{reason}"] = dropped.get(f"fact_{reason}", 0) + 1
                continue
            seen.add(norm(q))
            kept.append(r)
            added += 1
    print(f"  facts.json rows added: {added} (skipped {skipped}, rejected {sum(v for k, v in dropped.items() if k.startswith('fact_'))})")

    # atomic write: tmp file then replace, so a crash never leaves a
    # half-written dataset
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = validate_file(tmp)
    assert n == len(kept), f"validation mismatch: {n} != {len(kept)}"
    os.replace(tmp, OUT)

    n_dev = sum(1 for r in kept if DEV.search(r["messages"][-1]["content"]))
    print(f"  total rows: {len(kept)} | devanagari: {n_dev} | validated: OK")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
