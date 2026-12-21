"""In-memory knowledge base lookup for Parkville facts.

Loads kb/facts.json once, scores each fact by keyword overlap with the
question, and returns the best match above a threshold. No retraining
needed - edit facts.json to update answers.

Latency: microseconds per query (pure Python, in-memory).
"""
import json
import re
from pathlib import Path

FACTS_PATH = Path(__file__).parent / "kb" / "facts.json"

# queries about OTHER Hiranandani projects must not hit Parkville facts;
# they fall through to the RAG pipeline which has per-project knowledge
OTHER_PROJECT_RE = re.compile(
    r"\b(chartwell|chartwel|charwell|chatsworth|chatworth|clarendon|"
    r"clarendor|clarendone|clarendo|tierra|tierro|savannah|emerald|"
    r"maitri|bluecrest|castalia|wellspring|bridgewood|meadows|powai|"
    r"thaiyur|octavius|verona|omr|chennai|shankarpally|thane|kalyan|chembur|"
    r"borivali|kandivali|bannerghatta|bengaluru|bangalore|hyderabad|"
    r"warwick|wilton|windsor|willows|willow|upscale|fortune|panvel|"
    r"business park|orchid|magnolia|wilson|arya|eden|centaurus|quantum|fulcrum|"
    r"solus|olympus|bellona|lexington|zenia|tiffany|lighthall|"
    r"trafford|commercial|office|workspace|gcc|plots?|"
    # localities and indian cities for "i am from X / project near me"
    r"mumbai|navi mumbai|new mumbai|vasai|virar|vashi|nerul|belapur|"
    r"airoli|dombivli|badlapur|ambernath|taloja|kalamboli|shilphata|"
    r"bhayandar|delhi|noida|gurgaon|gurugram|faridabad|pune|nagpur|"
    r"nashik|goa|jaipur|indore|lucknow|kolkata|chandigarh|ahmedabad|"
    r"surat|coimbatore|kochi|vizag|vijayawada|trivandrum|"
    r"thiruvananthapuram|bhopal|dehradun|ranchi|guwahati|patna|"
    r"ludhiana|amritsar|agartala|shimla|srinagar|mysuru|mysore|"
    r"mangalore|thiruvallur|chengalpattu|panruti|cuddalore|tindivanam)\b",
    re.I)

_DEV = re.compile(r"[\u0900-\u097F]")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "whom", "whose", "when", "where", "why", "how", "do", "does", "did",
    "can", "could", "should", "would", "will", "shall", "may", "might",
    "to", "of", "in", "on", "at", "for", "with", "by", "from", "and",
    "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "it", "its", "i", "you", "he", "she", "we", "they", "me", "my",
    "your", "our", "their", "us", "there", "here", "be", "been", "being",
    "have", "has", "had", "not", "no", "yes", "so", "very", "just",
    "kya", "hai", "hain", "ka", "ki", "ke", "ko", "se", "me", "mein",
    "par", "pe", "per", "aur", "ya", "nahin", "nahi", "tha", "thi",
    "the", "batao", "bataye", "bataiye", "tell", "about",
    "kitna", "kitne", "kitni", "kitna",
    # devanagari stopwords
    "क्या", "क्य", "है", "हैं", "का", "की", "के", "को", "में", "मे",
    "पर", "पे", "से", "और", "या", "नहीं", "नही", "था", "थी", "थे",
    "बताइए", "बताओ", "बारे", "लिए", "तक", "भी", "ही", "मत",
    "ये", "यह", "वो", "वह", "उस", "इस", "एक", "और",
    # common devanagari verbs/aux that dilute scoring
    "मिलता", "मिलती", "मिलेगा", "मिलेंगे", "दिया", "दी", "जाता",
    "जाती", "होता", "होती", "होते", "करता", "करती", "करते", "रहता",
    "रहती", "रहे", "रही", "बनता", "बनती", "लिया", "लिए", "दूसरे",
    "पास", "तक", "लिए", "साथ",
}


def _stem(t):
    # crude english plural strip: flats->flat, towers->tower
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


# project-name tokens appear in nearly every answer; scoring on them
# drowns out the actual intent token
GENERIC_TOKENS = {
    "parkville", "hiranandani", "smartfit", "park", "ville",
    "homes", "home", "property", "properties", "flats", "flat",
    "apartment", "apartments", "township", "society",
    "cluster", "residential", "real", "estate", "real estate",
    "bigha", "acre", "acres",
    # devanagari equivalents of the same generic tokens
    "पार्कविल", "पार्कविले", "हीरानंदानी", "हिरानंदानी",
    "पार्क्स", "स्मार्टफिट", "टाउनशिप", "समाज", "प्रोजेक्ट",
    "रेजिडेंशियल", "प्रॉपर्टी", "फ्लैट", "फ्लैट्स", "अपार्टमेंट",
    "क्लस्टर", "एस्टेट",
}


# township-level facts apply to the whole Hiranandani Parks community,
# so they stay reachable even when the query names Chennai/OMR/other
# localities that trip OTHER_PROJECT_RE
TOWNSHIP_IDS = {
    "amenities", "gym", "pool", "sports", "golf", "clubhouse", "gardens",
    "retail", "temple", "security", "infrastructure", "society_rules",
    "schools", "hospital", "connectivity", "airport", "location",
    "township_size", "weather", "population",
}


# common devanagari domain words -> latin equivalents, so a hindi query
# matches roman keywords (and vice versa) without duplicating keywords
DEV2LAT = {
    "पार्कविल": "parkville", "पार्क्विल": "parkville", "पार्क ville": "parkville",
    "हीरानंदानी": "hiranandani", "हिरानंदानी": "hiranandani",
    "पार्क्स": "parks", "ओरागांवम": "oragadam", "ओरागाडम": "oragadam",
    "थ्रिवेणी": "thriveni", "चेन्नई": "chennai", "मुंबई": "mumbai",
    "ठाणे": "thane", "कल्याण": "kalyan", "पनवेल": "panvel",
    "हैदराबाद": "hyderabad", "बेंगलुरु": "bengaluru",
    "बैंगलोर": "bangalore", "गोवा": "goa", "दिल्ली": "delhi",
    "पुणे": "pune", "कोच्चि": "kochi", "जयपुर": "jaipur",
    "एयरपोर्ट": "airport", "हवाई": "airport", "अड्डा": "airport",
    "मेट्रो": "metro", "रेलवे": "railway", "रेल": "rail",
    "स्टेशन": "station", "हाईवे": "highway", "हाई्वे": "highway",
    "सड़क": "road", "जीएसटी": "gst", "कॉरिडोर": "corridor",
    "आर्थिक": "economic", "जिम": "gym", "जिमnasium": "gymnasium",
    "पूल": "pool", "तैराकी": "pool", "गोल्फ": "golf",
    "क्लब": "club", "क्लबहाउस": "clubhouse", "क्लब हाउस": "clubhouse",
    "स्कूल": "school", "विद्यालय": "school", "हॉस्पिटल": "hospital",
    "अस्पताल": "hospital", "मंदिर": "temple", "सुरक्षा": "security",
    "गार्डन": "garden", "बगीचा": "garden", "उद्यान": "garden",
    "दुकान": "shop", "किराना": "grocery", "कीमत": "price",
    "दाम": "price", "प्राइस": "price", "फ्लैट": "flat",
    "फ्लैट्स": "flat", "अपार्टमेंट": "apartment", "बेडरूम": "bedroom",
    "टावर": "tower", "टावरों": "tower", "मंजिल": "floor",
    "फ्लोर": "floor", "निवेश": "investment", "लोन": "loan",
    "कर्ज़": "loan", "कर्ज": "loan", "ईएमआई": "emi", "किस्त": "installment",
    "बुकिंग": "booking", "बुक": "book", "वास्तु": "vastu",
    "किराये": "rent", "किराया": "rent", "मेंटेनेंस": "maintenance",
    "दस्तावेज़": "document", "कागज़ात": "document", "ब्रोशर": "brochure",
    "ऑफर": "offer", "छूट": "discount", "डील": "deal",
    "स्मार्टफिट": "smartfit", "मिनमैक्स": "minmax",
    "टीएनआरईआरए": "tnrera", "पार्किंग": "parking",
    "गाड़ी": "car", "वाहन": "vehicle", "प्लॉट": "plot",
    "विला": "villa", "विलेज": "villa", "कितना": "kitna",
    "कितनी": "kitni", "कितने": "kitne", "कब": "when",
    "कहाँ": "where", "पास": "near",
    "नज़दीक": "near", "आसपास": "nearby", "शहर": "city",
    "नगर": "city", "रहता": "rehta", "रहती": "rehti",
    "हूँ": "hu", "हु": "hu", "दूरी": "distance", "दूर": "distance",
    "प्रमुख": "major", "कंपनी": "company", "कंपनियां": "companies",
    "कंपनियाँ": "companies", "नौकरी": "job", "रोजगार": "employment",
    "पेशेवर": "professional", "करोड़": "crore", "लाख": "lakh",
    "खर्च": "price", "लागत": "price", "कुल": "total",
    "मुफ्त": "free", "फ्री": "free",
}


def _tokens(text):
    toks = {_stem(t) for t in re.findall(r"[a-z0-9ऀ-ॿ]+", text.lower())
            if t not in STOPWORDS}
    # add latin equivalents for mapped devanagari tokens
    expanded = set(toks)
    for t in toks:
        lat = DEV2LAT.get(t)
        if lat:
            expanded.add(_stem(lat))
    return expanded - GENERIC_TOKENS


class KnowledgeBase:
    def __init__(self, path=FACTS_PATH):
        self.facts = json.loads(Path(path).read_text(encoding="utf-8"))
        for f in self.facts:
            f["_kw_tokens"] = set()
            for kw in f["keywords"]:
                f["_kw_tokens"] |= _tokens(kw)
            f["_ans_tokens"] = set()
            for ans in f["answers"].values():
                f["_ans_tokens"] |= _tokens(ans)

    @staticmethod
    def detect_lang(text):
        if _DEV.search(text):
            return "de"
        # crude roman-hindi hint: common hindi words/verbs
        if re.search(r"\b(hai|hain|kya|ka|ki|ke|mein|se|par|kitna|kitne|"
                     r"kab|kaun|batao|bataiye|bataye|karo|karna|sakta|"
                     r"sakti|chahiye|milega|milega|dena|liye|aur|nahi|nahin|"
                     r"wala|wali|raha|rahe|tha|thi)\b", text.lower()):
            return "ro"
        return "en"

    def lookup(self, question, threshold=0.25, facts=None):
        """Return (fact, score) or (None, 0)."""
        pool = facts if facts is not None else self.facts
        qt = _tokens(question)
        if not qt:
            # all-stopword questions like "who are you?" - phrase match
            ql = question.lower()
            best, best_hits = None, 0
            for f in pool:
                # weight by keyword length: 'hiranandani' beats 'what is'
                hits = sum(len(kw) for kw in f["keywords"]
                           if kw and re.search(r"\b" + re.escape(kw.lower())
                                               + r"\b", ql))
                if hits > best_hits:
                    best, best_hits = f, hits
            return (best, float(best_hits)) if best_hits else (None, 0.0)
        best, best_key, best_score = None, None, 0.0
        ql = question.lower()
        for f in pool:
            kw_hit = len(qt & f["_kw_tokens"])
            ans_hit = len(qt & f["_ans_tokens"])
            # keyword matches weigh 3x - they are the intended triggers
            score = (3 * kw_hit + ans_hit) / (3 * max(len(qt), 1))
            # verbatim multi-word keyword ("club de royale", "pool hai")
            # breaks ties toward the specific fact over the generic one
            if any(" " in kw and len(kw) > 4 and kw.lower() in ql
                   for kw in f["keywords"]):
                score += 0.2
            # tie-break: more keyword hits, then more answer-token hits
            key = (score, kw_hit, ans_hit)
            if best_key is None or key > best_key:
                best, best_key, best_score = f, key, score
        if best_score < threshold:
            return None, best_score
        return best, best_score

    def answer(self, question):
        """Return {'id', 'lang', 'answer', 'score'} or None."""
        # other-project queries only match proj_* facts; Parkville facts
        # never answer questions about Chartwell/Clarendon/etc.
        if OTHER_PROJECT_RE.search(question):
            pool = [f for f in self.facts
                    if f["id"].startswith("proj_")
                    or f["id"] in TOWNSHIP_IDS
                    or f["id"] == "other_projects"]
            # a named project beats the generic overview fact
            ql = question.lower()
            named = any(
                f["id"] != "other_projects" and
                any(len(kw) > 3 and kw.lower() in ql for kw in f["keywords"])
                for f in pool)
            if named:
                pool = [f for f in pool if f["id"] != "other_projects"]
            fact, score = self.lookup(question, facts=pool)
        else:
            pool = [f for f in self.facts if not f["id"].startswith("proj_")]
            fact, score = self.lookup(question, facts=pool)
        if not fact:
            return None
        lang = self.detect_lang(question)
        # fall back to english if the detected language answer is missing
        ans = fact["answers"].get(lang) or fact["answers"]["en"]
        return {"id": fact["id"], "lang": lang, "answer": ans, "score": score}


if __name__ == "__main__":
    import sys
    kb = KnowledgeBase()
    for q in sys.argv[1:]:
        r = kb.answer(q)
        print(f"Q: {q}\n  -> {r['answer'] if r else 'NO MATCH (use LLM)'}"
              + (f"  [{r['id']} {r['lang']} {r['score']:.2f}]" if r else ""))
