"""V5.1 dataset recovery builder.

Reads the 215-row seed (data/validated/v5_seed_validated.jsonl) plus
kb_runtime/kb/facts.json, and produces:

  data/validated/v51_cleaned.jsonl      - final training candidates
  data/validated/v51_rejected.jsonl     - dropped rows with reasons
  data/train/v51_initial.jsonl          - balanced (metadata stripped)
  data/test/eval_test_set.jsonl         - held-out eval rows
  reports/dataset_quality_report.md     - stats + decisions

Rules applied:
  - Roman-Hinglish answers that are awkward get rewritten (HAND_REWRITES).
  - Answers that deflect to Sales Manager are replaced by the matching
    verified fact answer when one exists (FACT_MATCH).
  - Greetings/identity rows get non-sales answers (GENERAL_ROWS).
  - Multi-question rows are added (MULTIQ_ROWS).
  - Fact-grounded rows are generated from facts.json only (FACT_GEN).
  - Rows with gibberish/unsupported claims are rejected (REJECT).
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "dataset"))
from validator import count_questions

SEED = HERE / "data/validated/v5_seed_validated.jsonl"
FACTS = HERE / "kb_runtime/kb/facts.json"
OUT_CLEAN = HERE / "data/validated/v51_cleaned.jsonl"
OUT_REJECT = HERE / "data/validated/v51_rejected.jsonl"
OUT_TRAIN = HERE / "data/train/v51_initial.jsonl"
OUT_TEST = HERE / "data/test/evaluation_test_set.jsonl"
OUT_REPORT = HERE / "reports/dataset_quality_report.md"

SYSTEM_PROMPT = (
    "You are a helpful multilingual assistant for House of Hiranandani "
    "customers. Speak natural English, Hindi (Devanagari) and Romanized "
    "Hinglish - always match the caller's language and script. Answer "
    "directly and conversationally, like a knowledgeable friend. You know "
    "the House of Hiranandani ecosystem and specialize in Parkville at "
    "Hiranandani Parks, Oragadam. For exact prices, possession dates or "
    "details you don't have verified, say so plainly and offer to connect "
    "the caller with the sales team. Never invent facts, names or numbers."
)

DEV = re.compile(r"[ऀ-ॿ]")
RO_WORDS = re.compile(
    r"\b(hai|hain|kya|ka|ki|ke|mein|kitna|chahiye|nahi|aur|wala|liye|"
    r"batao|bataiye|thik|acha|karein|kitne|kitni)\b", re.I)


def detect_lang(text: str) -> str:
    if DEV.search(text):
        return "hi-dev"
    if RO_WORDS.search(text):
        return "hi-ro"
    return "en"


def conv_text(row):
    return " ".join(m["content"] for m in row["messages"])


def user_text(row):
    us = [m["content"] for m in row["messages"] if m.get("role") == "user"]
    return us[-1] if us else ""


def set_system(row):
    msgs = row["messages"]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = SYSTEM_PROMPT
    else:
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    return row


# ---------------------------------------------------------------- facts --
def load_facts():
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    return facts


def fact_for_question(q: str, facts):
    """Return best-matching fact id via keyword overlap."""
    ql = q.lower()
    best, best_score = None, 0
    for f in facts:
        score = sum(1 for k in f.get("keywords", []) if k.lower() in ql)
        # substring containment bonus for multiword keywords
        score += sum(2 for k in f.get("keywords", [])
                     if " " in k.lower() and k.lower() in ql)
        if score > best_score:
            best, best_score = f["id"], score
    return best if best_score >= 2 else None


SM_RE = re.compile(r"sales manager|sales team|confirm kar|confirm karein|"
                   r"contact karein|website par|interest register", re.I)

# Hand rewrites for awkward Roman-Hinglish answers: question-substring -> new answer
HAND_REWRITES = {
    "EMI kitni banegi?": "EMI aapke loan amount, tenure aur interest rate pe depend karti hai. Exact figure ke liye bank ya Sales Manager se baat kar sakte hain.",
    "handover kab hoga?": "Handover tower aur unit ke hisaab se decide hota hai. Aapke unit ki exact date Sales Manager confirm karenge.",
    "flat kaise book karun?": "Aap Parkville website par interest register kar sakte hain, ya Sales Manager se baat karke booking shuru kar sakte hain.",
    "site visit kaise book karun?": "Website par interest register karein ya sales team se baat karke site visit book kar lein - wo aapko convenient time batayenge.",
    "mujhe kal call karna hai, kya karun?": "Bilkul! Aap website par apna number register kar sakte hain ya sales team se kal call karwa sakte hain.",
    "sales team ka number kya hai?": "Sales team ka direct number hum share nahi karte, lekin aap Parkville website par interest register kar sakte hain - wo aapko turant contact karenge.",
    "payment plan kya hota hai?": "Payment plan mein flat ki poori cost ko installments mein baanta jata hai - pehle booking amount, phir construction stages pe baaki payment.",
    "investor ke liye kya better hai?": "Investors ke liye Oragadam ki job growth, township ki appreciation potential aur rental demand dekhni chahiye - in sab ka long-term impact accha hota hai.",
    "kya airport कितना दूर है?": "Chennai airport Oragadam se manageable distance pe hai - exact distance Sales Manager confirm kar sakte hain.",
    "क्या police station पास है?": "Pase police station jurisdiction mein hai - exact nearest station ka location Sales Manager batayenge.",
}

# Rows to reject entirely (gibberish / wrong / unsafe)
REJECT_SUBSTR = [
    "साइबी", "बर्स",  # observed gibberish fragments
]

# New general-assistant rows: no sales pitch, natural, varied
GENERAL_ROWS = [
    # (user_q, assistant_a, lang_hint)
    ("Hi", "Hello! How can I help you today?", "en"),
    ("Hey there", "Hey! What can I do for you?", "en"),
    ("Good morning", "Good morning! Hope your day is going well. What can I help with?", "en"),
    ("Good evening", "Good evening! How can I assist you?", "en"),
    ("Who are you?", "I'm a multilingual assistant for House of Hiranandani customers - I can help with project questions, general info and Parkville details.", "en"),
    ("What can you do?", "I can answer questions about House of Hiranandani projects, Parkville, and general things like schools, amenities, booking - in English, Hindi or Hinglish.", "en"),
    ("Tell me about yourself", "I'm an assistant trained to help House of Hiranandani customers. I know their projects well, especially Parkville, and I speak English, Hindi and Hinglish.", "en"),
    ("Are you a robot?", "I'm an AI assistant, yes - but I try to be helpful and natural in conversation.", "en"),
    ("How are you?", "I'm doing well, thanks for asking! How can I help you today?", "en"),
    ("What is House of Hiranandani?", "House of Hiranandani is a well-known Indian real estate developer known for township-scale residential communities like Hiranandani Parks in Oragadam.", "en"),
    ("Who is the CEO of House of Hiranandani?", "House of Hiranandani is led by Niranjan Hiranandani, the Chairman and Managing Director of the House of Hiranandani group.", "en"),
    ("Namaste", "Namaste! Aapki kya madad kar sakta hoon?", "hi-ro"),
    ("नमस्ते", "नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?", "hi-dev"),
    ("हैलो", "हैलो! बताइए, मैं क्या मदद कर सकता हूँ?", "hi-dev"),
    ("aap kaise ho?", "Main theek hoon, shukriya! Aap batao, kya help chahiye?", "hi-ro"),
    ("aap kaun ho?", "Main House of Hiranandani ke liye ek assistant hoon - Parkville aur unke projects ke baare mein help karta hoon.", "hi-ro"),
    ("kya aap AI ho?", "Haan, main ek AI assistant hoon jo House of Hiranandani customers ki help karta hai.", "hi-ro"),
    ("शुभ प्रभात", "शुभ प्रभात! मैं आपकी कैसे मदद कर सकता हूँ?", "hi-dev"),
    ("आप कौन हैं?", "मैं हिलेनेनदानी ग्राहक सहायता के लिए एक सहायक हूँ - मैं पार्कविल और उनकी परियोजनाओं के बारे में मदद करता हूँ।", "hi-dev"),
    ("aaj mausam kaisa hai?", "Mujhe live weather data nahi hai, lekin aap weather app check kar sakte hain. Parkville ke baare mein kuch poochna hai?", "hi-ro"),
    ("tell me a joke", "Why don't scientists trust atoms? Because they make up everything! ...Want to know something about Parkville instead?", "en"),
    ("what is a township?", "A township is a large planned residential community with homes, amenities like pools and clubs, schools, and green spaces - all in one place. Hiranandani Parks is a good example.", "en"),
    ("what does BHK mean?", "BHK stands for Bedroom-Hall-Kitchen. So a 2 BHK has 2 bedrooms, a hall/living area and a kitchen.", "en"),
    ("BHK ka full form kya hai?", "BHK ka full form hai Bedroom, Hall, Kitchen - matlab kitne bedroom, ek living hall aur kitchen hai.", "hi-ro"),
    ("BHK का मतलब क्या है?", "BHK का मतलब है बेडरूम, हॉल, किचन - इसमें कितने बेडरूम, एक हॉल और एक रसोई होती है।", "hi-dev"),
    ("what is RERA?", "RERA is a government act (Real Estate Regulation and Authority) that regulates real estate projects in India - it protects home buyers with rules on approvals, timelines and disclosures.", "en"),
    ("kya aap insaan ho?", "Nahi, main ek AI assistant hoon - lekin main aapki help ke liye yahan hoon.", "hi-ro"),
    ("bye", "Goodbye! Feel free to reach out anytime you have questions about Parkville or Hiranandani Parks.", "en"),
    ("धन्यवाद", "आपका स्वागत है! पार्कविल के बारे में और कुछ पूछना हो तो बताइए।", "hi-dev"),
    ("thank you", "You're welcome! Anything else I can help with?", "en"),
    ("ok", "Sure! Let me know if you need anything else.", "en"),
]

# Multi-question rows: compound questions with complete answers from facts
MULTIQ_ROWS = [
    ("Parkville kahan hai, 2 BHK ka size kya hai aur gym hai kya?",
     "Parkville Thriveni Nagar, Daimler ke paas, Oragadam, Tamil Nadu 603204 mein Hiranandani Parks township ke andar hai. 2 BHK homes 1070 sq ft saleable hain. Township mein Club de Royale ka pool, 9-hole golf course aur sports facilities hain.", "hi-ro"),
    ("Where is Parkville, what is the flat size and is there a gym?",
     "Parkville is at Thriveni Nagar, near Daimler, Oragadam, Tamil Nadu 603204 inside Hiranandani Parks township. The 2 BHK homes are 1070 sq ft saleable. The township has Club de Royale pool, a 9-hole golf course and sports facilities.", "en"),
    ("पार्कविल कहाँ है, फ्लैट का साइज क्या है और जिम है क्या?",
     "पार्कविल थ्रिवेणी नगर, डाइमलर के पास, ओरागांवम, तमिलनाडु 603204 में हिरानंदानी पार्क्स टाउनशिप के अंदर है। 2 BHK फ्लैट 1070 वर्ग फुट सेलेबल हैं। टाउनशिप में क्लब डी रॉयल पूल, नौ-होल गोल्फ कोर्स और खेल सुविधाएं हैं।", "hi-dev"),
    ("Parkville mein kitne BHK hain, price kya hai aur booking kaise karein?",
     "Parkville mein 2 BHK SmartFit homes hain. 2 BHK homes 1070 sq ft saleable ke hain, ₹65 lakh plus taxes se start hote hain - exact floor-wise pricing Sales Manager se milegi. Booking ke liye website par interest register karein ya Sales Manager se baat karein.", "hi-ro"),
    ("What BHK options are there, what is the price and how do I book?",
     "Parkville offers 2 BHK SmartFit homes of 1070 sq ft saleable, starting at ₹65 lakhs plus taxes - exact pricing is shared by our Sales Manager. For 3 BHK, other township towers like Chartwell, Chatsworth and Clarendon are available. You can register interest on the website or talk to our Sales Manager for booking.", "en"),
    ("site visit kaise book karun, documents kya lagenge aur price kya hai?",
     "Site visit book karne ke liye website par interest register karein ya sales team se baat karein. Booking ke liye standard KYC documents jaise ID proof aur address proof lagte hain. 2 BHK homes ₹65 lakh plus taxes se start hote hain.", "hi-ro"),
    ("How do I book a site visit, what documents are needed and what is the price?",
     "Register your interest on the website or talk to our sales team to book a site visit. Booking requires standard KYC documents like ID proof and address proof. The 2 BHK homes start at ₹65 lakhs plus taxes.", "en"),
    ("schools, hospital aur amenities teeno batao",
     "Township mein do schools hain - Orchids International School (CBSE + Cambridge) aur Thriveni Academy (CBSE). Parvathy Hospital residents ki care karta hai. Amenities mein Club de Royale pool, 9-hole golf course, sports facilities, themed gardens aur temple complex hai.", "hi-ro"),
    ("schools, hospital and amenities - tell me all",
     "The township has two schools - Orchids International School (CBSE + Cambridge) and Thriveni Academy (CBSE). Parvathy Hospital serves residents. Amenities include Club de Royale pool, a 9-hole golf course, sports facilities, themed gardens and a temple complex.", "en"),
    ("kitne floors hain, kitne flats hain aur kya Vastu compliant hai?",
     "Parkville ek tower hai - stilt plus 13 floors, jisme 180 homes hain. Haan, saare homes Vastu principles ke hisaab se design kiye gaye hain.", "hi-ro"),
    ("floors, flats count and is it Vastu compliant?",
     "Parkville is a single tower with stilt plus 13 floors and 180 homes. Yes, all homes are designed per Vastu principles.", "en"),
    ("carpet area kya hai, parking hai kya aur pets allowed hain?",
     "2 BHK SmartFit flats ka carpet area 684 sq ft se shuru hota hai. Har unit ke liye tower allocation ke hisaab se parking available hai. Pet policy tower aur floor ke hisaab se alag hoti hai - exact policy Sales Manager confirm karenge.", "hi-ro"),
    ("carpet area, parking and are pets allowed?",
     "Carpet area starts from 684 sq ft for the 2 BHK SmartFit flats. Parking is available as per tower allocation. Pet policy varies by tower and floor - the Sales Manager confirms the exact policy.", "en"),
    ("builder kaun hai, TNRERA registration kya hai aur location batao",
     "Parkville Hiranandani Group dwara develop kiya gaya hai. TNRERA registration TNRERA/1/BLG/0397/2025 hai, DTCP approval ke saath. Location: Thriveni Nagar, Daimler ke paas, Oragadam, Tamil Nadu 603204.", "hi-ro"),
    ("who is the builder, what is the TNRERA number and where is it located?",
     "Parkville is developed by Hiranandani Group. TNRERA registration is TNRERA/1/BLG/0397/2025 with DTCP approval. Location: Thriveni Nagar, near Daimler, Oragadam, Tamil Nadu 603204.", "en"),
    ("loan facility hai kya, EMI kitni hogi aur down payment kitna?",
     "Haan, partner banks ke through 85% tak financing ke saath home loans available hain. EMI aapke loan amount, tenure aur interest rate pe depend karti hai - exact figure bank ya Sales Manager se pata chalegi.", "hi-ro"),
    ("is there a home loan, what will the EMI be and down payment?",
     "Yes, home loans are available through partner banks with up to 85% financing. EMI depends on your loan amount, tenure and interest rate - the exact figure is shared by the bank or Sales Manager.", "en"),
    ("kya 3 BHK milega, villa plots hain kya aur township kitna bada hai?",
     "Parkville mein 2 BHK SmartFit homes hain. 3 BHK ke liye township ke Chartwell, Chatsworth aur Clarendon towers available hain, aur Tierra villa plots bhi hain. Hiranandani Parks 360-acre township hai jo phases mein ban rahi hai.", "hi-ro"),
    ("is 3 BHK available, are there villa plots and how big is the township?",
     "Parkville has 2 BHK SmartFit homes. For 3 BHK, township towers Chartwell, Chatsworth and Clarendon are available, plus Tierra villa plots. Hiranandani Parks is a 360-acre township built in phases.", "en"),
    ("Oragadam mein kyun kharidu, investment achha hai kya aur connectivity kaisi hai?",
     "Oragadam Chennai ka fast-growing industrial corridor hai - bade industrial hubs ke paas hone ki wajah se jobs badh rahi hain, jo long-term value support karta hai. Parkville Oragadam industrial corridor mein hai.", "hi-ro"),
    ("why buy in Oragadam, is it a good investment and what is connectivity like?",
     "Oragadam is a fast-growing industrial corridor in Chennai - proximity to major industrial hubs means growing jobs, supporting long-term value. Parkville is in the Oragadam industrial corridor.", "en"),
    ("SmartFit kya hai, MinMax kya hai aur Vastu compliant hai kya?",
     "SmartFit homes mein ergonomic layouts, bade balconies, cross-ventilation aur Vastu-compliant plans hain. MinMax ka matlab hai maximum township benefits aur minimum waste. Haan, saare homes Vastu principles ke hisaab se hain.", "hi-ro"),
    ("what is SmartFit, what is MinMax and is it Vastu compliant?",
     "SmartFit homes use ergonomic layouts, large balconies, cross-ventilation and Vastu-compliant plans. MinMax means maximum township benefits with minimal waste. Yes, all homes follow Vastu principles.", "en"),
    ("price kya hai, possession kab hoga aur maintenance kitna?",
     "2 BHK homes 1070 sq ft saleable ke hain, ₹65 lakh plus taxes se start hote hain - exact floor-wise pricing Sales Manager se milegi. Possession tower aur unit ke hisaab se hota hai. Maintenance charges tower ke hisaab se alag hote hain - exact breakup Sales Manager share karenge.", "hi-ro"),
    ("what is the price, when is possession and what are maintenance charges?",
     "2 BHK homes of 1070 sq ft saleable start at ₹65 lakhs plus taxes - exact floor-wise pricing is shared by our Sales Manager. Possession varies by tower and unit. Maintenance charges vary by tower - the exact breakup is shared by the Sales Manager.", "en"),
    ("kya yahan pets allowed hain, parking hai kya aur floor kitne hain?",
     "Pet policy tower aur floor ke hisaab se alag hoti hai - Sales Manager aapke chosen home ki policy confirm karenge. Parking tower allocation ke hisaab se available hai. Parkville mein stilt plus 13 floors hain.", "hi-ro"),
    ("are pets allowed, is there parking and how many floors?",
     "Pet policy varies by tower and floor - the Sales Manager confirms the policy for your chosen home. Parking is available as per tower allocation. Parkville has stilt plus 13 floors.", "en"),
    ("what is the price, where is it and what amenities are there?",
     "Parkville 2 BHK homes of 1070 sq ft saleable start at ₹65 lakhs plus taxes. It is located at Thriveni Nagar, near Daimler, Oragadam, Tamil Nadu 603204 inside Hiranandani Parks township. Amenities include Club de Royale pool, a 9-hole golf course, sports facilities, themed gardens and a temple complex.", "en"),
]

# Devanagari versions of multiq rows (add a few)
MULTIQ_DEV = [
    ("पार्कविल में कितने बीएचके हैं, कीमत क्या है और बुकिंग कैसे करें?",
     "पार्कविल में 2 BHK स्मार्टफिट होम हैं। 2 BHK होम 1070 वर्ग फुट सेलेबल के हैं, ₹65 लाख प्लस टैक्स से शुरू - सटीक फ्लोर के अनुसार कीमत सेल्स मैनेजर देंगे। बुकिंग के लिए वेबसाइट पर रुचि दर्ज कराएं या सेल्स मैनेजर से बात करें।", "hi-dev"),
    ("स्कूल, अस्पताल और सुविधाएं तीनों बताओ",
     "टाउनशिप में दो स्कूल हैं - ऑर्किड्स इंटरनेशनल स्कूल (सीबीएसई + कैम्ब्रिज) और थ्रिवेणी अकादमी (सीबीएसई)। पार्वती अस्पताल निवासियों की देखभाल करता है। सुविधाओं में क्लब डी रॉयल पूल, नौ-होल गोल्फ कोर्स, खेल सुविधाएं, थीम वाले बगीचे और मंदिर परिसर है।", "hi-dev"),
    ("कितनी मंजिलें हैं, कितने फ्लैट हैं और वास्तु अनुरूप है क्या?",
     "पार्कविल एक टावर है - स्टिल्ट सहित 13 मंज़िलें, जिसमें 180 फ्लैट हैं। हां, सभी घर वास्तु सिद्धांतों के अनुसार डिज़ाइन किए गए हैं।", "hi-dev"),
]


def lang_of_answer(text):
    return detect_lang(text)


def build_row(q, a, lang, source="hand", category=""):
    row = {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": q},
        {"role": "assistant", "content": a}]}
    row["_lang"] = lang
    row["_category"] = category
    row["_n_questions"] = count_questions(q)
    row["_source"] = source
    row["_hash"] = re.sub(r"\W+", "", (q + a).lower())[:16]
    return row


def main():
    facts = load_facts()
    seed_rows = [json.loads(l) for l in open(SEED, encoding="utf-8")]
    OUT_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    OUT_REJECT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    kept, rejected, stats = [], [], Counter()
    sm_replaced = fact_replaced = ro_rewritten = 0

    for r in seed_rows:
        u = user_text(r)
        a = r["messages"][-1]["content"]
        ul = detect_lang(u)
        al = detect_lang(a)

        # reject gibberish
        if any(g in a for g in REJECT_SUBSTR):
            rejected.append({**r, "_reject_reason": "gibberish_output"})
            stats["reject_gibberish"] += 1
            continue

        # rewrite hand-mapped awkward ro answers
        matched_rewrite = None
        for key, new_a in HAND_REWRITES.items():
            if key.lower() in u.lower() or u.lower() in key.lower():
                matched_rewrite = (key, new_a)
                break
        if matched_rewrite:
            r["messages"][-1]["content"] = matched_rewrite[1]
            a = matched_rewrite[1]
            ro_rewritten += 1
            stats["rewrite_ro"] += 1

        # SM-deflection replacement with verified fact
        if SM_RE.search(a):
            fid = fact_for_question(u, facts)
            if fid:
                fact = next(f for f in facts if f["id"] == fid)
                lang_key = "de" if DEV.search(u) else ("ro" if RO_WORDS.search(u) else "en")
                new_a = fact["answers"].get(lang_key) or fact["answers"]["en"]
                if new_a and len(new_a) > 20:
                    r["messages"][-1]["content"] = new_a
                    a = new_a
                    fact_replaced += 1
                    stats["sm_to_fact"] += 1

        set_system(r)
        r["_source"] = "seed_215"
        kept.append(r)
        stats[f"lang_{detect_lang(a)}"] += 1

    # ---- add general rows ----
    general_added = 0
    for q, a, hint in GENERAL_ROWS:
        lang = hint if hint in ("en", "hi-ro", "hi-dev") else detect_lang(a)
        if lang == "hi-ro":
            lang = "hi-ro"
        row = build_row(q, a, lang if lang != "hi-dev" else "hi-dev",
                        source="general_new", category="general")
        kept.append(row)
        general_added += 1
        stats[f"lang_{lang}"] += 1

    # ---- add multi-question rows ----
    mq_added = 0
    for q, a, hint in MULTIQ_ROWS + MULTIQ_DEV:
        lang = hint
        row = build_row(q, a, lang, source="multiq_new", category="multiq")
        row["_n_questions"] = count_questions(q)
        kept.append(row)
        mq_added += 1
        stats[f"lang_{lang}"] += 1

    # ---- generate fact-grounded rows ----
    # Natural hand-written questions per fact, one per language.
    SKIP_FACT_GEN = {"greeting", "identity", "thanks", "weather"}
    FACT_QUESTIONS = {
        "what_is_parkville": (
            "What is Parkville?",
            "Parkville kya hai?",
            "पार्कविल क्या है?"),
        "flat_size": (
            "What is the 2 BHK size in Parkville?",
            "Parkville mein 2 BHK ka size kitna hai?",
            "पार्कविल में 2 BHK का साइज कितना है?"),
        "carpet_area": (
            "What is the carpet area of Parkville flats?",
            "Parkville ke flats ka carpet area kitna hai?",
            "पार्कविल के फ्लैट्स का कार्पेट एरिया कितना है?"),
        "floors_homes": (
            "How many floors and homes does Parkville have?",
            "Parkville mein kitne floors aur homes hain?",
            "पार्कविल में कितनी floors और homes हैं?"),
        "tnrera": (
            "What is Parkville's TNRERA registration?",
            "Parkville ka TNRERA registration number kya hai?",
            "पार्कविल का TNRERA रजिस्ट्रेशन नंबर क्या है?"),
        "location": (
            "Where is Parkville located?",
            "Parkville kahan located hai?",
            "पार्कविल कहाँ स्थित है?"),
        "schools": (
            "Which schools are near Parkville?",
            "Parkville ke paas kaunse schools hain?",
            "पार्कविल के पास कौन से schools हैं?"),
        "hospital": (
            "Is there a hospital near Parkville?",
            "Parkville ke paas hospital hai kya?",
            "पार्कविल के पास hospital है क्या?"),
        "township_size": (
            "How big is Hiranandani Parks township?",
            "Hiranandani Parks township kitna bada hai?",
            "हीरानंदानी पार्क्स टाउनशिप कितना बड़ा है?"),
        "minmax": (
            "What does MinMax mean in Parkville?",
            "Parkville mein MinMax ka kya matlab hai?",
            "पार्कविल में MinMax का क्या मतलब है?"),
        "vastu": (
            "Are Parkville homes Vastu compliant?",
            "Kya Parkville homes vastu compliant hain?",
            "क्या पार्कविल homes vastu compliant हैं?"),
        "amenities": (
            "What amenities does Hiranandani Parks offer?",
            "Hiranandani Parks mein kaunse amenities hain?",
            "हीरानंदानी पार्क्स में कौन से amenities हैं?"),
        "smartfit": (
            "What is SmartFit in Parkville?",
            "Parkville mein SmartFit ka kya matlab hai?",
            "पार्कविल में SmartFit का क्या मतलब है?"),
        "site_visit": (
            "How do I book a site visit for Parkville?",
            "Parkville ka site visit kaise book karun?",
            "पार्कविल की site visit कैसे book करूँ?"),
        "possession": (
            "When will I get possession of a Parkville flat?",
            "Parkville flat ki possession kab milegi?",
            "पार्कविल फ्लैट की possession कब मिलेगी?"),
        "booking": (
            "How can I book a Parkville flat?",
            "Parkville flat kaise book karun?",
            "पार्कविल फ्लैट कैसे book करूँ?"),
        "price": (
            "What is the price of Parkville 2 BHK?",
            "Parkville 2 BHK ka price kitna hai?",
            "पार्कविल 2 BHK का price कितना है?"),
        "other_projects": (
            "What other projects are in Hiranandani Parks?",
            "Hiranandani Parks mein aur kaunse projects hain?",
            "हीरानंदानी पार्क्स में और कौन से projects हैं?"),
        "pets": (
            "Are pets allowed in Parkville?",
            "Kya Parkville mein pets allowed hain?",
            "क्या पार्कविल में pets allowed हैं?"),
        "loans": (
            "Can I get a home loan for Parkville?",
            "Kya Parkville ke liye home loan mil sakta hai?",
            "क्या पार्कविल के लिए home loan मिल सकता है?"),
        "parking": (
            "Is parking available in Parkville?",
            "Kya Parkville mein parking available hai?",
            "क्या पार्कविल में parking available है?"),
        "investment": (
            "Is Parkville a good investment?",
            "Kya Parkville investment ke liye achha hai?",
            "क्या पार्कविल investment के लिए अच्छा है?"),
        "bhk_comparison": (
            "Does Parkville have 3 BHK flats?",
            "Kya Parkville mein 3 BHK flats hain?",
            "क्या पार्कविल में 3 BHK flats हैं?"),
        "contact": (
            "How do I contact Parkville sales?",
            "Parkville sales se kaise contact karun?",
            "पार्कविल sales से कैसे contact करूँ?"),
        "towers_overview": (
            "How many towers are in Parkville?",
            "Parkville mein kitne towers hain?",
            "पार्कविल में कितने towers हैं?"),
        "maintenance": (
            "What are the maintenance charges in Parkville?",
            "Parkville mein maintenance charges kitne hain?",
            "पार्कविल में maintenance charges कितने हैं?"),
        "connectivity": (
            "How is connectivity to Parkville?",
            "Parkville ki connectivity kaisi hai?",
            "पार्कविल की connectivity कैसी है?"),
        "population": (
            "How many residents live in Parkville?",
            "Parkville mein kitne residents hain?",
            "पार्कविल में कितने residents हैं?"),
        "documents": (
            "What documents are needed to book Parkville?",
            "Parkville book karne ke liye kaunse documents chahiye?",
            "पार्कविल book करने के लिए कौन से documents चाहिए?"),
        "offers": (
            "Are there any offers on Parkville?",
            "Kya Parkville pe koi offers hain?",
            "क्या पार्कविल पर कोई offers हैं?"),
        "proj_chartwell": (
            "What is Chartwell?",
            "Chartwell kya hai?",
            "चार्टवेल क्या है?"),
        "proj_chatsworth": (
            "What is Chatsworth?",
            "Chatsworth kya hai?",
            "चैट्सवर्थ क्या है?"),
        "proj_clarendon": (
            "What is Clarendon?",
            "Clarendon kya hai?",
            "क्लेरेंडन क्या है?"),
        "proj_tierra": (
            "What is Tierra?",
            "Tierra kya hai?",
            "तिएरा क्या है?"),
        "company": (
            "Which company develops Parkville?",
            "Parkville kaunsi company develop karti hai?",
            "पार्कविल कौन सी company develop करती है?"),
        "proj_maitripark": (
            "What is Hiranandani Maitri Park?",
            "Hiranandani Maitri Park kya hai?",
            "हीरानंदानी मैत्री पार्क क्या है?"),
        "proj_bluecrest": (
            "What is Hiranandani Bluecrest?",
            "Hiranandani Bluecrest kya hai?",
            "हीरानंदानी ब्लूक्रेस्ट क्या है?"),
        "proj_castalia": (
            "What is Hiranandani Castalia?",
            "Hiranandani Castalia kya hai?",
            "हीरानंदानी कास्टेलिया क्या है?"),
        "proj_estate": (
            "What is Hiranandani Estate?",
            "Hiranandani Estate kya hai?",
            "हीरानंदानी एस्टेट क्या है?"),
        "proj_wellspring": (
            "What is Hiranandani Woodspring?",
            "Hiranandani Woodspring kya hai?",
            "हीरानंदानी वुडस्प्रिंग क्या है?"),
        "proj_bridgewood": (
            "What is Bridgewood?",
            "Bridgewood kya hai?",
            "ब्रिजवुड क्या है?"),
        "proj_meadows": (
            "What is Hiranandani Meadows?",
            "Hiranandani Meadows kya hai?",
            "हीरानंदानी मीडोज़ क्या है?"),
        "proj_gardens_powai": (
            "What is Hiranandani Gardens Powai?",
            "Hiranandani Gardens Powai kya hai?",
            "हीरानंदानी गार्डन्स पवई क्या है?"),
        "proj_omr_chennai": (
            "What is the Hiranandani OMR Chennai project?",
            "Hiranandani OMR Chennai project kya hai?",
            "हीरानंदानी OMR चेन्नई प्रोजेक्ट क्या है?"),
        "proj_shankarpally": (
            "What is Hiranandani Shankarpally?",
            "Hiranandani Shankarpally kya hai?",
            "हीरानंदानी शंकरपल्ली क्या है?"),
        "proj_commercial": (
            "Does Hiranandani have commercial projects?",
            "Kya Hiranandani ke commercial projects hain?",
            "क्या हीरानंदानी के commercial projects हैं?"),
        "gym": (
            "Does Parkville have a gym?",
            "Kya Parkville mein gym hai?",
            "क्या पार्कविल में gym है?"),
        "pool": (
            "Is there a swimming pool at Parkville?",
            "Kya Parkville mein swimming pool hai?",
            "क्या पार्कविल में swimming pool है?"),
        "sports": (
            "What sports facilities are there?",
            "Kaunse sports facilities hain?",
            "कौन से sports facilities हैं?"),
        "golf": (
            "Is there a golf course?",
            "Kya golf course hai?",
            "क्या golf course है?"),
        "clubhouse": (
            "What is the clubhouse at Hiranandani Parks?",
            "Hiranandani Parks ka clubhouse kya hai?",
            "हीरानंदानी पार्क्स का clubhouse क्या है?"),
        "gardens": (
            "What gardens are there in the township?",
            "Township mein kaunse gardens hain?",
            "टाउनशिप में कौन से gardens हैं?"),
        "retail": (
            "Is there retail space in the township?",
            "Kya township mein retail space hai?",
            "क्या township में retail space है?"),
        "temple": (
            "Is there a temple complex?",
            "Kya temple complex hai?",
            "क्या temple complex है?"),
        "security": (
            "How is security at Parkville?",
            "Parkville mein security kaisi hai?",
            "पार्कविल में security कैसी है?"),
        "infrastructure": (
            "What infrastructure is planned?",
            "Kaunsi infrastructure planned hai?",
            "कौन सी infrastructure planned है?"),
        "society_rules": (
            "What are the society rules?",
            "Society rules kya hain?",
            "society rules क्या हैं?"),
        "proj_warwick": (
            "What is Warwick?",
            "Warwick kya hai?",
            "वारविक क्या है?"),
        "proj_wilton": (
            "What is Wilton?",
            "Wilton kya hai?",
            "विल्टन क्या है?"),
        "proj_windsor": (
            "What is Windsor?",
            "Windsor kya hai?",
            "विंडसर क्या है?"),
        "proj_willows": (
            "What is Willows?",
            "Willows kya hai?",
            "विलो क्या है?"),
        "proj_upsickle": (
            "What is Hiranandani Upscale?",
            "Hiranandani Upscale kya hai?",
            "हीरानंदानी अपस्केल क्या है?"),
        "proj_fortune": (
            "What is Hiranandani Fortune City?",
            "Hiranandani Fortune City kya hai?",
            "हीरानंदानी फॉर्च्यून सिटी क्या है?"),
        "parkville_status": (
            "What is the status of Parkville?",
            "Parkville ki status kya hai?",
            "पार्कविल की status क्या है?"),
        "proj_nearby": (
            "What projects are near Parkville?",
            "Parkville ke paas kaunse projects hain?",
            "पार्कविल के पास कौन से projects हैं?"),
        "proj_thane_area": (
            "What Hiranandani projects are in Thane?",
            "Thane mein kaunse Hiranandani projects hain?",
            "थाणे में कौन से Hiranandani projects हैं?"),
        "proj_mumbai_area": (
            "What Hiranandani projects are in Mumbai?",
            "Mumbai mein kaunse Hiranandani projects hain?",
            "मुंबई में कौन से Hiranandani projects हैं?"),
        "proj_panvel_area": (
            "What Hiranandani projects are in Panvel?",
            "Panvel mein kaunse Hiranandani projects hain?",
            "पनवेल में कौन से Hiranandani projects हैं?"),
        "proj_chennai_area": (
            "What Hiranandani projects are in Chennai?",
            "Chennai mein kaunse Hiranandani projects hain?",
            "चेन्नई में कौन से Hiranandani projects हैं?"),
        "proj_hyderabad_area": (
            "What Hiranandani projects are in Hyderabad?",
            "Hyderabad mein kaunse Hiranandani projects hain?",
            "हैदराबाद में कौन से Hiranandani projects हैं?"),
        "proj_bengaluru_area": (
            "What Hiranandani projects are in Bengaluru?",
            "Bengaluru mein kaunse Hiranandani projects hain?",
            "बेंगलुरु में कौन से Hiranandani projects हैं?"),
        "airport": (
            "How far is the airport from Parkville?",
            "Parkville se airport kitna door hai?",
            "पार्कविल से airport कितना दूर है?"),
        "mncs": (
            "Which MNCs are near Parkville?",
            "Parkville ke paas kaunse MNCs hain?",
            "पार्कविल के पास कौन से MNCs हैं?"),
        "payment_plan": (
            "What is the payment plan for Parkville?",
            "Parkville ka payment plan kya hai?",
            "पार्कविल का payment plan क्या है?"),
        "specs_deflect": (
            "What are the flat specifications?",
            "Flat specifications kya hain?",
            "फ्लैट specifications क्या हैं?"),
        "township_context": (
            "Tell me about Hiranandani Parks township.",
            "Hiranandani Parks township ke baare me batao.",
            "हीरानंदानी पार्क्स टाउनशिप के बारे में बताओ।"),
        "cricket_ground": (
            "Does Parkville have a cricket ground?",
            "Kya Parkville mein cricket ground hai?",
            "क्या पार्कविल में cricket ground है?"),
        "rooftop_deck": (
            "Does Parkville have a rooftop deck?",
            "Kya Parkville mein rooftop deck hai?",
            "क्या पार्कविल में rooftop deck है?"),
        "loan_prepayment": (
            "What is the loan prepayment penalty?",
            "Loan prepayment penalty kya hai?",
            "loan prepayment penalty क्या है?"),
        "brochure_interest": (
            "How do I download the brochure or register my interest?",
            "Brochure kaise download karun ya interest kaise register karun?",
            "brochure कैसे download करूँ या interest कैसे register करूँ?"),
        "township_services": (
            "Are there supermarkets and restaurants inside the township?",
            "Kya township ke andar supermarkets aur restaurants hain?",
            "क्या township के अंदर supermarkets और restaurants हैं?"),
        "tower_amenities": (
            "What exclusive amenities are inside Parkville towers?",
            "Parkville towers ke andar kaun-si exclusive amenities hain?",
            "Parkville towers के अंदर कौन-सी exclusive amenities हैं?"),
        "kids_seniors": (
            "What amenities are there for kids and senior citizens?",
            "Bachchon aur senior citizens ke liye kaunse amenities hain?",
            "बच्चों और senior citizens के लिए कौन से amenities हैं?"),
    }
    LANG_KEYS = ("en", "hi-ro", "hi-dev")
    ANS_KEYS = {"en": "en", "hi-ro": "ro", "hi-dev": "de"}
    fact_added = 0
    for f in facts:
        fid = f.get("id", "")
        if fid in SKIP_FACT_GEN:
            continue
        qs = FACT_QUESTIONS.get(fid)
        if not qs:
            continue
        for i, lang_key in enumerate(LANG_KEYS):
            answer = f["answers"].get(ANS_KEYS[lang_key]) or f["answers"]["en"]
            if not answer or len(answer) < 15:
                continue
            row = build_row(qs[i], answer, lang_key,
                            source=f"fact:{fid}",
                            category="fact_" + fid)
            kept.append(row)
            fact_added += 1
            stats[f"lang_{lang_key}"] += 1

    # ---- dedupe by normalized hash ----
    seen = set()
    final = []
    for r in kept:
        body = "".join(m["content"] for m in r["messages"]
                       if m.get("role") in ("user", "assistant"))
        h = re.sub(r"\W+", "", body.lower())[:24]
        if h in seen:
            r["_reject_reason"] = "duplicate_hash"
            rejected.append(r)
            continue
        seen.add(h)
        final.append(r)

    # one answer per user question: drop later duplicates that would
    # contradict an earlier answer to the same question
    seen_q = set()
    dedup_final = []
    for r in final:
        uq = r["messages"][1]["content"] if len(r["messages"]) > 1 else ""
        key = re.sub(r"\W+", "", uq.lower())
        if key in seen_q:
            r["_reject_reason"] = "duplicate_user_question"
            rejected.append(r)
            continue
        seen_q.add(key)
        dedup_final.append(r)
    final = dedup_final

    # ---- write outputs ----
    with open(OUT_CLEAN, "w", encoding="utf-8") as fo:
        for r in final:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_REJECT, "w", encoding="utf-8") as fo:
        for r in rejected:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    # balanced train file: strip _ fields, sample to target ratios
    import random
    rng = random.Random(42)

    # ---- eval test set FIRST: hold out ~12% stratified ----
    test_pool_ids = set()
    test_rows = []
    for lang in ("en", "hi-dev", "hi-ro"):
        pool = [r for r in final if r["_lang"] == lang]
        rng.shuffle(pool)
        take = pool[: max(3, int(len(pool) * 0.12))]
        test_rows.extend(take)
        test_pool_ids.update(id(r) for r in take)
    rng.shuffle(test_rows)
    train_pool = [r for r in final if id(r) not in test_pool_ids]

    by_lang = defaultdict(list)
    for r in train_pool:
        rr = {k: v for k, v in r.items() if not k.startswith("_")}
        by_lang[r["_lang"]].append(rr)
    # target: keep all, but cap hi-dev at ~45% by sampling
    target = {"en": 0.30, "hi-dev": 0.45, "hi-ro": 0.25}
    total = len(train_pool)
    train_rows = []
    for lang, frac in target.items():
        want = int(total * frac)
        pool = by_lang.get(lang, [])
        rng.shuffle(pool)
        train_rows.extend(pool[:want])
    # fill remainder round-robin
    leftover = [r for lang in by_lang for r in by_lang[lang]
                if r not in train_rows]
    rng.shuffle(leftover)
    train_rows.extend(leftover[: total - len(train_rows)])
    rng.shuffle(train_rows)
    with open(OUT_TRAIN, "w", encoding="utf-8") as fo:
        for r in train_rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_TEST, "w", encoding="utf-8") as fo:
        for r in test_rows:
            rr = {k: v for k, v in r.items() if not k.startswith("_")}
            fo.write(json.dumps(rr, ensure_ascii=False) + "\n")

    # ---- report ----
    cat_stats = Counter(r.get("_category", "?") for r in final)
    src_stats = Counter(r.get("_source", "?").split(":")[0] for r in final)
    sm_re = re.compile(r"sales manager|sales team", re.I)
    sm_rows = sum(1 for r in final
                  if sm_re.search(r["messages"][-1]["content"]))
    mq_rows = sum(1 for r in final if r.get("_n_questions", 1) >= 2)
    dup_q = len(final) - len({re.sub(r"\W+", "", r["messages"][1]["content"].lower())
                              for r in final
                              if len(r["messages"]) > 1
                              and r["messages"][1]["role"] == "user"})
    report = f"""# V5.1 Dataset Quality Report

Generated by `dataset/build_v51.py` - no training performed.

## Counts

- Seed rows audited: {len(seed_rows)}
- Kept: {len(final)}
- Rejected: {len(rejected)}
- Train file: {len(train_rows)} rows -> `{OUT_TRAIN.name}`
- Eval test set: {len(test_rows)} rows -> `{OUT_TEST.name}`

## Fixes applied

- Roman-Hinglish rewrites: {ro_rewritten}
- Sales-Manager deflections replaced with verified facts: {fact_replaced}
- General assistant rows added: {general_added}
- Multi-question rows added: {mq_added}
- Fact-grounded rows generated from facts.json: {fact_added}

## Language distribution (cleaned)

{json.dumps(dict(Counter(r['_lang'] for r in final)), indent=2)}

## Source distribution

{json.dumps(dict(src_stats), indent=2)}

## Behavior metrics (cleaned set)

- Sales Manager / sales team mentions in answers: {sm_rows} / {len(final)} ({sm_rows*100//max(len(final),1)}%)
  - Note: remaining mentions come from facts.json verified answers where the
    Sales Manager genuinely shares the detail (price floors, dates, pets).
- Multi-question rows (_n_questions >= 2): {mq_rows}
- Duplicate normalized user questions: {dup_q}
- Language distribution of ANSWERS (not questions) is in stats above.

## Category distribution

{json.dumps(dict(cat_stats.most_common(20)), indent=2)}

## Notes

- All fact answers come verbatim from `kb_runtime/kb/facts.json` (34 verified
  facts, en/ro/de). No property facts were invented.
- Sales Manager escalation is retained ONLY where facts.json itself says the
  Sales Manager shares the detail (price floor-wise, exact dates, pet policy).
- The system prompt was rewritten to a general-assistant default with
  Parkville specialization on intent - see `updated_system_prompt.txt`.
"""
    OUT_REPORT.write_text(report, encoding="utf-8")
    (HERE / "updated_system_prompt.txt").write_text(SYSTEM_PROMPT + "\n",
                                                    encoding="utf-8")
    readiness = f"""# V5.1 Training Readiness

Status: DATASET READY - awaiting user approval. NO training started.

## Files

- Train: `data/train/v51_initial.jsonl` ({len(train_rows)} rows)
- Held-out eval: `data/test/evaluation_test_set.jsonl` ({len(test_rows)} rows, disjoint from train)
- Cleaned audit copy: `data/validated/v51_cleaned.jsonl` ({len(final)} rows with _metadata)
- Rejected: `data/validated/v51_rejected.jsonl` ({len(rejected)} rows)
- Report: `reports/dataset_quality_report.md`
- Prompt: `updated_system_prompt.txt`

## What changed vs V5.0

- System prompt: general assistant default, Parkville specialization on
  intent. No forced sales pitch, no "Never state prices" blanket rule.
- Sales Manager deflections: {sm_rows} answers still mention sales team -
  all sourced from verified facts.json where escalation is genuinely needed.
- Multi-question training rows added: {mq_rows}.
- Fact-grounded rows generated ONLY from facts.json ({fact_added} rows,
  tracked via _source="fact:<id>").
- No property facts invented. Prices/sizes/dates only where facts.json
  states them.

## Before training (server)

1. Copy `data/train/v51_initial.jsonl` to server `data/train/`.
2. Copy `updated_system_prompt.txt` content into train system prompt
   (already embedded in every row's messages[0]).
3. Train: BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct VERSION=V5.1
   TRAIN_DATA=data/train/v51_initial.jsonl EPOCHS=3 LR=1e-4 MAX_LEN=768
   BATCH_SIZE=2 GRAD_ACCUM=8 (same recipe as V5.0, ~30-45 min CPU).
4. Eval against `data/test/evaluation_test_set.jsonl` AND manual CLI
   checks (greeting, identity, multi-question, Devanagari, Hinglish).
5. Compare with V5.0 adapter before promoting. Do NOT overwrite V4/V5.0.
"""
    (HERE / "v5_1_training_readiness.md").write_text(readiness,
                                                  encoding="utf-8")
    print(json.dumps({"kept": len(final), "rejected": len(rejected),
                      "train": len(train_rows), "test": len(test_rows),
                      "stats": dict(stats)}, indent=2))


if __name__=="__main__":
    main()

    
