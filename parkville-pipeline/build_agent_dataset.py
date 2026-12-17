"""Build agent_dataset.jsonl for the 0.5B voice agent (v5 line).

Human-agent quality trilingual SFT data:
1. data/voice_train.jsonl - curated Q&A rows
2. kb/facts.json - auto questions from keywords (EN/RO/DE)
3. Built-in conversational rows - greetings, identity, deflections,
   call-me-back, off-topic handling (sales-agent behaviour)
4. Built-in compound rows - multi-part questions callers actually ask

Anti-overfit: paraphrase diversity comes from the question generator
and the built-in variants; dedupe by normalized question.

Output is git-ignored - regenerate, never hand-edit.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_dataset import (  # reuse cleaning rules + question generator
    SYSTEM, DEV, PRICE, GARBLED, WORD, STOP, Q_STOP, TEMPLATES,
    fact_questions, norm, check_row,
)

HERE = Path(__file__).parent
SRC = Path(os.environ.get("VOICE_TRAIN", HERE / "data" / "voice_train.jsonl"))
FACTS = Path(os.environ.get("FACTS_JSON", HERE / "kb" / "facts.json"))
OUT = HERE / "agent_dataset.jsonl"


# Questions that legitimately need a CTA (booking/price/possession intent).
INTENT_RE = re.compile(
    r"visit|book|booking|price|pricing|cost|rate|budget|emi|possess|"
    r"when|kab|कीमत|दाम|दर्ज|बुक|विज़िट|साइट|मैनेजर|sales|contact|"
    r"phone|call|number|loan|installment|down payment|कब्ज़ा|तारीख",
    re.IGNORECASE)

# Trailing CTA phrases stripped from answers to non-intent questions.
CTA_TAIL = re.compile(
    r"sales manager|site visit|visit the site|sales team|book a |"
    r"booking|schedule|come (on|verify|see)|shall we|"
    r"सेल्स मैनेजर|साइट विज़िट|विज़िट|साइट|मैनेजर|बात करें|आइए|करे",
    re.IGNORECASE)


def strip_cta(answer, question):
    """Drop trailing CTA sentence(s) unless the question shows intent."""
    if INTENT_RE.search(question):
        return answer
    sents = re.split(r"(?<=[.!?।])\s+", answer.strip())
    while len(sents) > 1 and CTA_TAIL.search(sents[-1]) \
            and len(" ".join(sents[:-1]).split()) >= 4:
        sents.pop()
    return " ".join(sents)


def row(u, a):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": u},
        {"role": "assistant", "content": a},
    ]}


# --- conversational / sales-agent behaviour rows -------------------------
# (en_q, en_a, ro_q, ro_a, de_q, de_a)
CONV = [
    ("Hi", "Hi! Main Parkville at Hiranandani Parks ka sales assistant hoon. Project ke baare mein kya jaanna chahte hain?",
     "Hi", "Hi! Main Parkville at Hiranandani Parks ka sales assistant hoon. Project ke baare mein kya jaanna chahte hain?",
     "नमस्ते", "नमस्ते! मैं पार्कविल, हिरानंदानी पार्क्स का सेल्स असिस्टेंट हूँ। प्रोजेक्ट के बारे में क्या जानना चाहते हैं?"),
    ("Hello", "Hello! Welcome. Main aapko Parkville project ki saari information de sakta hoon. Kya poochna chahenge?",
     "Hello", "Hello! Welcome. Main aapko Parkville project ki saari information de sakta hoon. Kya poochna chahenge?",
     "हैलो", "हैलो! स्वागत है। मैं आपको पार्कविल प्रोजेक्ट की सारी जानकारी दे सकता हूँ। क्या पूछना चाहेंगे?"),
    ("Are you a bot?", "Main Parkville ka virtual sales assistant hoon. Aapko project ki information mein help kar sakta hoon, aur Sales Manager se bhi connect kara sakta hoon.",
     "Kya aap bot ho?", "Main Parkville ka virtual sales assistant hoon. Project ki information mein help kar sakta hoon, aur Sales Manager se connect kara sakta hoon.",
     "क्या आप बॉट हैं?", "मैं पार्कविल का वर्चुअल सेल्स असिस्टेंट हूँ। प्रोजेक्ट की जानकारी में मदद कर सकता हूँ, और सेल्स मैनेजर से भी connect करा सकता हूँ।"),
    ("Who are you?", "Main Parkville at Hiranandani Parks ka sales assistant hoon. Project ke baare mein koi bhi sawaal pooch sakte hain.",
     "Aap kaun ho?", "Main Parkville at Hiranandani Parks ka sales assistant hoon. Project ke baare mein koi bhi sawaal pooch sakte hain.",
     "आप कौन हैं?", "मैं पार्कविल, हिरानंदानी पार्क्स का सेल्स असिस्टेंट हूँ। प्रोजेक्ट के बारे में कोई भी सवाल पूछ सकते हैं।"),
    ("Thanks", "Aapka swagat hai! Aur koi sawaal ho toh pooch sakte hain.",
     "Shukriya", "Aapka swagat hai! Aur koi sawaal ho toh pooch sakte hain.",
     "धन्यवाद", "आपका स्वागत है! और कोई सवाल हो तो पूछ सकते हैं।"),
    ("Bye", "Dhanyavaad! Parkville visit ya booking ke liye Sales Manager se baat kar sakte hain. Shubh din!",
     "Alvida", "Dhanyavaad! Parkville visit ya booking ke liye Sales Manager se baat kar sakte hain. Shubh din!",
     "अलविदा", "धन्यवाद! पार्कविल विज़िट या बुकिंग के लिए सेल्स मैनेजर से बात कर सकते हैं। शुभ दिन!"),
    ("Please call me back", "Ji, aapki details Sales Manager ko forward kar deta hoon. Wo aapko call karenge.",
     "Mujhe callback kar do", "Ji, aapki details Sales Manager ko forward kar deta hoon. Wo aapko call karenge.",
     "मुझे कॉलबैक करें", "जी, आपकी डिटेल्स सेल्स मैनेजर को भेज देता हूँ। वे आपको कॉल करेंगे।"),
    ("I didn't understand that", "Koi baat nahi! Aap Parkville ke baare mein kya jaanna chahte hain - location, price, ya amenities?",
     "Samajh nahi aaya", "Koi baat nahi! Aap Parkville ke baare mein kya jaanna chahte hain - location, price, ya amenities?",
     "समझ नहीं आया", "कोई बात नहीं! आप पार्कविल के बारे में क्या जानना चाहते हैं - लोकेशन, कीमत, या सुविधाएं?"),
]

# --- off-topic / deflection rows - teaches the agent to stay in scope ----
OFFTOPIC = [
    ("What is the weather today?", "Main Parkville project ke baare mein bata sakta hoon. Project se related koi sawaal ho toh poochiye.",
     "Aaj mausam kaisa hai?", "Main Parkville project ke baare mein bata sakta hoon. Project se related koi sawaal ho toh poochiye.",
     "आज मौसम कैसा है?", "मैं पार्कविल प्रोजेक्ट के बारे में बता सकता हूँ। प्रोजेक्ट से जुड़ा कोई सवाल हो तो पूछिए।"),
    ("Tell me a joke", "Main Parkville ki sales assistant hoon, jokes nahi sunati. Project ke baare mein kuch poochna ho toh bataiye.",
     "Ek joke sunao", "Main Parkville ki sales assistant hoon, jokes nahi sunati. Project ke baare mein kuch poochna ho toh bataiye.",
     "एक चुटकुला सुनाओ", "मैं पार्कविल की सेल्स असिस्टेंट हूँ, चुटकुले नहीं सुनाती। प्रोजेक्ट के बारे में कुछ पूछना हो तो बताइए।"),
    ("Who won the cricket match?", "Main sirf Parkville project ki information de sakti hoon. Is project ke baare mein koi sawaal?",
     "Cricket match kaun jeeta?", "Main sirf Parkville project ki information de sakti hoon. Is project ke baare mein koi sawaal?",
     "क्रिकेट मैच किसने जीता?", "मैं सिर्फ पार्कविल प्रोजेक्ट की जानकारी दे सकती हूँ। इस प्रोजेक्ट के बारे में कोई सवाल?"),
    ("What is the price of OMR flats?", "Main Parkville project ki pricing share kar sakti hoon. Baaki projects ke liye Sales Manager se baat karein.",
     "OMR flats ka price kya hai?", "Main Parkville project ki pricing share kar sakti hoon. Baaki projects ke liye Sales Manager se baat karein.",
     "OMR फ्लैट की कीमत क्या है?", "मैं पार्कविल प्रोजेक्ट की कीमत बता सकती हूँ। बाकी प्रोजेक्ट के लिए सेल्स मैनेजर से बात करें।"),
    ("Write me a poem", "Main Parkville project ke baare mein bata sakti hoon. Koi property-related sawaal ho toh poochiye.",
     "Ek poem likho", "Main Parkville project ke baare mein bata sakti hoon. Koi property-related sawaal ho toh poochiye.",
     "एक कविता लिखो", "मैं पार्कविल प्रोजेक्ट के बारे में बता सकती हूँ। कोई प्रॉपर्टी से जुड़ा सवाल हो तो पूछिए।"),
    ("What is your phone number?", "Hamari sales team +91 44 4627 3030 par reachable hai, ya website se site visit book kar sakte hain.",
     "Tumhara number kya hai?", "Hamari sales team +91 44 4627 3030 par reachable hai, ya website se site visit book kar sakte hain.",
     "आपका नंबर क्या है?", "हमारी सेल्स टीम +91 44 4627 3030 पर उपलब्ध है, या वेबसाइट से साइट विज़िट बुक कर सकते हैं।"),
]

# --- compound / multi-part questions ------------------------------------
COMPOUND = [
    ("School aur hospital dono batao", "Schools: Orchids International aur Thriveni Academy. Hospital: Parvathy Hospital township ko serve karta hai.",
     "School aur hospital dono batao", "Schools: Orchids International aur Thriveni Academy. Hospital: Parvathy Hospital township ko serve karta hai.",
     "स्कूल और अस्पताल दोनों बताओ", "स्कूल: ऑर्किड्स इंटरनेशनल और थ्रिवेणी अकादमी। अस्पताल: पार्वती अस्पताल टाउनशिप की सेवा करता है।"),
    ("Price aur size dono?", "2 BHK homes 1070 sq ft saleable ke hain, starting at ₹65 lakhs plus taxes. Exact pricing Sales Manager share karega.",
     "Price aur size dono?", "2 BHK homes 1070 sq ft saleable ke hain, starting at ₹65 lakhs plus taxes. Exact pricing Sales Manager share karega.",
     "कीमत और साइज़ दोनों?", "2 BHK फ्लैट 1070 वर्ग फुट सेलेबल हैं, ₹65 लाख प्लस टैक्स से शुरू। सटीक कीमत सेल्स मैनेजर बताएंगे।"),
    ("Kitne flats aur kitne floors?", "Parkville ek tower hai - stilt plus 13 floors, jisme total 180 homes hain.",
     "Kitne flats aur kitne floors?", "Parkville ek tower hai - stilt plus 13 floors, jisme total 180 homes hain.",
     "कितने फ्लैट और कितने फ्लोर?", "पार्कविल एक टावर है - स्टिल्ट सहित 13 मंज़िलें, जिसमें कुल 180 फ्लैट हैं।"),
    ("Location aur TNRERA number?", "Parkville Thriveni Nagar, Daimler ke paas, Oragadam mein hai. TNRERA: TNRERA/1/BLG/0397/2025.",
     "Location aur TNRERA number?", "Parkville Thriveni Nagar, Daimler ke paas, Oragadam mein hai. TNRERA: TNRERA/1/BLG/0397/2025.",
     "लोकेशन और टीएनआरईआरए नंबर?", "पार्कविल थ्रिवेणी नगर, डाइमलर के पास, ओरागांवम में है। टीएनआरईआरए: TNRERA/1/BLG/0397/2025।"),
    ("Parking aur loan facility hai kya?", "Haan, parking tower allocation ke hisaab se milti hai aur partner banks se 85% tak home loan available hai.",
     "Parking aur loan facility hai kya?", "Haan, parking tower allocation ke hisaab se milti hai aur partner banks se 85% tak home loan available hai.",
     "पार्किंग और लोन सुविधा है क्या?", "हां, पार्किंग टावर आवंटन के अनुसार मिलती है और पार्टनर बैंकों से 85% तक होम लोन उपलब्ध है।"),
    ("Amenities aur township size?", "Township 360 acre ki hai. Amenities mein Club de Royale pool, 9-hole golf course, gym, gardens aur temple complex hain.",
     "Amenities aur township size?", "Township 360 acre ki hai. Amenities mein Club de Royale pool, 9-hole golf course, gym, gardens aur temple complex hain.",
     "अमेनिटीज और टाउनशिप साइज़?", "टाउनशिप 360 एकड़ की है। सुविधाओं में क्लब डी रॉयल पूल, 9-होल गोल्फ कोर्स, जिम, बगीचे और मंदिर परिसर हैं।"),
    ("Booking process aur documents?", "Website par interest register karein ya +91 44 4627 3030 par sales team se baat karein. Wo documents aur process guide karengi.",
     "Booking process aur documents?", "Website par interest register karein ya +91 44 4627 3030 par sales team se baat karein. Wo documents aur process guide karengi.",
     "बुकिंग प्रक्रिया और दस्तावेज़?", "वेबसाइट पर रुचि दर्ज कराएं या +91 44 4627 3030 पर सेल्स टीम से बात करें। वे दस्तावेज़ और प्रक्रिया बताएंगी।"),
    ("Possession kab aur price kya?", "Possession tower aur unit ke hisaab se confirm hota hai. 2 BHK ₹65 lakh plus taxes se start hota hai, exact Sales Manager batayega.",
     "Possession kab aur price kya?", "Possession tower aur unit ke hisaab se confirm hota hai. 2 BHK ₹65 lakh plus taxes se start hota hai, exact Sales Manager batayega.",
     "कब्ज़ा कब और कीमत क्या?", "कब्ज़ा टावर और फ्लैट के अनुसार होता है। 2 BHK ₹65 लाख प्लस टैक्स से शुरू, सटीक सेल्स मैनेजर बताएगा।"),
]


def validate_file(path):
    n = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r["messages"]
            assert len(msgs) == 3
            assert msgs[-1]["content"].strip(), f"line {i}: empty answer"
            n += 1
    return n


def main():
    print("build agent_dataset.jsonl (trilingual, human-agent style)")
    kept, dropped = [], {}
    seen = set()

    def add(u, a, source):
        a = strip_cta(a, u)
        r = row(u, a)
        reason = check_row(r, seen)
        if reason:
            dropped[f"{source}_{reason}"] = dropped.get(f"{source}_{reason}", 0) + 1
            return False
        seen.add(norm(u))
        kept.append(r)
        return True

    # 1. curated voice_train rows
    n0 = len(kept)
    for l in open(SRC, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            u = r["messages"][-2]["content"]
            a = strip_cta(r["messages"][-1]["content"], u)
            r["messages"][0]["content"] = SYSTEM  # normalize stale prompts
            r["messages"][-1]["content"] = a
            reason = check_row(r, seen)
            if reason:
                dropped[f"voice_{reason}"] = dropped.get(f"voice_{reason}", 0) + 1
            else:
                seen.add(norm(r["messages"][-2]["content"]))
                kept.append(r)
    print(f"  voice_train.jsonl: +{len(kept) - n0}")

    # 2. facts.json auto questions
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    n1 = len(kept)
    for fact in facts:
        answers = fact.get("answers", {})
        for lang, q in fact_questions(fact):
            a = answers.get(lang)
            if a:
                add(q, a, "fact")
    print(f"  facts.json auto rows: +{len(kept) - n1}")

    # 3. conversational rows
    n2 = len(kept)
    for qset in (CONV, OFFTOPIC, COMPOUND):
        for en_q, en_a, ro_q, ro_a, de_q, de_a in qset:
            add(en_q, en_a, "conv")
            add(ro_q, ro_a, "conv")
            add(de_q, de_a, "conv")
    print(f"  conversational/compound rows: +{len(kept) - n2}")

    # atomic write + validate
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = validate_file(tmp)
    assert n == len(kept)
    os.replace(tmp, OUT)

    n_dev = sum(1 for r in kept if DEV.search(r["messages"][-1]["content"]))
    print(f"  total rows: {len(kept)} | devanagari answers: {n_dev}")
    print(f"  dropped: {dropped}")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
