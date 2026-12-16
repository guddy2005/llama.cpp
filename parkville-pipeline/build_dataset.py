"""Build parkville_dataset.jsonl from existing rows + verified facts.

Cleaning rules per row:
- valid JSON with system/user/assistant messages
- assistant reply <= 22 words
- reply ends with a site-visit / Sales Manager CTA
- no price-like tokens (lakh, crore, rs, %, rupee)
- no replacement chars or garbled tokens
- user Devanagari <=> assistant Devanagari script match
- dedupe by normalized user prompt

Only VERIFIED_FACTS below are added as new rows - scraped_facts.json is
reference material for humans, never auto-converted into training rows.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SRC = Path(os.environ.get("VOICE_TRAIN", HERE / "data" / "voice_train.jsonl"))
OUT = HERE / "parkville_dataset.jsonl"

DEV = re.compile(r"[\u0900-\u097F]")
PRICE = re.compile(r"\b(lakh|lac|crore|rupees?|rs)\b|₹|%", re.IGNORECASE)
CTA = ("site visit", "sales manager", "विज़िट", "साइट", "मैनेजर", "visit")
GARBLED = re.compile(r"�|Ã.|â€")

SYSTEM = ("You are a helpful voice sales assistant for the Parkville community at "
          "Hiranandani Parks, Oragadam. Rules: match the caller's language and script - "
          "English callers get English, Roman Hindi callers get Roman Hindi, Devanagari "
          "Hindi callers get pure Devanagari Hindi. Keep replies short and natural, maximum "
          "22 words, easy to understand on a voice call. Never state prices or possession "
          "dates yourself; suggest the Sales Manager or a site visit instead. Never add "
          "unconfirmed project or builder names. End every reply with a clear call to "
          "action to visit the site or connect with the Sales Manager.")

# Verified facts only (from the official FAQ the user provided). Each entry is
# (en_q, en_a, ro_q, ro_a, deva_q, deva_a). All answers <= 22 words, end with CTA.
VERIFIED_FACTS = [
    ("What is Parkville?",
     "Parkville is a residential cluster in Hiranandani Parks, Oragadam, with SmartFit homes. Shall we plan a site visit?",
     "Parkville kya hai?",
     "Parkville Hiranandani Parks, Oragadam mein ek residential cluster hai with SmartFit homes. Site visit book karein?",
     "पार्कविल क्या है?",
     "पार्कविल हिरानंदानी पार्क्स, ओरागांवम में एक आवासीय समूह है, जिसमें स्मार्टफिट घर हैं। क्या आप साइट विज़िट पर आएंगे?"),
    ("How big are the flats?",
     "The 2 BHK homes are 1070 sq ft saleable, designed for smart space use. Our Sales Manager can share floor plans.",
     "Flat ka size kya hai?",
     "2 BHK homes 1070 sq ft saleable area ke hain, smart space use ke saath. Floor plans Sales Manager denge.",
     "फ्लैट का साइज़ क्या है?",
     "दो बेडरूम के फ्लैट 1070 वर्ग फीट के हैं, जिसमें स्मार्ट स्पेस प्लानिंग है। नक्शा देखने साइट विज़िट पर आइिए।"),
    ("Which schools are in the township?",
     "Two schools: Orchids International School with CBSE plus Cambridge, and Thriveni Academy with CBSE. Visit the site to see them.",
     "Schools kaun se hain?",
     "Do schools hain: Orchids International School (CBSE + Cambridge) aur Thriveni Academy (CBSE). Model dekhne site visit par aaiye.",
     "स्कूल कौन से हैं?",
     "टाउनशिप में दो स्कूल हैं - ऑर्किड्स इंटरनेशनल स्कूल (सीबीएसई और कैम्ब्रिज) तथा थ्रिवेणी अकादमी (सीबीएसई)। देखने साइट विज़िट पर आइए।"),
    ("Which hospital serves the township?",
     "Parvathy Hospital serves Hiranandani Parks residents with consultancy and care. Our Sales Manager can share more details.",
     "Hospital kaun sa hai?",
     "Parvathy Hospital Hiranandani Parks residents ki care karta hai. Details ke liye Sales Manager se baat karein.",
     "हॉस्पिटल कौन सा है?",
     "पार्वती अस्पताल हिरानंदानी पार्क्स के निवासियों की देखभाल करता है। ज़्यादा जानकारी के लिए सेल्स मैनेजर से बात करें।"),
    ("Is Parkville part of a bigger township?",
     "Yes, Parkville is a new launch inside the 360-acre Hiranandani Parks township, built in phases. See the progress on a site visit.",
     "Kya ye bade township ka part hai?",
     "Haan, Parkville 360-acre Hiranandani Parks township ka naya launch hai jo phases mein ban raha hai. Progress dekhne site visit par aaiye.",
     "क्या यह बड़े टाउनशिप का हिस्सा है?",
     "हां, पार्कविल 360 एकड़ की हिरानंदानी पार्क्स टाउनशिप का नया लॉन्च है। प्रगति देखने साइट विज़िट पर आइए।"),
    ("What is the MinMax philosophy?",
     "MinMax means maximum township benefits with minimal waste in space, time and resources. Our Sales Manager can explain it further.",
     "MinMax philosophy kya hai?",
     "MinMax ka matlab hai maximum township benefits aur minimum waste, smart design ke saath. Sales Manager aur explain kar sakte hain.",
     "मिनमैक्स का क्या मतलब है?",
     "मिनमैक्स का मतलब है अधिकतम लाभ और न्यूनतम बर्बादी, स्मार्ट डिज़ाइन के साथ। सेल्स मैनेजर और समझा सकते हैं।"),
    ("Are the homes Vastu compliant?",
     "Yes, all Parkville homes are designed per Vastu principles for harmony and positive energy. Come verify on a site visit.",
     "Vastu compliant hai kya?",
     "Haan, saare homes Vastu principles ke hisaab se design kiye gaye hain. Khud verify karne site visit par aaiye.",
     "क्या घर वास्तु-अनुरूप हैं?",
     "हां, सभी घर वास्तु सिद्धांतों के अनुसार डिज़ाइन किए गए हैं। खुद जाँचने के लिए साइट विज़िट पर आइए।"),
    ("What township amenities are there?",
     "The township adds Club de Royale pool, a 9-hole golf course, sports facilities, gardens and temple complex. Come on a site visit.",
     "Township ki amenities kya hain?",
     "Township mein Club de Royale ka pool, 9-hole golf course, sports facilities aur temple complex hai. Dekhne site visit par aaiye.",
     "टाउनशिप में क्या-क्या सुविधाएं हैं?",
     "टाउनशिप में क्लब डी रॉयल का पूल, नौ-होल गोल्फ कोर्स, खेल सुविधाएं और मंदिर परिसर है। खुद देखने साइट विज़िट पर आइए।"),
    ("How do I book a site visit?",
     "Register interest on the website, or contact our sales team to book a site visit.",
     "Site visit kaise book karun?",
     "Website par interest register karein, ya site visit book karne ke liye hamari sales team se baat karein.",
     "साइट विज़िट कैसे बुक करूं?",
     "वेबसाइट पर रुचि दर्ज कराएं, या साइट विज़िट बुक करने के लिए हमारी सेल्स टीम से बात करें।"),
    ("When is possession expected?",
     "Possession timelines vary by tower and unit, so our Sales Manager will confirm the exact schedule for you.",
     "Possession kab hoga?",
     "Possession tower aur unit ke hisaab se hota hai, exact schedule hamare Sales Manager confirm karenge.",
     "कब तक कब्ज़ा मिलेगा?",
     "कब तक कब्ज़ा मिलेगा, यह टावर और फ्लैट पर निर्भर करता है। सही तारीख हमारे सेल्स मैनेजर बताएंगे।"),
    # --- facts verified from hiranandanicommunities.com Parkville page ---
    ("How many floors and homes does Parkville have?",
     "Parkville is a single tower of stilt plus 13 floors with 180 homes. Our Sales Manager can share more details.",
     "Parkville mein kitne floors aur homes hain?",
     "Parkville ek tower hai - stilt plus 13 floors, jisme 180 homes hain. Details ke liye Sales Manager se baat karein.",
     "पार्कविल में कितने फ्लोर और फ्लैट हैं?",
     "पार्कविल एक टावर है - स्टिल्ट सहित 13 मंज़िलें, जिसमें 180 फ्लैट हैं। जानकारी सेल्स मैनेजर देंगे।"),
    ("What is Parkville's carpet area?",
     "Parkville 2 BHK SMARTFIT apartments have carpet areas from 684 sq ft. Our Sales Manager can share floor plans.",
     "Parkville ka carpet area kitna hai?",
     "Parkville ke 2 BHK SMARTFIT flats ka carpet area 684 sq ft se shuru hota hai. Floor plans Sales Manager denge.",
     "पार्कविल का कार्पेट एरिया कितना है?",
     "पार्कविल के दो बेडरूम स्मार्टफिट फ्लैट का कार्पेट एरिया 684 वर्ग फीट से शुरू होता है। नक्शे सेल्स मैनेजर देंगे।"),
    ("Where exactly is Parkville located?",
     "Parkville is inside Hiranandani Parks at Thriveni Nagar, near Daimler, Oragadam. Visit the site to see the location.",
     "Parkville exactly kahan hai?",
     "Parkville Thriveni Nagar, Daimler ke paas, Oragadam mein Hiranandani Parks township ke andar hai. Location dekhne site visit par aaiye.",
     "पार्कविल बिल्कुल कहाँ है?",
     "पार्कविल थ्रिवेणी नगर, डाइमलर के पास, ओरागांवम में हिरानंदानी पार्क्स टाउनशिप के अंदर है। स्थान देखने साइट विज़िट पर आइए।"),
    ("What is Parkville's TNRERA number?",
     "Parkville's TNRERA registration is TNRERA/1/BLG/0397/2025. Our Sales Manager can share the approval documents.",
     "Parkville ka TNRERA number kya hai?",
     "Parkville ka TNRERA registration TNRERA/1/BLG/0397/2025 hai. Approval documents ke liye Sales Manager se baat karein.",
     "पार्कविल का टीएनआरईआरए नंबर क्या है?",
     "पार्कविल का टीएनआरईआरए पंजीकरण TNRERA/1/BLG/0397/2025 है। दस्तावेज़ों के लिए सेल्स मैनेजर से बात करें।"),
    ("What other projects are in Hiranandani Parks?",
     "The township also has Chartwell, Chatsworth and Clarendon 3 BHK towers, plus Tierra villa plots. Our Sales Manager can explain options.",
     "Hiranandani Parks mein aur kaun se projects hain?",
     "Township mein Chartwell, Chatsworth aur Clarendon 3 BHK towers aur Tierra villa plots bhi hain. Options samjhane Sales Manager se baat karein.",
     "हिरानंदानी पार्क्स में और कौन से प्रोजेक्ट हैं?",
     "टाउनशिप में चार्टवेल, चैट्सवर्थ और क्लेरेंडन तीन बेडरूम टावर तथा टिएरा विला प्लॉट भी हैं। विकल्प समझाने सेल्स मैनेजर से बात करें।"),
]


# Extra paraphrased questions per fact, so the model learns facts not strings.
# (fact_index, lang, question) - lang: en / ro / de. Answer reused from the fact.
EXTRA_Q = [
    # 0 - What is Parkville?
    (0, "en", "Tell me about Parkville."),
    (0, "en", "What exactly is Parkville?"),
    (0, "ro", "Parkville ke baare mein batao."),
    (0, "ro", "Parkville exactly kya hai?"),
    (0, "de", "पार्कविल के बारे में बताइए।"),
    (0, "de", "पार्कविल बिल्कुल क्या है?"),
    # 1 - flat size
    (1, "en", "What is the size of Parkville homes?"),
    (1, "ro", "Parkville ke flats ka size kya hai?"),
    (1, "de", "पार्कविल के फ्लैट का साइज़ क्या है?"),
    # 2 - schools
    (2, "en", "Which schools are there in Hiranandani Parks?"),
    (2, "en", "Name the schools inside the township."),
    (2, "ro", "Hiranandani Parks mein kaun se school hain?"),
    (2, "ro", "Township ke andar kaunse schools hain?"),
    (2, "de", "हिरानंदानी पार्क्स में कौन से स्कूल हैं?"),
    (2, "de", "टाउनशिप के अंदर कौन से स्कूल हैं?"),
    # 3 - hospital
    (3, "en", "Which hospital is near Hiranandani Parks?"),
    (3, "en", "What hospital serves the residents?"),
    (3, "ro", "Hiranandani Parks ke paas kaunsa hospital hai?"),
    (3, "de", "हिरानंदानी पार्क्स के पास कौन सा अस्पताल है?"),
    # 4 - 360 acre township
    (4, "en", "How big is Hiranandani Parks township?"),
    (4, "en", "What is the total area of the township?"),
    (4, "ro", "Hiranandani Parks kitna bada township hai?"),
    (4, "de", "हिरानंदानी पार्क्स टाउनशिप कितने एकड़ की है?"),
    # 5 - MinMax
    (5, "en", "Explain the MinMax concept."),
    (5, "ro", "MinMax ka matlab samjhao."),
    # 6 - Vastu
    (6, "en", "Do the homes follow Vastu?"),
    (6, "ro", "Kya homes Vastu ke hisaab se bane hain?"),
    (6, "de", "क्या फ्लैट वास्तु के अनुसार हैं?"),
    # 7 - amenities
    (7, "en", "What facilities does the township offer?"),
    (7, "ro", "Township mein kya-kya facilities hain?"),
    (7, "de", "टाउनशिप में कौन-कौन सी सुविधाएं हैं?"),
    # 8 - site visit
    (8, "en", "How can I visit the site?"),
    (8, "en", "I want to see the project. What should I do?"),
    (8, "ro", "Main site visit kaise book kar sakta hoon?"),
    (8, "de", "मैं साइट विज़िट कैसे बुक कर सकता हूँ?"),
    # 9 - possession
    (9, "en", "When will I get my flat?"),
    (9, "ro", "Possession kab milega?"),
    (9, "de", "मुझे फ्लैट कब मिलेगा?"),
    # 10 - floors/homes
    (10, "en", "How many homes and floors does Parkville have?"),
    (10, "en", "What is the structure of the Parkville tower?"),
    (10, "ro", "Parkville mein total kitne flats hain?"),
    (10, "ro", "Parkville ka tower kitne floors ka hai?"),
    (10, "de", "पार्कविल में कुल कितने फ्लैट हैं?"),
    (10, "de", "पार्कविल टावर कितनी मंज़िलों का है?"),
    # 11 - carpet area
    (11, "en", "What is the carpet area of Parkville flats?"),
    (11, "en", "How much area do the 2 BHK flats have?"),
    (11, "ro", "Parkville ke flats kitne square feet ke hain?"),
    (11, "de", "पार्कविल के फ्लैट कितने वर्ग फुट के हैं?"),
    # 12 - location
    (12, "en", "Where is Parkville located exactly?"),
    (12, "en", "Which area of Oragadam is Parkville in?"),
    (12, "ro", "Parkville kahan located hai exactly?"),
    (12, "de", "पार्कविल बिल्कुल कहाँ स्थित है?"),
    # 13 - TNRERA
    (13, "en", "What is the TNRERA registration of Parkville?"),
    (13, "en", "Can you share the RERA number?"),
    (13, "ro", "Parkville ka TNRERA number batao."),
    (13, "de", "पार्कविल का टीएनआरईआरए नंबर बताइए।"),
    # 14 - other projects
    (14, "en", "What other towers are in the township?"),
    (14, "en", "Besides Parkville, what else is available?"),
    (14, "ro", "Township mein Parkville ke alawa aur kya hai?"),
    (14, "de", "पार्कविल के अलावा टाउनशिप में और क्या है?"),
]


def row(u, a):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": u},
        {"role": "assistant", "content": a},
    ]}


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def clean(rows, source):
    kept, dropped = [], {}
    seen = set()
    for i, r in enumerate(rows):
        def drop(reason):
            dropped[reason] = dropped.get(reason, 0) + 1
        try:
            msgs = r["messages"]
            assert len(msgs) == 3
            u, a = msgs[-2]["content"], msgs[-1]["content"]
        except Exception:
            drop("bad_structure"); continue
        if not isinstance(u, str) or not isinstance(a, str) or not a.strip():
            drop("empty"); continue
        if len(a.split()) > 22:
            drop(">22_words"); continue
        if not any(k in a.lower() for k in CTA):
            drop("no_cta"); continue
        if PRICE.search(a):
            drop("price_like"); continue
        if GARBLED.search(a) or GARBLED.search(u):
            drop("garbled"); continue
        if bool(DEV.search(u)) != bool(DEV.search(a)):
            drop("lang_mismatch"); continue
        key = norm(u)
        if key in seen:
            drop("duplicate"); continue
        seen.add(key)
        kept.append(r)
    print(f"  {source}: kept {len(kept)}/{len(rows)}; dropped {dropped}")
    return kept


def main():
    print("STEP 2/4: build parkville_dataset.jsonl")
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
    kept = clean(rows, "voice_train.jsonl")

    # add verified-fact rows (3 languages per fact)
    added = 0
    answers = {"en": 1, "ro": 3, "de": 5}
    seen_norm = {norm(r["messages"][-2]["content"]) for r in kept}
    for idx, fact in enumerate(VERIFIED_FACTS):
        en_q, en_a, ro_q, ro_a, de_q, de_a = fact
        for u, a in ((en_q, en_a), (ro_q, ro_a), (de_q, de_a)):
            if norm(u) not in seen_norm:
                kept.append(row(u, a)); seen_norm.add(norm(u)); added += 1
    # paraphrase variants - same answers, different phrasings
    for idx, lang, q in EXTRA_Q:
        a = VERIFIED_FACTS[idx][answers[lang]]
        if norm(q) not in seen_norm:
            kept.append(row(q, a)); seen_norm.add(norm(q)); added += 1
    print(f"  verified-fact + paraphrase rows added: {added}")

    with open(OUT, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # stats
    n_dev = sum(1 for r in kept if DEV.search(r["messages"][-1]["content"]))
    print(f"  total rows: {len(kept)} | devanagari: {n_dev}")
    print(f"  wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
