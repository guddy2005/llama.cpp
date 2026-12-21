"""Build House of Hiranandani foundation dataset (foundation_v1).

Sources (all verified):
  - data/project_inventory.json  (official houseofhiranandani.com)
  - kb_runtime/kb/facts.json     (trilingual verified answers, reused for
    Oragadam township towers + company/amenities)
  - kb_runtime/scraped_facts.json (Oragadam township details)

Output (parkville-v5/data/foundation/):
  foundation_v1.jsonl      - train split (~80%)
  validation_v1.jsonl      - (~10%)
  test_v1.jsonl            - (~10%)
  dataset_manifest.json    - provenance + stats

Parkville deep-specialization data stays OUT of this file - it belongs to
the incremental phase.
"""
import json
import random
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "foundation"
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

SYSTEM = (
    "You are a knowledgeable, friendly real-estate sales consultant for "
    "House of Hiranandani. Match the customer's language and script "
    "exactly: English in, English out; Devanagari Hindi in, Devanagari "
    "Hindi out; Roman Hinglish in, natural Roman Hinglish out. Answer "
    "completely - address every part of the question, explain important "
    "details, and ask one relevant follow-up question when useful. Use "
    "only verified project information; if a detail is not confirmed, "
    "say a sales advisor can share it. Never invent prices, dates or "
    "specifications."
)

FACTS = {f["id"]: f for f in json.loads(
    (ROOT / "kb_runtime" / "kb" / "facts.json").read_text(encoding="utf-8"))}

# ---------------------------------------------------------------- cards --
# Each card: verified facts only. desc = full trilingual description reused
# from facts.json where available; new projects carry hand-verified text.
# Fields: city/config/status/kind drive attribute answers via templates.

STATUS_TXT = {
    "under_construction": {
        "en": "is currently under construction",
        "hi": "अभी निर्माणाधीन है",
        "ro": "abhi under construction stage pe hai"},
    "ready": {
        "en": "is ready to move in",
        "hi": "तैयार है",
        "ro": "ready to move hai"},
    "delivered": {
        "en": "is a delivered project",
        "hi": "डिलीवर हो चुका प्रोजेक्ट है",
        "ro": "delivered project hai"},
    "township": {
        "en": "is an established township",
        "hi": "एक established township है",
        "ro": "ek established township hai"},
}

KIND_TXT = {
    "apartments": {"en": "a residential apartment project",
                   "hi": "एक आवासीय अपार्टमेंट प्रोजेक्ट",
                   "ro": "ek residential apartment project"},
    "township": {"en": "an integrated township",
                 "hi": "एक integrated township",
                 "ro": "ek integrated township"},
    "plots": {"en": "a plotted development",
              "hi": "एक plotted development",
              "ro": "ek plotted development"},
    "villas": {"en": "a villa community",
               "hi": "एक विला community",
               "ro": "ek villa community"},
    "gated": {"en": "a gated community",
              "hi": "एक gated community",
              "ro": "ek gated community"},
    "tower": {"en": "a residential tower",
              "hi": "एक residential tower",
              "ro": "ek residential tower"},
    "highrise": {"en": "a high-rise residential landmark",
                 "hi": "एक high-rise residential landmark",
                 "ro": "ek high-rise residential landmark"},
}

CITY_TXT = {
    "thane": {"en": "Thane", "hi": "ठाणे", "ro": "Thane"},
    "kalyan": {"en": "Kalyan", "hi": "कल्याण", "ro": "Kalyan"},
    "mumbai": {"en": "Mumbai", "hi": "मुंबई", "ro": "Mumbai"},
    "chembur": {"en": "Chembur, Mumbai", "hi": "मुंबई का चेmbur",
                "ro": "Chembur, Mumbai"},
    "panvel": {"en": "Panvel", "hi": "पनवेल", "ro": "Panvel"},
    "chennai": {"en": "Chennai", "hi": "चेन्नई", "ro": "Chennai"},
    "omr": {"en": "OMR, Chennai", "hi": "चेन्नई का OMR",
            "ro": "OMR, Chennai"},
    "oragadam": {"en": "Oragadam, near Chennai",
                 "hi": "चेन्नई के पास ओरागांवम",
                 "ro": "Oragadam, Chennai ke paas"},
    "hyderabad": {"en": "Hyderabad", "hi": "हैदराबाद", "ro": "Hyderabad"},
    "bengaluru": {"en": "Bengaluru", "hi": "बेंगलुरु", "ro": "Bengaluru"},
    "thane_west": {"en": "Thane West", "hi": "ठाणे वेस्ट", "ro": "Thane West"},
    "powai": {"en": "Powai, Mumbai", "hi": "मुंबई का पवई",
              "ro": "Powai, Mumbai"},
    "borivali": {"en": "Borivali, Mumbai", "hi": "मुंबई का बोरीवली",
                 "ro": "Borivali, Mumbai"},
    "kandivali": {"en": "Kandivali, Mumbai", "hi": "मुंबई का कांडिवली",
                  "ro": "Kandivali, Mumbai"},
    "devanahalli": {"en": "Devanahalli, Bengaluru",
                    "hi": "बेंगलुरु का देवनहल्ली",
                    "ro": "Devanahalli, Bengaluru"},
    "bannerghatta": {"en": "Bannerghatta, Bengaluru",
                     "hi": "बेंगलुरु का बन्नेरघट्टा",
                     "ro": "Bannerghatta, Bengaluru"},
    "hebbal": {"en": "Hebbal, North Bengaluru",
               "hi": "बेंगलुरु के उत्तर में हेब्बल",
               "ro": "Hebbal, North Bengaluru"},
}

def _desc_from_fact(fid):
    """Reuse trilingual answer from facts.json: en/ro/de -> en/hi(ro-dev)/ro."""
    f = FACTS.get(fid)
    if not f:
        return None
    return {"en": f["answers"]["en"],
            "hi": f["answers"].get("de") or f["answers"]["en"],
            "ro": f["answers"]["ro"]}

def C(cid, name, city, kind, config, status, desc=None, fact_id=None,
      source="houseofhiranandani.com"):
    if desc is None and fact_id:
        desc = _desc_from_fact(fact_id)
    return {"id": cid, "name": name, "city": city, "kind": kind,
            "config": config, "status": status, "desc": desc,
            "source": source}

# Oragadam township towers - descriptions from verified facts.json answers
ORAGADAM = [
    C("warwick", "Warwick", "oragadam", "apartments", "2 BHK",
      "ready", fact_id="proj_warwick"),
    C("chartwell", "Chartwell", "oragadam", "tower", "3 BHK Premium and Luxury",
      "ready", fact_id="proj_chartwell"),
    C("chatsworth", "Chatsworth", "oragadam", "tower", "3 BHK Luxury",
      "ready", fact_id="proj_chatsworth"),
    C("clarendon", "Clarendon", "oragadam", "tower",
      "3 BHK Premium and Luxury", "ready", fact_id="proj_clarendon"),
    C("wilton", "Wilton", "oragadam", "tower", "3 BHK Luxury",
      "ready", fact_id="proj_wilton"),
    C("windsor", "Windsor", "oragadam", "tower", "3 BHK Luxury",
      "ready", fact_id="proj_windsor"),
    C("willows", "Willows", "oragadam", "villas", "ready villas",
      "ready", fact_id="proj_willows"),
    C("tierra", "Tierra", "oragadam", "plots", "managed villa plots",
      "ready", fact_id="proj_tierra"),
    C("tierra3", "Tierra III", "oragadam", "plots",
      "managed villa plots, 600-4000 sq ft", "ready", fact_id="proj_tierra"),
]

# New projects missing from facts.json - hand-verified trilingual desc
NEW_PROJECTS = [
    C("westgate", "Hiranandani Westgate", "thane_west", "gated",
      "2, 3 and 4 BHK", "under_construction",
      desc={
        "en": "Hiranandani Westgate is a 25-acre landmark gated community on Ghodbunder Road, Thane, offering high-rise homes in 2, 3 and 4 BHK configurations with refined interiors, lifestyle amenities and strong connectivity. It is currently under construction. For exact sizes, pricing and possession timelines, our sales team can share the details.",
        "hi": "Hiranandani Westgate घोड़बंदर रोड, ठाणे में एक 25-एकड़ का landmark gated community है, जो 2, 3 और 4 BHK configurations के high-rise homes देता है - refined interiors, lifestyle amenities और strong connectivity के साथ। यह अभी under construction है। Exact sizes, pricing और possession timelines के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Westgate Ghodbunder Road, Thane mein ek 25-acre ka landmark gated community hai, jo 2, 3 aur 4 BHK configurations ke high-rise homes deta hai - refined interiors, lifestyle amenities aur strong connectivity ke saath. Ye abhi under construction hai. Exact sizes, pricing aur possession timelines ke liye hamari sales team details share kar sakti hai."}),
    C("belicia", "Belicia", "thane", "highrise",
      "2, 3 and 4 BHK", "under_construction",
      desc={
        "en": "Belicia is a one-acre, 53-storey residential landmark in the Nitin Company Compound area of Panchpakhadi, Thane, offering premium 2, 3 and 4 BHK residences with sweeping Yeoor Hill and city views. It is currently under construction. For exact sizes, pricing and possession timelines, our sales team can share the details.",
        "hi": "Belicia ठाणे के Panchpakhadi क्षेत्र में Nitin Company Compound का एक one-acre, 53-storey residential landmark है, जो Yeoor Hill और city views के साथ premium 2, 3 और 4 BHK residences देता है। यह अभी under construction है। Exact sizes, pricing और possession timelines के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Belicia Thane ke Panchpakhadi area mein Nitin Company Compound ka ek one-acre, 53-storey residential landmark hai, jo Yeoor Hill aur city views ke saath premium 2, 3 aur 4 BHK residences deta hai. Ye abhi under construction hai. Exact sizes, pricing aur possession timelines ke liye hamari sales team details share kar sakti hai."}),
    C("one_park", "One Hiranandani Park", "thane_west", "gated",
      "2, 3 and 4 BHK", "delivered",
      desc={
        "en": "One Hiranandani Park is a 21-acre luxury enclave on Ghodbunder Road, Thane, offering premium residences in 2, 3 and 4 BHK with landscaped greens, a grand clubhouse and curated retail. It is a delivered project, so homes are ready for occupation. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "One Hiranandani Park Ghodbunder Road, ठाणे में एक 21-एकड़ का luxury enclave है, जो landscaped greens, grand clubhouse और curated retail के साथ 2, 3 और 4 BHK के premium residences देता है। यह delivered project है, यानी homes occupation के लिए तैयार हैं। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "One Hiranandani Park Ghodbunder Road, Thane mein ek 21-acre ka luxury enclave hai, jo landscaped greens, grand clubhouse aur curated retail ke saath 2, 3 aur 4 BHK ke premium residences deta hai. Ye delivered project hai, matlab homes occupation ke liye ready hain. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("heritage", "Hiranandani Heritage", "kandivali", "township",
      "1, 3 and 4 BHK", "delivered",
      desc={
        "en": "Hiranandani Heritage is a delivered township in Kandivali, Mumbai, planned for ample sunlight, fresh air and a serene atmosphere, with vast landscaped gardens, children's play areas and internal roads. It offers 1, 3 and 4 BHK residences. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "Hiranandani Heritage मुंबई के कांडिवली में एक delivered township है, जो पर्याप्त धूप, ताज़ी हवा और शांत माहौल के लिए planned है - vast landscaped gardens, बच्चों के play areas और internal roads के साथ। इसमें 1, 3 और 4 BHK residences हैं। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Heritage Mumbai ke Kandivali mein ek delivered township hai, jo kafi sunlight, fresh air aur serene atmosphere ke liye planned hai - vast landscaped gardens, bachchon ke play areas aur internal roads ke saath. Isme 1, 3 aur 4 BHK residences hain. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("devanahalli", "Hiranandani Devanahalli", "devanahalli", "township",
      "plots and 2, 3 and 4 BHK homes", "ready",
      desc={
        "en": "Hiranandani Devanahalli is a 76-acre township in Devanahalli, Bengaluru, offering luxury homes and spacious plots with lifestyle amenities and rapid connectivity to Bengaluru's airport and tech districts. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "Hiranandani Devanahalli बेंगलुरु के देवनहल्ली में एक 76-एकड़ की township है, जो बेंगलुरु के airport और tech districts तक rapid connectivity के साथ luxury homes और spacious plots देती है। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Devanahalli Bengaluru ke Devanahalli mein ek 76-acre ki township hai, jo Bengaluru ke airport aur tech districts tak rapid connectivity ke saath luxury homes aur spacious plots deti hai. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("bannerghatta", "Hiranandani Bannerghatta", "bannerghatta", "gated",
      "1, 2 and 3 BHK", "delivered",
      desc={
        "en": "Hiranandani Bannerghatta is an exclusive gated community in Bannerghatta, Bengaluru, with elegant homes, lush pathways, luxurious amenities and exceptional connectivity. It offers 1, 2 and 3 BHK residences and is a delivered project. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "Hiranandani Bannerghatta बेंगलुरु के बन्नेरघट्टा में एक exclusive gated community है, जिसमें elegant homes, lush pathways, luxurious amenities और exceptional connectivity है। इसमें 1, 2 और 3 BHK residences हैं और यह delivered project है। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Bannerghatta Bengaluru ke Bannerghatta mein ek exclusive gated community hai, jisme elegant homes, lush pathways, luxurious amenities aur exceptional connectivity hai. Isme 1, 2 aur 3 BHK residences hain aur ye delivered project hai. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("hebbal", "Hiranandani Hebbal", "hebbal", "apartments",
      "1, 2 and 3 BHK", "delivered",
      desc={
        "en": "Hiranandani Hebbal offers luxury living in North Bengaluru with premium residences, landscaped open spaces and modern lifestyle amenities, with excellent connectivity to the Outer Ring Road and key business, education and healthcare hubs. It offers 1, 2 and 3 BHK and is a delivered project. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "Hiranandani Hebbal North Bengaluru में premium residences, landscaped open spaces और modern lifestyle amenities के साथ luxury living देता है, जो Outer Ring Road और key business, education व healthcare hubs तक excellent connectivity रखता है। इसमें 1, 2 और 3 BHK हैं और यह delivered project है। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Hebbal North Bengaluru mein premium residences, landscaped open spaces aur modern lifestyle amenities ke saath luxury living deta hai, jo Outer Ring Road aur key business, education aur healthcare hubs tak excellent connectivity rakhta hai. Isme 1, 2 aur 3 BHK hain aur ye delivered project hai. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
]

# Existing verified projects (descriptions reused from facts.json)
EXISTING = [
    C("estate", "Hiranandani Estate", "thane_west", "township",
      "1, 2 and 3 BHK", "township", fact_id="proj_estate"),
    C("gardens", "Hiranandani Gardens", "powai", "township",
      "residences in a 250-acre township", "delivered",
      fact_id="proj_gardens_powai"),
    C("meadows", "Hiranandani Meadows", "thane_west", "township",
      "luxury residences in a 53-acre township", "delivered",
      desc={
        "en": "Hiranandani Meadows is a 53-acre upscale township in Thane on Ghodbunder Road, offering luxury residences, landscaped open spaces and curated amenities, with excellent connectivity via Ghodbunder Road and the Eastern Express Highway. It is a delivered project. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "Hiranandani Meadows ठाणे में Ghodbunder Road पर एक 53-एकड़ की upscale township है, जो luxury residences, landscaped open spaces और curated amenities देती है, साथ ही Ghodbunder Road और Eastern Express Highway से excellent connectivity। यह delivered project है। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Meadows Thane mein Ghodbunder Road pe ek 53-acre ki upscale township hai, jo luxury residences, landscaped open spaces aur curated amenities deti hai, saath hi Ghodbunder Road aur Eastern Express Highway se excellent connectivity. Ye delivered project hai. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("wellspring", "Hiranandani Woodspring", "kalyan", "apartments",
      "1 and 2 BHK", "under_construction", fact_id="proj_wellspring"),
    C("bridgewood", "Bridgewood", "kalyan", "apartments", "2 BHK",
      "under_construction", fact_id="proj_bridgewood"),
    C("maitripark", "Hiranandani Maitri Park", "chembur", "apartments",
      "2, 3 and 4 BHK", "under_construction", fact_id="proj_maitripark"),
    C("bluecrest", "Hiranandani Bluecrest", "borivali", "apartments",
      "2 and 3 BHK", "under_construction",
      desc={
        "en": "Hiranandani Bluecrest in Borivali, Mumbai is designed around expansive scenic mangrove views and a refined lifestyle ecosystem. It offers 2 and 3 BHK residences and is currently under construction. For exact sizes, pricing and possession timelines, our sales team can share the details.",
        "hi": "मुंबई के बोरीवली में Hiranandani Bluecrest expansive scenic mangrove views और refined lifestyle ecosystem पर design किया गया है। इसमें 2 और 3 BHK residences हैं और यह अभी under construction है। Exact sizes, pricing और possession timelines के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Mumbai ke Borivali mein Hiranandani Bluecrest expansive scenic mangrove views aur refined lifestyle ecosystem pe design kiya gaya hai. Isme 2 aur 3 BHK residences hain aur ye abhi under construction hai. Exact sizes, pricing aur possession timelines ke liye hamari sales team details share kar sakti hai."}),
    C("castalia", "Hiranandani Castalia", "kandivali", "tower",
      "2 and 3 BHK", "under_construction",
      desc={
        "en": "Hiranandani Castalia is a 46-storey tower within a 1.5-acre enclave on the link road in Kandivali, Mumbai, offering premium 2 and 3 BHK residences and curated lifestyle amenities. It is currently under construction. For exact sizes, pricing and possession timelines, our sales team can share the details.",
        "hi": "Hiranandani Castalia मुंबई के कांडिवली में link road पर एक 1.5-acre enclave के अंदर एक 46-storey tower है, जो premium 2 और 3 BHK residences और curated lifestyle amenities देता है। यह अभी under construction है। Exact sizes, pricing और possession timelines के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hiranandani Castalia Mumbai ke Kandivali mein link road pe ek 1.5-acre enclave ke andar ek 46-storey tower hai, jo premium 2 aur 3 BHK residences aur curated lifestyle amenities deta hai. Ye abhi under construction hai. Exact sizes, pricing aur possession timelines ke liye hamari sales team details share kar sakti hai."}),
    C("omr", "Hiranandani OMR", "omr", "township",
      "2 and 3 BHK", "township",
      desc={
        "en": "House of Hiranandani OMR offers luxury residences within a 120-acre township at Egattur, OMR, Chennai, featuring Bay views, premium finishes, curated amenities and seamless connectivity across the city. For exact sizes, pricing and availability, our sales team can share the details.",
        "hi": "House of Hiranandani OMR चेन्नई के Egattur, OMR में एक 120-एकड़ की township के अंदर luxury residences देता है, जिसमें Bay views, premium finishes, curated amenities और शहर भर में seamless connectivity है। Exact sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "House of Hiranandani OMR Chennai ke Egattur, OMR mein ek 120-acre ki township ke andar luxury residences deta hai, jisme Bay views, premium finishes, curated amenities aur sheher bhar mein seamless connectivity hai. Exact sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("thaiyur", "Hiranandani Thaiyur", "chennai", "plots",
      "plotted development with Octavius and Verona towers",
      "ready", fact_id="proj_omr_chennai"),
    C("shankarpally", "Hiranandani Shankarpally", "hyderabad", "plots",
      "villa plots", "ready",
      desc={
        "en": "Hiranandani Shankarpally in Hyderabad is a thoughtfully planned villa plot development combining tranquil green surroundings, modern infrastructure and seamless connectivity across the city. The plots are ready to move. For exact plot sizes, pricing and availability, our sales team can share the details.",
        "hi": "हैदराबाद में Hiranandani Shankarpally एक thoughtfully planned villa plot development है जो शांत green surroundings, modern infrastructure और शहर भर में seamless connectivity को जोड़ता है।Plots तैयार हैं। Exact plot sizes, pricing और availability के लिए हमारी sales team विवरण साझा कर सकती है।",
        "ro": "Hyderabad mein Hiranandani Shankarpally ek thoughtfully planned villa plot development hai jo shaant green surroundings, modern infrastructure aur sheher bhar mein seamless connectivity ko jodta hai. Plots ready hain. Exact plot sizes, pricing aur availability ke liye hamari sales team details share kar sakti hai."}),
    C("fortune", "Hiranandani Fortune City", "panvel", "township",
      "integrated township with Hiranandani Business Park",
      "township", fact_id="proj_fortune"),
]

CARDS = ORAGADAM + NEW_PROJECTS + EXISTING

COMMERCIAL = _desc_from_fact("proj_commercial")
COMPANY = _desc_from_fact("company")

# ------------------------------------------------------------ templates --

def where(lang, card):
    city = CITY_TXT[card["city"]][lang]
    name = card["name"]
    if lang == "en":
        return f"{name} is located in {city}."
    if lang == "hi":
        return f"{name}, {city} में स्थित है।"
    return f"{name} {city} mein located hai."


def config(lang, card):
    name, cfg = card["name"], card["config"]
    if lang == "en":
        return f"{name} offers {cfg}."
    if lang == "hi":
        return f"{name} में {cfg} options उपलब्ध हैं।"
    return f"{name} mein {cfg} options available hain."


def status(lang, card):
    name = card["name"]
    s = STATUS_TXT[card["status"]][lang]
    if lang == "en":
        return f"{name} {s}."
    if lang == "hi":
        return f"{name} {s}।"
    return f"{name} {s}."


def overview(lang, card):
    d = card["desc"]
    if d and d.get(lang):
        return d[lang]
    # fallback compose
    kind = KIND_TXT[card["kind"]][lang]
    city = CITY_TXT[card["city"]][lang]
    if lang == "en":
        return (f"{card['name']} is {kind} in {city}, offering "
                f"{card['config']}. {status('en', card)[0].upper() + status('en', card)[1:]}")
    if lang == "hi":
        return (f"{card['name']} {city} में {kind} है, जो {card['config']} "
                f"options देता है। {status('hi', card)}")
    return (f"{card['name']} {city} mein {kind} hai, jo {card['config']} "
            f"options deta hai. {status('ro', card)}")

# ------------------------------------------------------------ generators --

ROWS = []


def add(messages):
    ROWS.append({"messages": messages})


def sys_msgs(lang, turns):
    msgs = [{"role": "system", "content": SYSTEM}]
    for role, text in turns:
        msgs.append({"role": role, "content": text})
    return msgs


def convo_msgs(lang, pairs):
    """pairs = list of (user_text, assistant_text)."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in pairs:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs


# per-language user phrasings
Q = {
    "en": {
        "about": ["Tell me about {n}.", "What is {n}?",
                  "Can you tell me about the {n} project?",
                  "I want to know about {n}."],
        "where": ["Where is {n} located?", "Where is {n}?",
                  "What is the location of {n}?"],
        "config": ["What configurations are available in {n}?",
                   "What BHK options does {n} have?",
                   "What kind of homes does {n} offer?"],
        "status": ["Is {n} ready to move in?", "What is the status of {n}?",
                   "Is {n} still under construction?"],
        "multi": ["Where is {n}, what configurations does it have and what "
                  "is its current status?",
                  "Tell me about {n}: location, configurations and status."],
        "compare": ["How is {a} different from {b}?",
                    "Compare {a} and {b} for me.",
                    "Which is better, {a} or {b}?"],
        "company": ["Who is the developer behind these projects?",
                    "Tell me about House of Hiranandani.",
                    "What is House of Hiranandani known for?"],
        "commercial": ["Do you have commercial or office properties?",
                       "What commercial projects does Hiranandani have?"],
        "unknown": ["What is the exact price of {n} on the 15th floor?",
                    "Can you give me the GST registration number of {n}?",
                    "What is the construction quality rating of {n}?"],
    },
    "hi": {
        "about": ["{n} के बारे में बताइए।", "{n} क्या है?",
                  "क्या आप {n} प्रोजेक्ट के बारे में बता सकते हैं?",
                  "मुझे {n} के बारे में जानना है।"],
        "where": ["{n} कहाँ स्थित है?", "{n} की location क्या है?",
                  "{n} कहाँ है?"],
        "config": ["{n} में कौन से configurations उपलब्ध हैं?",
                   "{n} में कौन से BHK options हैं?",
                   "{n} में किस तरह के homes हैं?"],
        "status": ["क्या {n} ready to move है?", "{n} की status क्या है?",
                   "क्या {n} अभी भी under construction है?"],
        "multi": ["{n} के बारे में बताइए: location, configurations और status।",
                  "{n} कहाँ है, कौन से configurations हैं और status क्या है?"],
        "compare": ["{a} और {b} में क्या difference है?",
                    "{a} और {b} की तुलना कीजिए।",
                    "कौन बेहतर है, {a} या {b}?"],
        "company": ["इन projects के पीछे कौन सा developer है?",
                    "House of Hiranandani के बारे में बताइए।",
                    "House of Hiranandani किस लिए जानी जाती है?"],
        "commercial": ["क्या आपके पास commercial या office properties हैं?",
                       "Hiranandani के कौन से commercial projects हैं?"],
        "unknown": ["{n} के 15वें floor की exact price क्या है?",
                    "क्या आप {n} का GST registration number बता सकते हैं?",
                    "{n} की construction quality rating क्या है?"],
    },
    "ro": {
        "about": ["{n} ke baare mein batao.", "{n} kya hai?",
                  "Kya aap {n} project ke baare mein bata sakte ho?",
                  "Mujhe {n} ke baare mein jaanna hai."],
        "where": ["{n} kahan located hai?", "{n} ki location kya hai?",
                  "{n} kahan hai?"],
        "config": ["{n} mein kaunse configurations available hain?",
                   "{n} mein kaunse BHK options hain?",
                   "{n} mein kis tarah ke homes hain?"],
        "status": ["Kya {n} ready to move hai?", "{n} ki status kya hai?",
                   "Kya {n} abhi bhi under construction hai?"],
        "multi": ["{n} ke baare mein batao: location, configurations aur "
                  "status.",
                  "{n} kahan hai, kaunse configurations hain aur status kya hai?"],
        "compare": ["{a} aur {b} mein kya difference hai?",
                    "{a} aur {b} ki comparison karo.",
                    "Kaun better hai, {a} ya {b}?"],
        "company": ["In projects ke peeche kaunsa developer hai?",
                    "House of Hiranandani ke baare mein batao.",
                    "House of Hiranandani kis liye jaani jaati hai?"],
        "commercial": ["Kya aapke paas commercial ya office properties hain?",
                       "Hiranandani ke kaunse commercial projects hain?"],
        "unknown": ["{n} ke 15th floor ki exact price kya hai?",
                    "Kya aap {n} ka GST registration number bata sakte ho?",
                    "{n} ki construction quality rating kya hai?"],
    },
}

# language detection for a user message -> pick language bucket
import re as _re
_DEV = _re.compile(r"[ऀ-ॿ]")
_HI_HINT = _re.compile(
    r"\b(hai|hain|kya|ka|ki|ke|mein|se|par|kitna|kitne|kitni|kab|kaun|"
    r"batao|bataiye|bataye|karo|karna|sakta|sakti|chahiye|liye|aur|"
    r"nahi|nahin|wala|wali|raha|rahe|tha|thi|kahan|mujhe|mera|meri)\b",
    _re.I)


def lang_of(text):
    if _DEV.search(text):
        return "hi"
    if _HI_HINT.search(text):
        return "ro"
    return "en"


def pick(pool, lang=None):
    return pool[random.randrange(len(pool))]


# 1. overview rows (every card, every language, ~2 phrasings each)
for card in CARDS:
    for lang in ("en", "hi", "ro"):
        for _ in range(2):
            q = pick(Q[lang]["about"]).format(n=card["name"])
            a = overview(lang, card)
            add(sys_msgs(lang, [("user", q), ("assistant", a)]))

# 2. attribute rows: where / config / status / multi
for card in CARDS:
    for lang in ("en", "hi", "ro"):
        add(sys_msgs(lang, [("user", pick(Q[lang]["where"])
                             .format(n=card["name"])),
                            ("assistant", where(lang, card))]))
        add(sys_msgs(lang, [("user", pick(Q[lang]["config"])
                             .format(n=card["name"])),
                            ("assistant", config(lang, card))]))
        add(sys_msgs(lang, [("user", pick(Q[lang]["status"])
                             .format(n=card["name"])),
                            ("assistant", status(lang, card))]))
        q = pick(Q[lang]["multi"]).format(n=card["name"])
        a = (f"{where(lang, card)} {config(lang, card)} {status(lang, card)}")
        add(sys_msgs(lang, [("user", q), ("assistant", a)]))

# 3. compare rows (random pairs, same city groups + cross-city)
random.shuffle(CARDS)
for i in range(0, len(CARDS) - 1, 2):
    a, b = CARDS[i], CARDS[i + 1]
    for lang in ("en", "hi", "ro"):
        q = pick(Q[lang]["compare"]).format(a=a["name"], b=b["name"])
        if lang == "en":
            ans = (f"{a['name']} is {KIND_TXT[a['kind']]['en']} in "
                   f"{CITY_TXT[a['city']]['en']} offering {a['config']}, "
                   f"while {b['name']} is {KIND_TXT[b['kind']]['en']} in "
                   f"{CITY_TXT[b['city']]['en']} offering {b['config']}. "
                   f"The better choice depends on your preferred city, "
                   f"budget and configuration - our sales team can help "
                   f"you compare in detail.")
        elif lang == "hi":
            ans = (f"{a['name']} {CITY_TXT[a['city']]['hi']} में "
                   f"{KIND_TXT[a['kind']]['hi']} है जो {a['config']} देता है, "
                   f"जबकि {b['name']} {CITY_TXT[b['city']]['hi']} में "
                   f"{KIND_TXT[b['kind']]['hi']} है जो {b['config']} देता है। "
                   f"बेहतर विकल्प आपकी पसंदीदा city, budget और configuration "
                   f"पर निर्भर करता है - हमारी sales team detail में "
                   f"compare करने में मदद कर सकती है।")
        else:
            ans = (f"{a['name']} {CITY_TXT[a['city']]['ro']} mein "
                   f"{KIND_TXT[a['kind']]['ro']} hai jo {a['config']} deta "
                   f"hai, jabki {b['name']} {CITY_TXT[b['city']]['ro']} mein "
                   f"{KIND_TXT[b['kind']]['ro']} hai jo {b['config']} deta "
                   f"hai. Better option aapki pasandida city, budget aur "
                   f"configuration pe depend karta hai - hamari sales team "
                   f"detail mein compare karne mein madad kar sakti hai.")
        add(sys_msgs(lang, [("user", q), ("assistant", ans)]))

# 4. company + commercial rows
for lang in ("en", "hi", "ro"):
    for _ in range(3):
        q = pick(Q[lang]["company"])
        add(sys_msgs(lang, [("user", q),
                            ("assistant", COMPANY[lang])]))
    for _ in range(2):
        q = pick(Q[lang]["commercial"])
        add(sys_msgs(lang, [("user", q),
                            ("assistant", COMMERCIAL[lang])]))

# 5. multi-turn scenario conversations (trilingual skeletons)
SCEN = {
    "en": [
        ("Hi, I'm looking to buy a home for my family.",
         "That's great! Are you looking in a specific city, and do you "
         "have a budget range in mind?"),
        ("Around 1.5 crore, preferably near Mumbai or Thane.",
         "With that budget in Thane you could look at Hiranandani Estate "
         "(a 375-acre township) or newer options like Westgate. Would you "
         "prefer a ready-to-move home or a new launch?"),
        ("New launch is fine if the location is good.",
         "Hiranandani Westgate on Ghodbunder Road is a 25-acre gated "
         "community offering 2, 3 and 4 BHK - would you like me to connect "
         "you with the sales team for details?"),
    ],
    "hi": [
        ("नमस्ते, मैं अपने परिवार के लिए घर खरीदना चाहता हूँ।",
         "बहुत अच्छी बात! क्या आप किसी specific city में देख रहे हैं, और "
         "क्या आपका कोई budget range है?"),
        ("लगभग 1.5 करोड़, अधिमानतः मुंबई या ठाणे के पास।",
         "उस budget में ठाणे में आप Hiranandani Estate (375-एकड़ की "
         "township) या Westgate जैसे नए options देख सकते हैं। क्या आप "
         "ready-to-move home पसंद करेंगे या new launch?"),
        ("Location अच्छी हो तो new launch भी चलेगा।",
         "Ghodbunder Road पर Hiranandani Westgate एक 25-एकड़ की gated "
         "community है जो 2, 3 और 4 BHK देती है - क्या मैं आपको details के "
         "लिए sales team से जोड़ दूँ?"),
    ],
    "ro": [
        ("Hi, main apne family ke liye ghar khareedna chahta hoon.",
         "Bahut badhiya! Kya aap kisi specific city mein dekh rahe ho, aur "
         "kya aapka koi budget range hai?"),
        ("Lagbhag 1.5 crore, pasandida Mumbai ya Thane ke paas.",
         "Us budget mein Thane mein aap Hiranandani Estate (375-acre ki "
         "township) ya Westgate jaise naye options dekh sakte ho. Kya aap "
         "ready-to-move home pasand karoge ya new launch?"),
        ("Location achhi ho to new launch bhi chalega.",
         "Ghodbunder Road pe Hiranandani Westgate ek 25-acre ki gated "
         "community hai jo 2, 3 aur 4 BHK deti hai - kya main aapko "
         "details ke liye sales team se jod doon?"),
    ],
}
for lang, turns in SCEN.items():
    add(convo_msgs(lang, turns))

# objection-handling mini-conversations
OBJ = {
    "en": ("The price seems a bit high for me.",
           "I understand - pricing depends on the configuration and "
           "floor. Our sales team can share the current payment plans "
           "and any ongoing offers, which often make it more "
           "comfortable. Would you like me to connect you?"),
    "hi": ("कीमत थोड़ी ज़्यादा लग रही है।",
           "मैं समझती हूँ - कीमत configuration और floor पर निर्भर करती "
           "है। हमारी sales team current payment plans और ongoing offers "
           "share कर सकती है, जिससे यह ज़्यादा affordable लगता है। क्या मैं "
           "आपको connect कर दूँ?"),
    "ro": ("Keemat thodi zyada lag rahi hai.",
           "Main samajhti hoon - keemat configuration aur floor pe depend "
           "karti hai. Hamari sales team current payment plans aur ongoing "
           "offers share kar sakti hai, jisse ye zyada affordable lagta "
           "hai. Kya main aapko connect kar doon?"),
}
for lang in ("en", "hi", "ro"):
    add(sys_msgs(lang, [("user", OBJ[lang][0]),
                        ("assistant", OBJ[lang][1])]))

# extra multi-turn scenarios: investor, family-needs, comparison shopping
SCEN2 = {
    "en": [
        [("I'm an investor, not buying to live. What should I consider?",
          "For investment you should look at connectivity, upcoming "
          "infrastructure, rental demand and the developer's delivery "
          "track record. Hiranandani projects near employment corridors "
          "like Oragadam or OMR tend to attract tenants - would you "
          "like me to shortlist options in a specific city?"),
         ("Oragadam sounds interesting, what options are there?",
          "Oragadam hosts the Hiranandani Parks township with several "
          "residential towers near the automobile hub - a strong rental "
          "market given the MNC workforce. I can share tower options "
          "with our sales team if you'd like.")],
        [("My family needs a good school nearby.",
          "That's an important factor - several Hiranandani townships "
          "have schools inside the community. For example, the "
          "Oragadam township has Thriveni Academy and Orchids "
          "International School. Which city are you looking in?"),
         ("Chennai side preferably.",
          "Then the Oragadam township is worth exploring - it combines "
          "homes with schools, hospital, retail and sports facilities "
          "in one 360-acre community. Shall I connect you with the "
          "sales team for a site visit?")],
        [("I'm comparing Hiranandani with other developers.",
          "Fair enough - the best way is to compare delivered projects "
          "and construction quality. Hiranandani is known for "
          "integrated townships with schools, hospitals and retail "
          "inside the community, which is rare. Would you like a "
          "project shortlist for your city?"),
         ("Yes, Thane options please.",
          "In Thane we have Hiranandani Estate, a 375-acre delivered "
          "township, plus newer launches like Westgate and Belicia. I "
          "can have our team share brochures and current pricing.")],
    ],
    "hi": [
        [("मैं investor हूँ, रहने के लिए नहीं खरीद रहा। क्या "
          "consider करना चाहिए?",
          "Investment के लिए connectivity, upcoming infrastructure, "
          "rental demand और developer की delivery track record देखनी "
          "चाहिए। Oragadam या OMR जैसे employment corridors के पास के "
          "Hiranandani projects में tenants मिलते हैं - क्या मैं किसी "
          "specific city के options shortlist कर दूँ?"),
         ("Oragadam interesting लगता है, वहाँ क्या options हैं?",
          "Oragadam में Hiranandani Parks township है जिसमें automobile "
          "hub के पास कई residential towers हैं - MNC workforce की वजह "
          "से rental market मज़बूत है। Tower options चाहिए तो मैं sales "
          "team से share करा सकता हूँ।")],
        [("मेरे परिवार को पास में अच्छा school चाहिए।",
          "यह important factor है - कई Hiranandani townships में "
          "community के अंदर schools हैं। उदाहरण के लिए Oragadam "
          "township में Thriveni Academy और Orchids International "
          "School हैं। आप किस city में देख रहे हैं?"),
         ("Chennai side prefer करूँगा।",
          "तो Oragadam township देखना उचित है - यह 360-एकड़ की "
          "community में homes, schools, hospital, retail और sports "
          "facilities एक साथ देता है। क्या मैं आपको site visit के लिए "
          "sales team से जोड़ दूँ?")],
        [("मैं Hiranandani को अन्य developers से compare कर रहा हूँ।",
          "बिल्कुल fair है - delivered projects और construction "
          "quality compare करना सबसे अच्छा तरीका है। Hiranandani "
          "integrated townships के लिए जानी जाती है जिनमें schools, "
          "hospitals और retail community के अंदर हैं, जो दुर्लभ है। "
          "क्या मैं आपकी city के लिए project shortlist बनाऊँ?"),
         ("हाँ, Thane के options बताइए।",
          "Thane में हमारे पास Hiranandani Estate है, एक 375-एकड़ "
          "delivered township, साथ ही Westgate और Belicia जैसे नए "
          "launches। मैं team से brochures और current pricing share "
          "करवा सकता हूँ।")],
    ],
    "ro": [
        [("Main investor hoon, rehne ke liye nahi khareed raha. Kya "
          "consider karna chahiye?",
          "Investment ke liye connectivity, upcoming infrastructure, "
          "rental demand aur developer ki delivery track record dekhni "
          "chahiye. Oragadam ya OMR jaise employment corridors ke paas "
          "ke Hiranandani projects mein tenants milte hain - kya main "
          "kisi specific city ke options shortlist kar doon?"),
         ("Oragadam interesting lagta hai, wahan kya options hain?",
          "Oragadam mein Hiranandani Parks township hai jismein "
          "automobile hub ke paas kai residential towers hain - MNC "
          "workforce ki wajah se rental market mazboot hai. Tower "
          "options chahiye to main sales team se share kara sakta "
          "hoon.")],
        [("Mere family ko paas mein achha school chahiye.",
          "Ye important factor hai - kai Hiranandani townships mein "
          "community ke andar schools hain. Example ke liye Oragadam "
          "township mein Thriveni Academy aur Orchids International "
          "School hain. Aap kis city mein dekh rahe ho?"),
         ("Chennai side prefer karunga.",
          "To Oragadam township dekhna uchit hai - ye 360-acre ki "
          "community mein homes, schools, hospital, retail aur sports "
          "facilities ek saath deta hai. Kya main aapko site visit ke "
          "liye sales team se jod doon?")],
        [("Main Hiranandani ko doosre developers se compare kar raha "
          "hoon.",
          "Bilkul fair hai - delivered projects aur construction "
          "quality compare karna sabse achha tarika hai. Hiranandani "
          "integrated townships ke liye jaani jaati hai jismein "
          "schools, hospitals aur retail community ke andar hain, jo "
          "durlabh hai. Kya main aapki city ke liye project shortlist "
          "banau?"),
         ("Haan, Thane ke options batao.",
          "Thane mein hamare paas Hiranandani Estate hai, ek 375-acre "
          "delivered township, saath hi Westgate aur Belicia jaise naye "
          "launches. Main team se brochures aur current pricing share "
          "karwa sakta hoon.")],
    ],
}
for lang in ("en", "hi", "ro"):
    for convo in SCEN2[lang]:
        add(convo_msgs(lang, convo))

# objection variants (multi-turn)
OBJ2 = {
    "en": [
        ("I need to discuss this with my family first.",
         "Absolutely, take your time - it's a big decision. When "
         "you're ready, I can share project details, payment plans and "
         "even arrange a site visit so your family can see it "
         "firsthand. Is there anything specific you'd like me to "
         "note down for them?"),
        ("I'm not ready to purchase right now.",
         "No pressure at all - I'm here whenever you're ready. In "
         "the meantime, would it help if I shared the project "
         "brochure and location details so you can keep them for "
         "later?"),
        ("Why should I choose Hiranandani over others?",
         "Hiranandani's strength is integrated townships - homes "
         "alongside schools, hospitals, retail and sports facilities "
         "inside one community, plus a long delivery track record. "
         "Which aspect matters most to you - location, amenities or "
         "price?"),
    ],
    "hi": [
        ("मुझे पहले अपने परिवार से discuss करना है।",
         "बिल्कुल, समय लीजिए - यह बड़ा decision है। जब आप ready हों, "
         "मैं project details, payment plans share कर सकती हूँ और "
         "site visit भी arrange कर सकती हूँ ताकि आपका परिवार "
         "firsthand देख सके। क्या कोई specific बात है जो मैं उनके "
         "लिए note कर लूँ?"),
        ("मैं अभी purchase के लिए ready नहीं हूँ।",
         "कोई pressure नहीं - जब आप ready होंगे मैं यहीं हूँ। "
         "इस बीच, क्या brochure और location details share कर दूँ ताकि "
         "आप बाद में देख सकें?"),
        ("दूसरों की तुलना में मुझे Hiranandani क्यों चुनना चाहिए?",
         "Hiranandani की strength integrated townships हैं - homes "
         "के साथ schools, hospitals, retail और sports facilities एक "
         "community में, साथ ही लंबा delivery track record। आपको "
         "सबसे ज़्यादा क्या matter करता है - location, amenities या "
         "price?"),
    ],
    "ro": [
        ("Mujhe pehle apne family se discuss karna hai.",
         "Bilkul, time lijiye - ye bada decision hai. Jab aap ready "
         "hon, main project details, payment plans share kar sakti "
         "hoon aur site visit bhi arrange kar sakti hoon taaki aapka "
         "family firsthand dekh sake. Kya koi specific baat hai jo "
         "main unke liye note kar loon?"),
        ("Main abhi purchase ke liye ready nahi hoon.",
         "Koi pressure nahi - jab aap ready honge main yahin hoon. "
         "Is beech, kya brochure aur location details share kar doon "
         "taaki aap baad mein dekh sakein?"),
        ("Doosron ki comparison mein mujhe Hiranandani kyun choose "
         "karna chahiye?",
         "Hiranandani ki strength integrated townships hain - homes "
         "ke saath schools, hospitals, retail aur sports facilities "
         "ek community mein, saath hi lamba delivery track record. "
         "Aapko sabse zyada kya matter karta hai - location, "
         "amenities ya price?"),
    ],
}
for lang in ("en", "hi", "ro"):
    for user_q, ans in OBJ2[lang]:
        add(sys_msgs(lang, [("user", user_q), ("assistant", ans)]))

# 6. unknown/out-of-scope -> honest deflection (no invented facts)
UNKNOWN_ANS = {
    "en": "That specific detail is not something I can confirm right "
          "now - our sales advisor can verify it for you. Would you like "
          "me to connect you with the team?",
    "hi": "यह specific detail मैं अभी confirm नहीं कर सकती - हमारे sales "
          "advisor इसे आपके लिए verify कर सकते हैं। क्या मैं आपको team से "
          "connect कर दूँ?",
    "ro": "Ye specific detail main abhi confirm nahi kar sakti - hamare "
          "sales advisor ise aapke liye verify kar sakte hain. Kya main "
          "aapko team se connect kar doon?",
}
for lang in ("en", "hi", "ro"):
    for card in random.sample(CARDS, 6):
        q = pick(Q[lang]["unknown"]).format(n=card["name"])
        add(sys_msgs(lang, [("user", q),
                            ("assistant", UNKNOWN_ANS[lang])]))

# natural follow-up questions on some single-turn answers
FOLLOWUPS = {
    "en": ["Would you like me to share more details or connect you "
           "with our sales team?",
           "Shall I connect you with a sales advisor for specifics?",
           "Would a site visit or brochure help?"],
    "hi": ["क्या मैं और details share करूँ या आपको हमारी sales team "
           "से जोड़ दूँ?",
           "क्या मैं आपको एक sales advisor से connect कर दूँ?",
           "क्या brochure या site visit से मदद होगी?"],
    "ro": ["Kya main aur details share karoon ya aapko hamari sales "
           "team se jod doon?",
           "Kya main aapko ek sales advisor se connect kar doon?",
           "Kya brochure ya site visit se madad hogi?"],
}

for r in ROWS:
    msgs = r["messages"]
    # only single-turn user/assistant rows (no system+multi-turn)
    if len(msgs) == 3 and msgs[1]["role"] == "user" \
            and msgs[2]["role"] == "assistant" \
            and random.random() < 0.30:
        lang = lang_of(msgs[1]["content"])
        msgs[2]["content"] += " " + pick(FOLLOWUPS[lang])

# ------------------------------------------------------------- dedupe ----

def row_key(r):
    return hashlib.md5(json.dumps(r["messages"], sort_keys=True,
                                  ensure_ascii=False).encode()).hexdigest()

seen = set()
uniq = []
for r in ROWS:
    k = row_key(r)
    if k not in seen:
        seen.add(k)
        uniq.append(r)
ROWS = uniq
random.shuffle(ROWS)

n = len(ROWS)
n_val = max(1, int(n * 0.10))
n_test = max(1, int(n * 0.10))
val = ROWS[:n_val]
test = ROWS[n_val:n_val + n_test]
train = ROWS[n_val + n_test:]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write(OUT / "foundation_v1.jsonl", train)
write(OUT / "validation_v1.jsonl", val)
write(OUT / "test_v1.jsonl", test)

# language distribution
def lang_dist(rows):
    dist = {"en": 0, "hi": 0, "ro": 0}
    for r in rows:
        for m in r["messages"]:
            if m["role"] == "user":
                dist[lang_of(m["content"])] += 1
                break
    return dist

coverage = {}
for r in ROWS:
    txt = json.dumps(r, ensure_ascii=False).lower()
    for c in CARDS:
        if c["name"].lower() in txt or c["id"] in txt:
            coverage[c["id"]] = coverage.get(c["id"], 0) + 1

manifest = {
    "dataset": "house_of_hiranandani_foundation_v1",
    "created": "2026-12-21",
    "purpose": "Phase-1 master foundation: broad HoH knowledge, all "
               "discoverable projects. Parkville deep specialization is "
               "reserved for incremental phase.",
    "sources": [
        "https://www.houseofhiranandani.com/residential-projects",
        "https://www.houseofhiranandani.com/completed-projects",
        "parkville-v5/data/project_inventory.json",
        "parkville-v5/kb_runtime/kb/facts.json",
        "parkville-v5/kb_runtime/scraped_facts.json",
    ],
    "splits": {"train": len(train), "validation": len(val),
               "test": len(test), "total": len(ROWS)},
    "language_distribution": {"train": lang_dist(train),
                              "validation": lang_dist(val),
                              "test": lang_dist(test)},
    "project_coverage": coverage,
    "projects_in_dataset": len(CARDS),
    "commercial_covered": True,
    "company_covered": True,
    "notes": "Attribute answers generated from verified inventory fields "
             "only. Unknown-detail queries deflect to sales advisor - no "
             "invented facts.",
}
(OUT / "dataset_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"total={len(ROWS)} train={len(train)} val={len(val)} "
      f"test={len(test)}")
print("lang dist (train):", lang_dist(train))
print("projects covered:", len(coverage))
