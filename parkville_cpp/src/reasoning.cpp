#include "reasoning.h"

#include "lead_capture.h"
#include "memory_engine.h"
#include "models.h"
#include "util.h"

#include <algorithm>
#include <set>
#include <sstream>

namespace pk {

const std::map<std::string, std::string> CATEGORY_QUERIES = {
    {"overview", "parkville project overview 2 bhk smartfit apartments"},
    {"configuration", "SmartFit layout ergonomic balcony cross ventilation design"},
    {"philosophy", "MinMax philosophy smart design benefits"},
    {"amenities", "amenities clubhouse gym pool sports garden facilities"},
    {"location", "location Oragadam connectivity corridor employment"},
    {"pricing", "price cost rate size 1070 sq ft"},
    {"education", "school education curriculum cbse orchids thriveni"},
    {"healthcare", "hospital clinic medical parvathy care"},
    {"investment", "investment appreciation rental yield growth"},
    {"project_status", "phase possession construction rera status"},
    {"compliance", "vastu compliant design"},
    {"booking", "book visit site tour appointment"},
};

const std::vector<std::string> CATEGORY_ORDER = {
    "configuration", "philosophy", "amenities", "location", "pricing",
    "education", "healthcare", "investment", "project_status",
    "compliance", "overview", "booking",
};

namespace {

const std::map<std::string, std::vector<std::string>> INTENT_QUERIES = {
    {"ask_family", {"school education curriculum cbse",
                    "hospital medical care parvathy",
                    "amenities kids play family township"}},
};

// category -> canonical ask_* intent
std::map<std::string, std::string> category_intent_map() {
    static std::map<std::string, std::string> m;
    static bool init = false;
    if (!init) {
        init = true;
        std::set<std::string> seen;
        for (const auto& kv : INTENT_CATEGORY) {
            if (starts_with(kv.first, "ask_") && !seen.count(kv.second)) {
                seen.insert(kv.second);
                m[kv.second] = kv.first;
            }
        }
    }
    return m;
}

const Regex BOTH_RE(
    "\\b(?:dono|dono(?:n)?|both|sab|equal|same|sabse)\\b"
    "[^.?!]{0,40}\\b(?:important|zaroori|zaruri|matter|priority"
    "|chahiye|best|accha|achha|sahi)\\b"
    "|\\b(?:important|zaroori|zaruri|matter|priority)\\b"
    "[^.?!]{0,30}\\b(?:dono|both|sab|equal|same)\\b", true);
const Regex BOTH_BARE_RE(
    "^\\s*(?:haan|han|ha|ji|ok|okay|theek|achha|accha|sure|yes)?\\s*"
    "(?:dono|both|dono\\s+hi|dono\\s+hi\\s+chahiye|dono\\s+saath"
    "|dono\\s+mein|dono\\s+bhi|sab|all|dono\\s+ka|dono\\s+ke)\\s*[!.?]*$",
    true);
const Regex ANAPHORA_RE_LOCAL(
    "\\b(?:usi|uske|uski|inki|inko|us|is|woh|wohi|wahi|yeh|ye)\\s+"
    "(?:ke\\s+)?(?:baare|bare|baare\\s+mein|par|pe|mein)\\b"
    "|\\bwahi\\s+jo\\b|\\bus\\s+option\\b|\\bpehle\\s+wale\\s+option\\b"
    "|\\bdoosre\\s+wale\\s+option\\b", true);
const Regex NEXT_RE(
    "^\\s*(?:acha|achha|theek|ok|okay|haan|han|yes|sure|hmm|arre)?\\s*"
    "(?:phir|fir|aage|next)[\\s.!?]*$", true);
const Regex FIRST_OPT_RE(
    "\\bpehle\\s+wale\\s+option\\b|\\bfirst\\s+option\\b|\\bpehle\\s+wala\\b",
    true);
const Regex LAST_OPT_RE(
    "\\bdoosre\\s+wale\\s+option\\b|\\blast\\s+option\\b|\\bdoosra\\s+wala\\b",
    true);
const Regex SEQ_SPLIT_RE(
    "\\b(?:pehle|phir|fir|first|then|afterwards|baad\\s+mein"
    "|uske\\s+baad|iske\\s+baad)\\b|,", true);
const Regex BUDGET_INFO_RE(
    "\\bbudget\\b[^.?!]{0,50}\\b(?:lakh|lac|crore|cr|around|about|under|"
    "within|is|of|near|tak|mein)\\b"
    "|\\b(?:around|about|under|within|nearly|almost|max|maximum|upto|"
    "up to)\\s+\\d[\\d,]*\\s*(?:lakh|lac|crore|cr)\\b"
    "|\\b\\d[\\d,]*\\s*(?:lakh|lac|crore|cr)\\b[^.?!]{0,40}"
    "\\b(?:budget|price|cost|rate)\\b"
    "|\\bbudget\\s+(?:is|of|around|about|under|within|max)\\b", true);
const Regex INTRO_RE(
    "\\b(tell me about|about)\\s+parkville\\b|\\bwhat is parkville\\b"
    "|\\bintroduce\\b.*\\bparkville\\b|\\boverview of parkville\\b", true);

// --- affirmation / permission / ack / polar vocabulary ---
const std::set<std::string> AFFIRM_TOKENS = {
    "yes", "yeah", "yep", "ya", "yaa", "ha", "haa", "han", "haan",
    "hanji", "ji", "sure", "okay", "ok", "okey", "theek", "hai",
    "hain", "bilkul", "go", "ahead", "aage", "batao", "bataiye",
    "sounds", "good", "chalega", "chalo", "please", "i", "am",
    "i'm", "im", "interested",
};
const std::set<std::string> PERMISSION_STRONG = {
    "yes", "yeah", "yep", "ya", "ha", "haa", "han", "haan", "hanji", "ji",
    "sure", "interested", "bilkul", "chalega", "zaroor", "please",
    "bataiye", "boliye", "bolo", "batao", "tell", "aage", "continue",
    "go", "ahead",
};
const std::set<std::string> PERMISSION_DISCOURSE = {
    "yeh", "ye", "sahi", "samay", "time", "hai", "hain", "tha", "thi",
    "theek", "ok", "okay", "okey", "acha", "accha",
    "right", "fine", "good", "it", "is", "this", "that", "me", "more",
    "about", "sure", "done", "i", "am", "i'm", "im",
};
const std::set<std::string> PERMISSION_TOKENS = [] {
    std::set<std::string> s = AFFIRM_TOKENS;
    s.insert(PERMISSION_STRONG.begin(), PERMISSION_STRONG.end());
    s.insert(PERMISSION_DISCOURSE.begin(), PERMISSION_DISCOURSE.end());
    return s;
}();

const std::set<std::string> PERMISSION_DEV_TOKENS = {
    "हाँ", "हां", "हा", "जी", "हाँजी", "हांजी", "जी हाँ", "बताइए",
    "बताइएगा", "बताओ", "बताएं", "बोलिए", "बोलो", "बोलें", "ठीक",
    "सही", "समय", "है", "हैं", "था", "थे", "थी", "ज़रूर", "जरूर",
    "आगे", "बढ़ाइए", "बढ़ाओ", "शुरू", "करें", "कीजिए", "मुझे", "बताएं",
    "सुना", "सुनिए", "बता", "दीजिए", "दीजिये", "हम्म", "अच्छा", "acha",
};
const std::set<std::string> PERMISSION_DEV_STRONG = {
    "हाँ", "हां", "हा", "जी", "हाँजी", "हांजी", "ज़रूर", "जरूर",
    "बोलिए", "बोलो", "बोलें", "बताइए", "बताइएगा", "बताओ", "बताएं",
    "आगे", "बढ़ाइए", "बढ़ाओ", "शुरू", "करें", "कीजिए", "दीजिए",
    "दीजिये", "सुना", "सुनिए",
};

const std::set<std::string> ACK_TOKENS = {
    "ok", "okay", "hmm", "hm", "acha", "accha", "theek", "hai", "han",
    "haan", "ji", "yes", "yeah", "yep", "yup", "sure", "right",
    "correct", "exactly", "go", "ahead", "continue", "next",
    "interesting", "wow", "nice", "great", "cool",
    "fine", "alright", "got", "it", "i", "see", "samajh", "samjha",
    "samjhe", "chalo", "chalega", "done", "noted", "understood",
    "please", "bataiye", "batao", "bolo", "boliye",
    "bata", "dijiye", "kijiye", "suno", "zaroor",
};

const std::set<std::string> YES_TOKENS = [] {
    std::set<std::string> s = AFFIRM_TOKENS;
    s.insert({"yes", "yeah", "yep", "sure", "ok", "okay", "correct",
              "chalega", "chalo", "go", "ahead"});
    return s;
}();
const std::set<std::string> NO_TOKENS = {
    "no", "nope", "nah", "nahi", "nahin", "nhi", "mat",
    "thanks", "thank", "not", "really",
};
const std::set<std::string> DEV_YES_TOKENS = {
    "हाँ", "हां", "हा", "जी", "हाँजी", "हांजी", "ठीक", "सही",
    "पक्का", "पक्की", "ज़रूर", "जरूर", "चलो", "चलेंगे", "बिल्कुल",
    "आगे", "ज़रूर है",
};
const std::set<std::string> DEV_NO_TOKENS = {
    "नहीं", "नही", "ना", "मत", "गलत", "ग़लत", "अभी", "नहीं जी",
};

const std::set<std::string> ACTION_TOKENS = {
    "ker", "karo", "kar", "kijiye", "dijiye", "krdo", "kardo",
    "karwa", "fix", "book", "arrange", "schedule", "set", "complete",
    "krna", "karna", "do", "de",
};
const std::set<std::string> OFFER_ACCEPT_TOKENS = [] {
    std::set<std::string> s = PERMISSION_TOKENS;
    s.insert(ACTION_TOKENS.begin(), ACTION_TOKENS.end());
    return s;
}();
const std::set<std::string> OFFER_STRONG = [] {
    std::set<std::string> s = PERMISSION_STRONG;
    s.insert(ACTION_TOKENS.begin(), ACTION_TOKENS.end());
    return s;
}();

const Regex BOOKING_QUESTION_RE(
    "\\b(why|kyu|kyun|how|kaise|kya process|what('s| is| are) the (process|procedure|way)"
    "|process|procedure|steps?|tarika|kitna|kitni|kitne|kab|when|kahan"
    "|charges?|fees?|cost|kitna lagega)\\b|क्यों|कैसे|तरीका|प्रोसेस|\\?", true);

const Regex NOT_HOMEOWNER_RE(
    "\\b(?:not|no)\\b[^.?!]{0,40}\\b(?:home\\s*owner|owner|this\\s+is\\s+"
    "(?:he|she)|speaking)\\b"
    "|\\bthis\\s+is\\s+(?:his|her|their)\\s+"
    "(?:wife|husband|son|daughter|brother|sister|father|mother|"
    "brother-in-law|sister-in-law|uncle|aunt|cousin|relative|friend|"
    "secretary|assistant|manager|driver|tenant|guard)\\b"
    "|\\b(?:he|she)\\s+(?:is\\s+)?(?:not|nahi|nahin)\\s+(?:here|available|"
    "around|free)\\b"
    "|\\b(?:main|main toh)\\s+(?:homeowner|owner)\\s+nahi\\b"
    "|मैं homeowner नहीं|homeowner नहीं हूँ", true);
const Regex CALL_ABOUT_RE(
    "\\bwho\\s+(?:is|am)\\s+this\\b|\\bwho'?s\\s+this\\b"
    "|\\bwhat\\s+(?:is\\s+)?this\\s+(?:call|about|regarding)\\b"
    "|\\bwhat\\s+(?:are|r)\\s+you\\s+calling\\s+about\\b"
    "|\\bwhy\\s+(?:are|r)\\s+you\\s+calling\\b"
    "|\\bwhat'?s\\s+(?:the\\s+)?(?:call|this)\\s+about\\b"
    "|\\bcall\\s+ke\\s+baare\\s+mein\\b|\\bcall\\s+kyo(n|un)?\\b"
    "|\\bkaun\\s+(?:bol|baat)\\s+rah|कॉल क्या|क्यों कॉल", true);

const Regex FIRM_REJECTION_RE(
    "\\bnot interested (?:at all|really|finally|anymore|any more)\\b"
    "|\\bnever interested\\b|\\bfinal answer\\b|\\bfirm no\\b"
    "|\\bbilkul (?:nahi|nahin|interested nahi)\\b"
    "|\\bpakka (?:nahi|nahin|nhi)\\b"
    "|\\b(?:chhodo|chodo|chhodiye|band karo|bas karo|rehne do)\\b"
    "|\\bnot interested,?\\s*(?:please\\s+)?(?:stop|don'?t call)\\b"
    "|\\b(?:stop|don'?t)\\s+(?:calling|contacting|bothering)\\b"
    "|पक्का नहीं|बंद करो|छोड़ दो|फ़ोन बंद", true);

// --- priority topics ---
const Regex PRIORITY_SPACE_RE_R(
    "\\b(space|layout|spacious|room size|balcon\\w*)\\b"
    "|(स्पेस|लेआउट|कमरे|बालकनी)", true);
const Regex PRIORITY_LOCATION_RE_R(
    "\\b(location|commute|connectivity|oragadam)\\b"
    "|(लोकेशन|कनेक्टिविटी)", true);
const Regex PRIORITY_INVEST_RE_R(
    "\\b(invest\\w*|roi|returns?|rental|yield|nivesh|nibesh)\\b"
    "|(निवेश|रिटर्न|किराया)", true);
const Regex PRIORITY_CUE_RE_R(
    "\\b(actually|instead|priority|matters?\\s+(?:most|more)"
    "|more\\s+important|zyada\\s+important|focus\\s+on|main\\s+(?:thing|factor|concern|priority)"
    "|top\\s+priority|prefer|rather|change|sabse\\s+(?:zaroori|important|pehle)"
    "|se\\s+zyada)\\b"
    "|(दरअसल|प्राथमिकता|सबसे जरूरी|ज्यादा जरूरी|बजाय)",
    true);

const Regex INTEREST_FAMILY_RE(
    "\\b(famil\\w*|ghar|bachch\\w*|bacch\\w*|kids?|children"
    "|self[- ]?use|end[- ]?use|apne liye|apni liye|rehne)\\b", true);
const Regex INTEREST_INVEST_RE(
    "\\b(invest\\w*|investment|rental|rent|rents|renting|yield"
    "|nivesh\\w*|nibesh\\w*|returns?|appreciation)\\b", true);

const Regex POLAR_LASTQ_TIME_RE(
    "good time|convenient|time to (talk|chat|speak)|"
    "time for (a )?(quick )?(chat|call|conversation)", true);
const Regex POLAR_LASTQ_ANYQ_RE(
    "anything specific|any questions|any specific|"
    "questions?\\b[^?]*(know|have|like)|"
    "like to know|want to know|any doubts?", true);
const Regex POLAR_LASTQ_INTERESTED_RE("\\binterested\\b", true);
const Regex POLAR_LASTQ_BUDGET_RE(
    "budget|afford|within your|price[^?]*(ok|fine|work)|"
    "ok with the (price|cost)", true);
const Regex POLAR_LASTQ_VISIT_RE(
    "site visit|\\bvisit\\b|callback|call ?back|manager", true);
const Regex OFFER_LASTQ_TIME_RE(
    "good time|convenient|time to (talk|chat|speak)|"
    "time for (a )?(quick )?(chat|call|conversation)", true);
const Regex OFFER_LASTQ_VISIT_RE(
    "site visit|\\bvisit\\b|site tour|appointment|"
    "come (over|see)|dekhein|aane", true);
const Regex OFFER_LASTQ_CALLBACK_RE(
    "call ?back|callback|call you|manager.*call|"
    "someone.*call|call.*manager", true);
const Regex CONTACT_CONSENT_RE(
    "number|phone|mobile|contact|details?|share|personal", true);
const Regex PRIO_FALLBACK_LASTQ_RE(
    "\\b(space|layout|spacious|room)\\b|स्पेस", true);
const Regex ASKING_PRIO_LASTQ_RE(
    "space.{0,20}location.{0,20}invest|matters?\\s+most|sabse\\s+important",
    true);
const Regex LQ_FAMILY_RE("famil|ghar|bachch|kids", true);
const Regex LQ_INVEST_RE("invest|rent|yield|appreciat", true);

// curated retrieval per objection/signal
const std::map<std::string, std::vector<std::string>> OBJECTION_QUERIES = {
    {"location_objection", {"location", "overview", "education", "healthcare"}},
    {"value_objection", {"philosophy", "configuration", "amenities",
                         "location", "investment"}},
    {"price_objection", {"pricing", "configuration", "amenities"}},
    {"exploring", {"overview", "configuration", "amenities", "location"}},
    {"comparing", {"overview", "configuration", "amenities", "location",
                   "pricing"}},
    {"trust_objection", {"overview", "configuration", "amenities",
                         "project_status", "compliance"}},
    {"investment_objection", {"investment", "location", "pricing", "overview"}},
    {"already_homeowner", {"overview", "configuration", "location"}},
};

const std::map<std::string, std::vector<std::string>> PRIORITY_QUERIES = {
    {"space", {"configuration", "philosophy", "compliance"}},
    {"location", {"location", "overview"}},
    {"investment", {"investment", "location", "pricing", "overview"}},
};
const std::map<std::string, std::vector<std::string>> OBJECTION_PRIORITY_QUERIES = {
    {"location", {"location", "education", "healthcare", "overview"}},
};
const std::map<std::string, std::pair<std::string, std::string>> PRIORITY_INTENTS = {
    {"space", {"ask_size", "value_build"}},
    {"location", {"ask_location", "value_build"}},
    {"investment", {"ask_investment", "value_build"}},
};

const std::map<std::string, std::tuple<std::string, std::string, std::string>> SIGNAL_MAP = {
    {"busy", {"busy", "acknowledge_and_defer", "acknowledge"}},
    {"pause", {"busy", "acknowledge_and_defer", "acknowledge"}},
    {"bare_no", {"hesitation", "handle_objection", "handle_objection"}},
    {"not_interested", {"not_interested", "close_conversation", "close"}},
    {"send_details", {"send_details", "continue_sales_flow", "offer_next_step"}},
    {"wants_callback", {"wants_callback", "continue_sales_flow", "offer_next_step"}},
    {"wants_human", {"wants_callback", "continue_sales_flow", "offer_next_step"}},
    {"team_confirm", {"team_confirm", "continue_sales_flow", "answer_question"}},
    {"comparing", {"comparison_objection", "handle_objection", "handle_objection"}},
    {"exploring", {"hesitation", "handle_objection", "handle_objection"}},
    {"family_discussion", {"hesitation", "handle_objection", "handle_objection"}},
    {"location_objection", {"location_objection", "handle_objection", "handle_objection"}},
    {"value_objection", {"value_objection", "handle_objection", "handle_objection"}},
    {"trust_objection", {"trust_objection", "handle_objection", "handle_objection"}},
    {"investment_objection", {"investment_objection", "handle_objection", "handle_objection"}},
    {"hesitation", {"hesitation", "handle_objection", "handle_objection"}},
    {"price_objection", {"price_objection", "handle_objection", "handle_objection"}},
    {"already_homeowner", {"homeowner", "handle_objection", "handle_objection"}},
    {"visit_interest", {"visit_interest", "continue_sales_flow", "offer_next_step"}},
    {"ask_booking", {"ask_booking", "answer_customer_question", "answer_question"}},
};

// expand category names to their CATEGORY_QUERIES strings
std::vector<std::string> cat_queries(const std::vector<std::string>& cats) {
    std::vector<std::string> out;
    for (const auto& c : cats) {
        auto it = CATEGORY_QUERIES.find(c);
        if (it != CATEGORY_QUERIES.end()) out.push_back(it->second);
    }
    return out;
}

std::vector<std::string> objection_queries(const std::string& signal) {
    auto it = OBJECTION_QUERIES.find(signal);
    return it != OBJECTION_QUERIES.end() ? cat_queries(it->second)
                                         : std::vector<std::string>{};
}
std::vector<std::string> priority_queries(const std::string& prio) {
    auto it = PRIORITY_QUERIES.find(prio);
    return it != PRIORITY_QUERIES.end() ? cat_queries(it->second)
                                        : std::vector<std::string>{};
}

// ---- token helpers ----
const Regex TOKEN_LETTER_RE("[a-z']+");
const Regex REPEAT_RE("(.)\\1+");
const Regex DEV_TOKEN_RE("[ऀ-ॣ०-ॿ]+");

std::string collapse_repeats(const std::string& tok) {
    // Python re.sub(r"(.)\1+", r"\1", tok): collapse runs of identical chars
    if (tok.empty()) return tok;
    std::string out;
    out += tok[0];
    for (size_t i = 1; i < tok.size(); ++i)
        if (tok[i] != tok[i - 1] || (i + 1 < tok.size() && tok[i + 1] == tok[i])) {
            // keep first of each run
        }
    // simpler correct impl:
    out.clear();
    for (size_t i = 0; i < tok.size();) {
        out += tok[i];
        size_t j = i + 1;
        while (j < tok.size() && tok[j] == tok[i]) j++;
        i = j;
    }
    return out;
}

bool one_edit(const std::string& a_in, const std::string& b_in) {
    std::string a = a_in, b = b_in;
    if (a == b) return true;
    int la = (int)a.size(), lb = (int)b.size();
    if (std::abs(la - lb) > 1) return false;
    if (la == lb) {
        int diff = 0;
        for (int i = 0; i < la; ++i) if (a[i] != b[i]) diff++;
        return diff <= 1;
    }
    if (la > lb) { std::swap(a, b); std::swap(la, lb); }
    int i = 0, j = 0, edits = 0;
    while (i < la && j < lb) {
        if (a[i] == b[j]) { i++; j++; }
        else { edits++; j++; if (edits > 1) return false; }
    }
    return true;
}

bool tok_in(const std::string& tok, const std::set<std::string>& vocab) {
    if (vocab.count(tok)) return true;
    std::string collapsed = collapse_repeats(tok);
    if (vocab.count(collapsed)) return true;
    if (tok.size() < 4) return false;
    bool alpha = std::all_of(tok.begin(), tok.end(),
                             [](char c) { return isalpha((unsigned char)c); });
    if (!alpha) return false;
    for (const auto& v : vocab) {
        if (!v.empty() && std::abs((int)v.size() - (int)tok.size()) <= 1 &&
            one_edit(tok, v))
            return true;
    }
    return false;
}

bool all_tokens_in(const std::vector<std::string>& tokens,
                   const std::set<std::string>& vocab) {
    for (const auto& t : tokens)
        if (!tok_in(t, vocab)) return false;
    return true;
}

std::vector<std::string> dev_tokens_of(const std::string& lowered) {
    std::vector<std::string> out;
    static const std::regex dre(DEV_TOKEN_RE.pattern);
    for (std::sregex_iterator it(std::cbegin(lowered), std::cend(lowered), dre), end;
         it != end; ++it)
        out.push_back(it->str());
    return out;
}

int word_count(const std::string& s) {
    std::istringstream iss(s);
    std::string w;
    int n = 0;
    while (iss >> w) n++;
    return n;
}

}  // namespace

// Exported for the orchestrator (callback stop-text sanity check).
const std::map<std::string, std::string> INTENT_CATEGORY = {
    {"ask_price", "pricing"},
    {"ask_location", "location"},
    {"ask_amenities", "amenities"},
    {"ask_schools", "education"},
    {"ask_hospital", "healthcare"},
    {"ask_booking", "booking"},
    {"ask_investment", "investment"},
    {"ask_size", "configuration"},
    {"ask_vastu", "compliance"},
    {"ask_project_status", "project_status"},
    {"ask_minmax", "philosophy"},
};

const Regex OPT_OUT_PERMANENT_RE(
    "\\b(?:stop|quit)\\s+(?:calling|contacting|messaging|phoning"
    "|ringing|calling me|calling us)\\b"
    "|\\b(?:don'?t|do not|dont|never)\\s+(?:call|contact|message"
    "|messaging|phone|ring|reach|bother|get in touch)\\w*\\b"
    "|\\bno more (?:calls?|messages?|contact|communication)\\b"
    "|\\b(?:remove|delete|hatao|hata|nikalo|nikal)\\w*\\s+"
    "(?:my|mera|mere|meri|our|the|apna|apne)?\\s*"
    "(?:number|phone|contact|details?)\\b"
    "|\\b(?:number|phone|contact)\\s+(?:remove|delete|hata|nikal)\\w*"
    "|\\b(?:calls?|calling|phone|contact)\\s+mat\\b"
    "|\\bmat\\s+(?:call|phone|contact|bulao|bulana|bulao)\\w*\\b"
    "|\\b(?:calls?|calling|phone)\\s+band\\b"
    "|\\bopt.?out\\b|\\bunsubscribe\\b|\\bspam\\s+(?:calls?|messages?)\\b"
    "|\\bno need to (?:call|contact|phone|message|reach)\\w*"
    "\\s+(?:me\\s+|us\\s+)?again\\b"
    "|\\bno need for (?:anymore|any more|future|further)"
    "\\s+(?:calls?|contact|messages?)\\b"
    "|कॉल\\s*मत|नंबर\\s*हटा|ब्लॉक\\s*कर|कॉल\\s*बंद", true);
const Regex DECLINE_TEMPORARY_RE(
    "\\babhi\\s+(?:nahi|nahin|nhi)\\b|\\babhi\\s+ke\\s+liye\\s+nahi\\b"
    "|\\bnot\\s+right\\s+now\\b"
    "|\\bright\\s+now\\s+(?:no|not|don'?t|cant|can'?t)\\b"
    "|\\bbaad\\s+me(?:in)?\\b|\\blater\\b"
    "|\\babhi\\s+time\\s+nahi\\b|\\btime\\s+nahi\\s+(?:hai|mil)\\b"
    "|\\babhi\\s+(?:busy|occupied|free nahi)\\b"
    "|\\babhi\\s+(?:dekhna|lena|karna|jaana|interested)\\s+nahi\\b"
    "|\\bnot\\s+(?:planning|plan|buying|purchasing|ready|decided"
    "|in\\s+the\\s+market|looking)\\b"
    "|\\bnot\\s+(?:at\\s+the\\s+moment|at\\s+this\\s+time|currently"
    "|now|today|yet)\\b"
    "|\\bmaybe\\s+later\\b|\\bnot\\s+now\\b"
    "|\\babhi\\s+(?:decide|decision|soch|sochna|planning|plan"
    "|purchase|buying|dekhna|lena|karna)\\b[^.?!]{0,30}"
    "\\b(?:nahi|nahin|nhi|mat)\\b"
    "|\\bfilhaal\\s+(?:nahi|nahin|nhi|mat)\\b"
    "|\\bfilhal\\s+(?:nahi|nahin|nhi|mat)\\b"
    "|\\b(?:sochenge|sochenge|decide\\s+kar(?:e|enge|unga))\\b"
    "|अभी\\s+नहीं|अभी\\s+के\\s+लिए\\s+नहीं|बाद\\s+में"
    "|फिलहाल\\s+नहीं|अभी\\s+फिलहाल|बाद\\s+में\\s+सोचेंगे", true);
const Regex DECLINE_REJECTION_RE(
    "\\binterest\\s+nahi\\b|\\binterested\\s+nahi\\b|\\bnot\\s+interested\\b"
    "|\\bnahi\\s+chahiye\\b|\\bchahiye\\s+nahi\\b|\\bmat\\s+chahiye\\b"
    "|\\bdon'?t\\s+want\\b|\\bdo\\s+not\\s+want\\b|\\bnot\\s+for\\s+me\\b"
    "|\\bnahi\\s+lena\\b|\\bnahi\\s+dena\\b|\\bno\\s+thanks?\\b"
    "|\\bpass\\s+(?:kar|kare|karna|do)\\b|\\bnahi\\s+dekhna\\b"
    "|पसंद\\s+नहीं|इंटरेस्टेड\\s+नहीं|नहीं\\s*चाहिए", true);

// ---------------- module-level helpers ----------------

std::vector<std::string> reply_tokens(const std::string& text) {
    std::vector<std::string> out;
    std::string low = to_lower(text);
    static const std::regex tre(TOKEN_LETTER_RE.pattern);
    for (std::sregex_iterator it(std::cbegin(low), std::cend(low), tre), end; it != end; ++it)
        out.push_back(it->str());
    return out;
}

bool is_affirmation(const std::string& text) {
    auto tokens = reply_tokens(text);
    return !tokens.empty() && all_tokens_in(tokens, AFFIRM_TOKENS);
}

bool is_permission_grant(const std::string& text) {
    std::string lowered = to_lower(text);
    auto tokens = reply_tokens(text);
    auto dev = dev_tokens_of(lowered);
    bool dev_strong = false;
    if (!dev.empty()) {
        for (const auto& t : dev)
            if (!PERMISSION_DEV_TOKENS.count(t)) return false;
        for (const auto& t : dev)
            if (PERMISSION_DEV_STRONG.count(t)) dev_strong = true;
    }
    if (tokens.empty())
        return !dev.empty() && dev_strong;
    if (!all_tokens_in(tokens, PERMISSION_TOKENS)) return false;
    if (dev_strong) return true;
    for (const auto& t : tokens)
        if (tok_in(t, PERMISSION_STRONG)) return true;
    return false;
}

bool is_acknowledgement(const std::string& text) {
    auto tokens = reply_tokens(text);
    return !tokens.empty() && all_tokens_in(tokens, ACK_TOKENS);
}

std::string polar_kind(const std::string& text) {
    std::string lowered = to_lower(text);
    auto tokens = reply_tokens(text);
    auto dev = dev_tokens_of(lowered);
    if (tokens.empty() && dev.empty()) return "";
    std::string lkind;
    if (!tokens.empty()) {
        if (all_tokens_in(tokens, YES_TOKENS)) lkind = "yes";
        else if (all_tokens_in(tokens, NO_TOKENS)) lkind = "no";
        else return "";
    }
    std::string dkind;
    if (!dev.empty()) {
        bool y = true, n = true;
        for (const auto& t : dev) {
            if (!DEV_YES_TOKENS.count(t)) y = false;
            if (!DEV_NO_TOKENS.count(t)) n = false;
        }
        if (y) dkind = "yes";
        else if (n) dkind = "no";
        else return "";
    }
    if (!lkind.empty() && !dkind.empty() && lkind != dkind) return "";
    return !lkind.empty() ? lkind : dkind;
}

bool is_booking_question(const std::string& text) {
    return BOOKING_QUESTION_RE.search(text);
}

std::string chosen_priority(const std::string& text) {
    struct TP { const char* name; const Regex* re; };
    const TP tps[] = {
        {"space", &PRIORITY_SPACE_RE_R},
        {"location", &PRIORITY_LOCATION_RE_R},
        {"investment", &PRIORITY_INVEST_RE_R},
    };
    std::vector<std::string> hits;
    for (const auto& tp : tps)
        if (tp.re->search(text)) hits.push_back(tp.name);
    if (hits.empty()) return "";
    if (hits.size() == 1) return hits[0];
    std::string lowered = to_lower(text);
    std::string best;
    long best_pos = -1;
    for (const auto& tp : tps) {
        if (std::find(hits.begin(), hits.end(), tp.name) == hits.end())
            continue;
        // iterate matches
        static const std::regex re_space(PRIORITY_SPACE_RE_R.pattern);
        static const std::regex re_loc(PRIORITY_LOCATION_RE_R.pattern);
        static const std::regex re_inv(PRIORITY_INVEST_RE_R.pattern);
        const std::regex* re = tp.name == std::string("space") ? &re_space
                              : tp.name == std::string("location") ? &re_loc
                              : &re_inv;
        std::string::const_iterator it = lowered.cbegin();
        std::smatch m;
        while (std::regex_search(it, lowered.cend(), m, *re)) {
            long pos = (long)m.position();
            std::string prefix = lowered.substr(
                pos > 18 ? pos - 18 : 0, pos > 18 ? 18 : pos);
            std::string suffix = lowered.substr(
                pos + (long)m.length(), 14);
            bool skip = false;
            if (Regex("\\b(than|over|instead of|not)\\s*$", false).search(prefix))
                skip = true;
            if (Regex("^\\s*se\\s+(zyada|jyada)\\b", false).search(suffix))
                skip = true;
            if (!skip && pos > best_pos) { best_pos = pos; best = tp.name; }
            it = m.suffix().first;
        }
    }
    return best.empty() ? hits.back() : best;
}

// ---------------- ReasoningEngine ----------------

ReasoningEngine::ReasoningEngine(const SalesEngine& sales,
                                 DecisionClassifier* classifier)
    : sales_(sales), classifier_(classifier) {}

AgentDecision ReasoningEngine::decide(const Perception& p,
                                      const SessionState& state,
                                      const std::set<std::string>& covered) {
    // scripted call-flow beats still pending
    bool flow_pending = !entities_get_str(state.entities, "_call_session").empty() &&
                        entities_get_int(state.entities, "_call_flow_total") != 0 &&
                        entities_get_str(state.entities, "_call_flow_done").empty();
    bool intro_pending = flow_pending ||
        (!entities_get_str(state.entities, "_call_session").empty() &&
         entities_get_str(state.entities, "_intro_delivered").empty());
    if (is_permission_grant(p.text) &&
        (state.stage == "opening" || state.stage.empty()) &&
        (state.call_permission != "granted" || intro_pending)) {
        AgentDecision d;
        d.intent = "permission_granted"; d.goal = "continue_sales_flow";
        d.conversation_stage = "opening";
        d.entities = json::object();
        d.entities["kb_queries"] = json::array({
            CATEGORY_QUERIES.at("overview"),
            CATEGORY_QUERIES.at("configuration")});
        d.knowledge_required = true; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        return d;
    }

    if (flow_pending && NOT_HOMEOWNER_RE.search(p.text)) {
        AgentDecision d;
        d.intent = "not_homeowner"; d.goal = "continue_sales_flow";
        d.conversation_stage = "opening";
        d.sales_guidance_required = false;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        return d;
    }
    if (flow_pending && CALL_ABOUT_RE.search(p.text)) {
        AgentDecision d;
        d.intent = "permission_granted"; d.goal = "continue_sales_flow";
        d.conversation_stage = "opening";
        d.entities = json::object();
        d.entities["kb_queries"] = json::array({CATEGORY_QUERIES.at("overview")});
        d.knowledge_required = true; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        return d;
    }

    if (p.small_talk == "greeting") {
        AgentDecision d;
        d.intent = "greeting"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage;
        d.response_strategy = "greet"; d.resume_sales_flow = p.has_history;
        return d;
    }
    if (p.small_talk == "thanks" || p.small_talk == "goodbye") {
        AgentDecision d;
        d.intent = p.small_talk == "goodbye" ? "goodbye" : "thanks";
        d.goal = "close_conversation"; d.conversation_stage = "closed";
        d.response_strategy = "close";
        return d;
    }

    // bare yes/no resolved against the agent's last question
    auto polar = resolve_polar(p, state);
    if (polar) return *polar;

    auto offer = resolve_offer_reply(p, state);
    if (offer) return *offer;

    auto decline = decline_decision(p, state);
    if (decline) return *decline;

    if (p.signal) {
        std::string signal_name = p.signal->name;
        if (signal_name == "not_interested")
            return rejection_decision(p, state);
        if (signal_name == "visit_interest" &&
            p.question_intent == "ask_booking" &&
            is_booking_question(p.text))
            signal_name = "ask_booking";
        auto sit = SIGNAL_MAP.find(signal_name);
        if (sit == SIGNAL_MAP.end()) {
            AgentDecision d;
            d.intent = "unknown"; d.goal = "continue_sales_flow";
            d.conversation_stage = state.stage;
            d.knowledge_required = true; d.sales_guidance_required = true;
            d.response_strategy = "answer_question";
            d.resume_sales_flow = p.has_history;
            return d;
        }
        auto& tup = sit->second;
        std::vector<std::string> kb_queries = objection_queries(signal_name);
        if (signal_name == "value_objection" || signal_name == "price_objection" ||
            signal_name == "hesitation" || signal_name == "investment_objection" ||
            signal_name == "trust_objection" || signal_name == "comparing") {
            std::string prio = state.primary_buying_priority;
            if (prio.empty()) prio = chosen_priority(p.text);
            auto pit = OBJECTION_PRIORITY_QUERIES.find(prio);
            std::vector<std::string> p_queries =
                pit != OBJECTION_PRIORITY_QUERIES.end()
                    ? cat_queries(pit->second)
                    : priority_queries(prio);
            for (auto it = p_queries.rbegin(); it != p_queries.rend(); ++it) {
                if (std::find(kb_queries.begin(), kb_queries.end(), *it) ==
                    kb_queries.end())
                    kb_queries.insert(kb_queries.begin(), *it);
            }
            if (kb_queries.size() > 5) kb_queries.resize(5);
        }
        AgentDecision d;
        d.intent = std::get<0>(tup);
        d.goal = std::get<1>(tup);
        d.conversation_stage = "objection";
        if (!kb_queries.empty()) d.entities["kb_queries"] = kb_queries;
        d.knowledge_required = starts_with(d.intent, "ask_") ||
                               !kb_queries.empty();
        d.sales_guidance_required = true;
        d.response_strategy = std::get<2>(tup);
        d.resume_sales_flow = true;
        return d;
    }

    // explicit priority switch / reply to priority question
    std::string last_q = last_agent_question(state);
    bool asking_prio = ASKING_PRIO_LASTQ_RE.search(last_q);
    bool is_explicit_switch = PRIORITY_CUE_RE_R.search(p.text);
    std::string prio_chosen = chosen_priority(p.text);
    bool restating_prio = !state.primary_buying_priority.empty() &&
                          p.question_intent.empty() &&
                          word_count(p.text) <= 8 &&
                          prio_chosen == state.primary_buying_priority;
    std::string prio_choice =
        (asking_prio || is_explicit_switch || restating_prio) ? prio_chosen : "";
    bool multi_intent = p.question_intents.size() > 1;
    if (!prio_choice.empty() && !multi_intent && p.question_intent != "ask_price") {
        auto pit = PRIORITY_INTENTS.find(prio_choice);
        if (pit != PRIORITY_INTENTS.end()) {
            AgentDecision d;
            d.intent = pit->second.first;
            d.goal = "answer_customer_question";
            d.conversation_stage = pit->second.second;
            d.entities = json::object();
            d.entities["kb_queries"] = priority_queries(prio_choice);
            d.entities["priority_choice"] = prio_choice;
            if (!state.primary_buying_priority.empty() &&
                state.primary_buying_priority != prio_choice)
                d.entities["priority_switch"] =
                    state.primary_buying_priority + "->" + prio_choice;
            d.knowledge_required = true; d.sales_guidance_required = true;
            d.response_strategy = "answer_question"; d.resume_sales_flow = true;
            return d;
        }
    }

    // interest STATEMENTS (no "?") are information, not questions
    if (p.text.find('?') == std::string::npos &&
        entities_get_double(p.entities, "budget_lakh") == 0.0) {
        auto stated = stated_interests(p.text);
        if (!stated.empty()) {
            AgentDecision d;
            d.intent = "continuation"; d.goal = "continue_sales_flow";
            d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
            d.entities = json::object();
            d.entities["followup"] = "interest_statement";
            d.entities["stated_interests"] = stated;
            if (stated.size() > 1) d.entities["both_interests"] = true;
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "continue"; d.resume_sales_flow = p.has_history;
            return d;
        }
    }

    if (!p.question_intent.empty()) {
        std::string intent = p.question_intent;
        AgentDecision d;
        d.intent = intent;
        d.goal = starts_with(intent, "ask_") ? "answer_customer_question"
                                             : "continue_sales_flow";
        d.conversation_stage = "discovery";
        auto plan = answer_plan(p);
        if (plan.size() > 1) {
            d.entities["answer_plan"] = plan;
            d.entities["multi_question"] = true;
        }
        std::vector<std::string> queries;
        auto iq = INTENT_QUERIES.find(intent);
        if (iq != INTENT_QUERIES.end()) queries = iq->second;
        for (const auto& qi : (plan.empty() ? std::vector<std::string>{intent} : plan)) {
            auto cit = INTENT_CATEGORY.find(qi);
            if (cit != INTENT_CATEGORY.end()) {
                auto cq = CATEGORY_QUERIES.find(cit->second);
                if (cq != CATEGORY_QUERIES.end() &&
                    std::find(queries.begin(), queries.end(), cq->second) == queries.end())
                    queries.push_back(cq->second);
            }
        }
        if (!queries.empty()) {
            if (queries.size() > 5) queries.resize(5);
            d.entities["kb_queries"] = queries;
        }
        if (state.primary_buying_priority.empty()) {
            if (intent == "ask_size") d.entities["priority_choice"] = "space";
            else if (intent == "ask_location") d.entities["priority_choice"] = "location";
            else if (intent == "ask_investment") d.entities["priority_choice"] = "investment";
        }
        d.knowledge_required = starts_with(intent, "ask_");
        d.sales_guidance_required = intent == "ask_booking";
        d.response_strategy = "answer_question";
        d.resume_sales_flow = state.stage != "opening" && state.stage != "closed";
        return d;
    }

    // fallback priority-choice catch
    if (contains(last_q, "space") &&
        PRIO_FALLBACK_LASTQ_RE.search(p.text)) {
        AgentDecision d;
        d.intent = "ask_size"; d.goal = "answer_customer_question";
        d.conversation_stage = "value_build";
        d.entities = json::object();
        d.entities["kb_queries"] = priority_queries("space");
        d.entities["priority_choice"] = "space";
        d.knowledge_required = true; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        return d;
    }

    // budget statement = information
    if (BUDGET_INFO_RE.search(p.text) &&
        entities_get_double(p.entities, "budget_lakh") != 0.0 &&
        p.question_intent.empty()) {
        AgentDecision d;
        d.intent = "continuation"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "qualification" : state.stage;
        d.entities = json::object();
        d.entities["followup"] = "budget_shared";
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "continue"; d.resume_sales_flow = p.has_history;
        return d;
    }

    // active visit/lead collection must never fall to unknown
    if (!entities_get_str(state.entities, "_lead_collect").empty() ||
        !entities_get_str(state.entities, "_lead_saved").empty() ||
        state.stage == "visit_cta" || state.stage == "conversion" ||
        state.stage == "callback") {
        auto cd = extract_contact_details(p.text);
        bool any_detail = !cd.value("date", "").empty() ||
                          !cd.value("time", "").empty() ||
                          !cd.value("phone", "").empty() ||
                          cd.value("phone_invalid", false) ||
                          !cd.value("name", "").empty() ||
                          !cd.value("lead_type", "").empty() ||
                          (cd.value("consent", "") == "yes" ||
                           cd.value("consent", "") == "no");
        if (any_detail || !entities_get_str(state.entities, "_lead_collect").empty()) {
            bool is_cb = entities_get_str(state.entities, "lead_type") ==
                             "sales_manager_call" &&
                         cd.value("lead_type", "") != "site_visit";
            AgentDecision d;
            d.intent = is_cb ? "wants_callback" : "visit_interest";
            d.goal = "continue_sales_flow";
            d.conversation_stage = "conversion";
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "offer_next_step"; d.resume_sales_flow = true;
            return d;
        }
    }

    // bare acknowledgement/continuer
    if (is_acknowledgement(p.text)) {
        if ((state.stage == "visit_cta" || state.stage == "conversion") &&
            entities_get_str(state.entities, "_lead_collect").empty() &&
            state.last_intent != "clarification" &&
            polar_kind(p.text) == "yes") {
            AgentDecision d;
            d.intent = "visit_interest"; d.goal = "continue_sales_flow";
            d.conversation_stage = state.stage;
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "offer_next_step";
            d.resume_sales_flow = p.has_history;
            return d;
        }
        return ack_decision(p, state);
    }

    // contextual references before follow-up handling
    auto ref = resolve_reference(p, state);
    if (ref) return *ref;

    auto followup = followup_decision(p, state, covered);
    if (followup) return *followup;

    if (INTRO_RE.search(p.text)) {
        AgentDecision d;
        d.intent = "general_question"; d.goal = "answer_customer_question";
        d.conversation_stage = "discovery";
        d.knowledge_required = true; d.response_strategy = "answer_question";
        d.entities = json::object();
        d.entities["kb_queries"] = json::array({CATEGORY_QUERIES.at("overview")});
        d.entities["followup"] = "intro";
        d.resume_sales_flow = false;
        return d;
    }

    // ambiguous message: one compact LLM classification attempt
    if (classifier_ && p.text.size() > 3 && classifier_worth_it(p, state)) {
        auto decision = classifier_->classify(p.text, classifier_context(state));
        if (decision) {
            decision->conversation_stage =
                state.stage.empty() ? "discovery" : state.stage;
            decision->resume_sales_flow = p.has_history;
            return *decision;
        }
    }

    if (word_count(p.text) <= 4 && !state.last_topic.empty()) {
        AgentDecision d;
        d.intent = "general_question"; d.goal = "answer_customer_question";
        d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
        d.knowledge_required = true; d.response_strategy = "answer_question";
        d.entities = json::object();
        d.entities["followup"] = "elaborate";
        d.resume_sales_flow = p.has_history;
        return d;
    }

    // genuinely unclassifiable
    AgentDecision d;
    d.intent = "unknown"; d.goal = "continue_sales_flow";
    d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
    d.knowledge_required = true; d.sales_guidance_required = true;
    d.response_strategy = "answer_question";
    d.resume_sales_flow = p.has_history;
    d.source = "fallback";
    return d;
}

// ---------------- helpers ----------------

std::string ReasoningEngine::last_agent_question(const SessionState& state) {
    for (auto it = state.history.rbegin(); it != state.history.rend(); ++it) {
        if (it->role == "assistant") {
            std::string content = trim(it->content);
            if (content.find('?') != std::string::npos)
                return to_lower(content);
            return "";
        }
    }
    return "";
}

AgentDecision ReasoningEngine::ack_decision(const Perception& p,
                                            const SessionState& state) const {
    AgentDecision d;
    d.intent = "acknowledgement"; d.goal = "continue_sales_flow";
    d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
    d.knowledge_required = false; d.sales_guidance_required = true;
    d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
    return d;
}

std::optional<AgentDecision> ReasoningEngine::resolve_polar(
    const Perception& p, const SessionState& state) const {
    std::string kind = polar_kind(p.text);
    if (kind.empty()) return std::nullopt;
    std::string q = last_agent_question(state);
    if (q.empty()) return std::nullopt;

    if (POLAR_LASTQ_TIME_RE.search(q)) {
        if (kind == "no") {
            AgentDecision d;
            d.intent = "busy"; d.goal = "acknowledge_and_defer";
            d.conversation_stage = "objection";
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "acknowledge"; d.resume_sales_flow = true;
            return d;
        }
        return std::nullopt;
    }
    if (POLAR_LASTQ_ANYQ_RE.search(q))
        return ack_decision(p, state);
    if (POLAR_LASTQ_INTERESTED_RE.search(q)) {
        if (kind == "no") {
            AgentDecision d;
            d.intent = "not_interested"; d.goal = "close_conversation";
            d.conversation_stage = "closed";
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "close"; d.resume_sales_flow = true;
            return d;
        }
        return std::nullopt;
    }
    if (POLAR_LASTQ_BUDGET_RE.search(q)) {
        if (kind == "no") {
            AgentDecision d;
            d.intent = "price_objection"; d.goal = "handle_objection";
            d.conversation_stage = "objection";
            d.knowledge_required = true; d.sales_guidance_required = true;
            d.response_strategy = "handle_objection"; d.resume_sales_flow = true;
            return d;
        }
        return std::nullopt;
    }
    if (POLAR_LASTQ_VISIT_RE.search(q)) {
        if (kind == "yes") {
            AgentDecision d;
            d.intent = "visit_interest"; d.goal = "continue_sales_flow";
            d.conversation_stage = state.stage.empty() ? "visit_cta" : state.stage;
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "offer_next_step"; d.resume_sales_flow = true;
            return d;
        }
        return ack_decision(p, state);
    }
    return ack_decision(p, state);
}

std::string ReasoningEngine::last_agent_message(const SessionState& state) {
    for (auto it = state.history.rbegin(); it != state.history.rend(); ++it)
        if (it->role == "assistant" && !trim(it->content).empty())
            return trim(it->content);
    return "";
}

std::optional<AgentDecision> ReasoningEngine::resolve_offer_reply(
    const Perception& p, const SessionState& state) const {
    auto tokens = reply_tokens(p.text);
    if (tokens.empty() || tokens.size() > 6 || p.text.find('?') != std::string::npos)
        return std::nullopt;
    if (!all_tokens_in(tokens, OFFER_ACCEPT_TOKENS)) return std::nullopt;
    bool strong = false;
    for (const auto& t : tokens)
        if (tok_in(t, OFFER_STRONG)) strong = true;
    if (!strong) return std::nullopt;
    std::string q = last_agent_question(state);
    if (q.empty()) return std::nullopt;

    if (OFFER_LASTQ_TIME_RE.search(q)) {
        bool intro_pending = !entities_get_str(state.entities, "_call_session").empty() &&
            entities_get_str(state.entities, "_intro_delivered").empty();
        if ((state.stage != "opening" && !state.stage.empty()) ||
            (state.call_permission == "granted" && !intro_pending))
            return std::nullopt;
        AgentDecision d;
        d.intent = "permission_granted"; d.goal = "continue_sales_flow";
        d.conversation_stage = "opening";
        d.entities = json::object();
        d.entities["kb_queries"] = json::array({
            CATEGORY_QUERIES.at("overview"),
            CATEGORY_QUERIES.at("configuration")});
        d.knowledge_required = true; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        return d;
    }
    if (OFFER_LASTQ_VISIT_RE.search(q)) {
        AgentDecision d;
        d.intent = "visit_interest"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "visit_cta" : state.stage;
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "offer_next_step"; d.resume_sales_flow = p.has_history;
        return d;
    }
    if (OFFER_LASTQ_CALLBACK_RE.search(q)) {
        AgentDecision d;
        d.intent = "wants_callback"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "callback" : state.stage;
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "offer_next_step"; d.resume_sales_flow = p.has_history;
        return d;
    }
    return std::nullopt;
}

std::optional<AgentDecision> ReasoningEngine::decline_decision(
    const Perception& p, const SessionState& state) const {
    std::string text = trim(p.text);
    if (text.empty()) return std::nullopt;
    if (OPT_OUT_PERMANENT_RE.search(text)) {
        AgentDecision d;
        d.intent = "not_interested"; d.goal = "close_conversation";
        d.conversation_stage = "closed";
        d.entities = json::object();
        d.entities["contact_opt_out"] = "permanent";
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "close"; d.resume_sales_flow = true;
        return d;
    }
    if (word_count(text) > 15) return std::nullopt;
    bool real_question = !p.question_intent.empty() &&
        (p.question_intent != "ask_booking" ||
         is_booking_question(text) || text.find('?') != std::string::npos);
    if (real_question) return std::nullopt;
    auto cd = extract_contact_details(text);
    if (cd.value("consent", "") == "no" && CONTACT_CONSENT_RE.search(text))
        return std::nullopt;
    if (DECLINE_TEMPORARY_RE.search(text)) {
        AgentDecision d;
        d.intent = "busy"; d.goal = "acknowledge_and_defer";
        d.conversation_stage = "objection";
        d.entities = json::object();
        d.entities["contact_opt_out"] = "temporary";
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "acknowledge"; d.resume_sales_flow = true;
        return d;
    }
    if (DECLINE_REJECTION_RE.search(text))
        return rejection_decision(p, state);
    return std::nullopt;
}

AgentDecision ReasoningEngine::rejection_decision(
    const Perception& p, const SessionState& state) const {
    std::string text = trim(p.text);
    int prior_soft = entities_get_int(state.entities, "_soft_rejections");
    int user_turns = 0;
    for (const auto& t : state.history)
        if (t.role == "user" && !trim(t.content).empty()) user_turns++;
    bool engaged = state.site_visit_interest ||
                   !state.primary_buying_priority.empty() ||
                   !entities_get_str(state.entities, "purpose").empty() ||
                   entities_get_double(state.entities, "budget_lakh") != 0.0 ||
                   (state.stage != "" && state.stage != "opening" &&
                    state.stage != "closed") ||
                   user_turns >= 2;
    if (engaged && prior_soft == 0 && state.last_intent != "soft_rejection" &&
        !FIRM_REJECTION_RE.search(text)) {
        AgentDecision d;
        d.intent = "soft_rejection"; d.goal = "handle_objection";
        d.conversation_stage = "objection";
        d.entities = json::object();
        d.entities["objection_type"] = "soft_rejection";
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "handle_objection"; d.resume_sales_flow = true;
        return d;
    }
    AgentDecision d;
    d.intent = "not_interested"; d.goal = "close_conversation";
    d.conversation_stage = "closed";
    d.knowledge_required = false; d.sales_guidance_required = true;
    d.response_strategy = "close"; d.resume_sales_flow = true;
    return d;
}

bool ReasoningEngine::classifier_worth_it(const Perception& p,
                                          const SessionState& state) const {
    std::string text = trim(p.text);
    if (text.empty() || word_count(text) > 12 ||
        text.find('?') != std::string::npos)
        return false;
    return !last_agent_question(state).empty() ||
           !state.pending_goal.empty() || !state.next_best_action.empty() ||
           !entities_get_str(state.entities, "_lead_collect").empty() ||
           (state.stage != "" && state.stage != "opening");
}

std::string ReasoningEngine::classifier_context(const SessionState& state) const {
    std::vector<std::string> bits;
    bits.push_back("stage=" + (state.stage.empty() ? "opening" : state.stage));
    if (!state.call_permission.empty())
        bits.push_back("call_permission=" + state.call_permission);
    if (!state.pending_goal.empty())
        bits.push_back("pending_goal=" + state.pending_goal);
    if (!state.next_best_action.empty())
        bits.push_back("next_best_action=" + state.next_best_action);
    if (!state.primary_buying_priority.empty())
        bits.push_back("primary_buying_priority=" + state.primary_buying_priority);
    if (state.site_visit_interest) bits.push_back("site_visit_interest=true");
    if (!entities_get_str(state.entities, "_lead_collect").empty())
        bits.push_back("collecting_visit_details=true");
    if (!entities_get_str(state.entities, "_lead_saved").empty())
        bits.push_back("visit_request_saved=true");
    std::string last_q = last_agent_question(state);
    if (!last_q.empty()) {
        bits.push_back("agent_last_question=" +
                       last_q.substr(0, 160));
    } else {
        std::string last_msg = last_agent_message(state);
        if (!last_msg.empty())
            bits.push_back("agent_last_message=" + last_msg.substr(0, 160));
    }
    return join(bits, "; ");
}

std::vector<std::string> ReasoningEngine::answer_plan(
    const Perception& p) const {
    std::string text = p.text;
    // split on sequence markers/commas
    std::vector<std::string> segs;
    {
        // emulate re.split with capture: we just split on the pattern
        // using regex_search iteration is complex; use std::regex_token_iterator
        // on the separator pattern
        static const std::regex sep(SEQ_SPLIT_RE.pattern,
                                    std::regex::ECMAScript |
                                        std::regex::icase);
        std::sregex_token_iterator it(text.begin(), text.end(), sep, -1);
        std::sregex_token_iterator end;
        for (; it != end; ++it) {
            std::string s = it->str();
            if (!trim(s).empty()) segs.push_back(s);
        }
    }
    std::vector<std::string> plan;
    if (segs.size() > 1) {
        for (const auto& seg : segs)
            for (const auto& i : sales_.ordered_question_intents(seg))
                if (std::find(plan.begin(), plan.end(), i) == plan.end())
                    plan.push_back(i);
    }
    if (plan.empty()) plan = sales_.ordered_question_intents(text);
    return plan;
}

std::vector<std::string> ReasoningEngine::topic_intents_in_order(
    const std::string& text) const {
    std::string lowered = to_lower(text);
    struct TP { const char* name; const Regex* re; };
    const TP tps[] = {
        {"space", &PRIORITY_SPACE_RE_R},
        {"location", &PRIORITY_LOCATION_RE_R},
        {"investment", &PRIORITY_INVEST_RE_R},
    };
    std::vector<std::pair<long, std::string>> hits;
    for (const auto& tp : tps) {
        static const std::regex re_space(PRIORITY_SPACE_RE_R.pattern);
        static const std::regex re_loc(PRIORITY_LOCATION_RE_R.pattern);
        static const std::regex re_inv(PRIORITY_INVEST_RE_R.pattern);
        const std::regex* re = tp.name == std::string("space") ? &re_space
                              : tp.name == std::string("location") ? &re_loc
                              : &re_inv;
        std::string::const_iterator it = lowered.cbegin();
        std::smatch m;
        if (std::regex_search(it, lowered.cend(), m, *re))
            hits.emplace_back((long)m.position(), tp.name);
    }
    std::sort(hits.begin(), hits.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> out;
    for (const auto& h : hits) out.push_back(h.second);
    return out;
}

std::optional<AgentDecision> ReasoningEngine::resolve_reference(
    const Perception& p, const SessionState& state) const {
    std::string text = trim(p.text);
    if (text.empty() || word_count(text) > 15) return std::nullopt;
    std::string last_q = last_agent_question(state);
    std::string topic = !state.last_topic.empty() ? state.last_topic : "";

    if (NEXT_RE.match(text)) {
        AgentDecision d;
        d.intent = "continuation"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
        d.entities = json::object();
        d.entities["followup"] = "next_step";
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "continue"; d.resume_sales_flow = p.has_history;
        return d;
    }
    if (text.find('?') != std::string::npos) return std::nullopt;

    if (BOTH_BARE_RE.match(text)) {
        std::vector<std::string> stated;
        if (LQ_FAMILY_RE.search(last_q)) stated.push_back("family");
        if (LQ_INVEST_RE.search(last_q)) stated.push_back("investment");
        if (stated.empty()) {
            for (const char* i : {"family", "investment"})
                if (std::find(state.preferences.begin(), state.preferences.end(), i)
                    != state.preferences.end())
                    stated.push_back(i);
        }
        if (stated.empty()) stated = {"family", "investment"};
        AgentDecision d;
        d.intent = "continuation"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
        d.entities = json::object();
        d.entities["followup"] = "interest_statement";
        d.entities["stated_interests"] = stated;
        d.entities["both_interests"] = true;
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "continue"; d.resume_sales_flow = p.has_history;
        return d;
    }

    if (BOTH_RE.search(text)) {
        auto topics = topic_intents_in_order(last_q);
        std::vector<std::string> intents;
        const auto& catmap = category_intent_map();
        if (topics.size() >= 2) {
            for (size_t i = 0; i < 2 && i < topics.size(); ++i) {
                auto pit = PRIORITY_INTENTS.find(topics[i]);
                if (pit != PRIORITY_INTENTS.end()) intents.push_back(pit->second.first);
            }
        } else if (!topic.empty()) {
            auto it = catmap.find(topic);
            if (it != catmap.end()) intents.push_back(it->second);
        }
        AgentDecision d;
        d.intent = "general_question"; d.goal = "answer_customer_question";
        d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
        if (!intents.empty()) {
            d.entities["answer_plan"] = intents;
            d.entities["multi_question"] = intents.size() > 1;
            std::vector<std::string> queries;
            for (const auto& i : intents) {
                auto cit = INTENT_CATEGORY.find(i);
                if (cit != INTENT_CATEGORY.end()) {
                    auto cq = CATEGORY_QUERIES.find(cit->second);
                    if (cq != CATEGORY_QUERIES.end() &&
                        std::find(queries.begin(), queries.end(), cq->second) == queries.end())
                        queries.push_back(cq->second);
                }
            }
            if (!queries.empty()) {
                if (queries.size() > 4) queries.resize(4);
                d.entities["kb_queries"] = queries;
            }
        }
        d.knowledge_required = d.entities.contains("kb_queries");
        d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
        return d;
    }

    int opt_pick = -2;  // -2 none, 0 first, -1 last
    if (FIRST_OPT_RE.search(text)) opt_pick = 0;
    else if (LAST_OPT_RE.search(text)) opt_pick = -1;
    if (opt_pick != -2) {
        auto topics = topic_intents_in_order(last_q);
        if (!topics.empty()) {
            size_t idx = opt_pick == 0 ? 0 : topics.size() - 1;
            auto pit = PRIORITY_INTENTS.find(topics[idx]);
            if (pit != PRIORITY_INTENTS.end())
                return topic_decision(pit->second.first, state, p);
        }
        return std::nullopt;
    }

    if (ANAPHORA_RE_LOCAL.search(text)) {
        std::string resolve_topic = topic;
        if (resolve_topic.empty() && !last_q.empty()) {
            auto hits = topic_intents_in_order(last_q);
            if (!hits.empty()) {
                auto pit = PRIORITY_INTENTS.find(hits[0]);
                if (pit != PRIORITY_INTENTS.end()) {
                    auto cit = INTENT_CATEGORY.find(pit->second.first);
                    if (cit != INTENT_CATEGORY.end())
                        resolve_topic = cit->second;
                }
            }
        }
        if (resolve_topic.empty()) {
            for (auto it = state.history.rbegin(); it != state.history.rend(); ++it)
                if (it->role == "assistant" && it->content.find('?') != std::string::npos) {
                    resolve_topic = state.last_topic;
                    break;
                }
        }
        const auto& catmap = category_intent_map();
        auto it = catmap.find(resolve_topic);
        if (it != catmap.end())
            return topic_decision(it->second, state, p);
        if (!resolve_topic.empty()) {
            auto cq = CATEGORY_QUERIES.find(resolve_topic);
            if (cq != CATEGORY_QUERIES.end()) {
                AgentDecision d;
                d.intent = "general_question"; d.goal = "answer_customer_question";
                d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
                d.entities = json::object();
                d.entities["kb_queries"] = json::array({cq->second});
                d.knowledge_required = true; d.sales_guidance_required = true;
                d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
                return d;
            }
        }
    }
    return std::nullopt;
}

std::vector<std::string> ReasoningEngine::stated_interests(const std::string& text) {
    std::vector<std::string> out;
    if (INTEREST_FAMILY_RE.search(text)) out.push_back("family");
    if (INTEREST_INVEST_RE.search(text)) out.push_back("investment");
    return out;
}

AgentDecision ReasoningEngine::topic_decision(const std::string& intent,
                                              const SessionState& state,
                                              const Perception& p) const {
    auto cit = INTENT_CATEGORY.find(intent);
    std::string cat = cit != INTENT_CATEGORY.end() ? cit->second : "";
    std::vector<std::string> queries;
    auto iq = INTENT_QUERIES.find(intent);
    if (iq != INTENT_QUERIES.end()) queries = iq->second;
    if (!cat.empty()) {
        auto cq = CATEGORY_QUERIES.find(cat);
        if (cq != CATEGORY_QUERIES.end() &&
            std::find(queries.begin(), queries.end(), cq->second) == queries.end())
            queries.push_back(cq->second);
    }
    AgentDecision d;
    d.intent = intent;
    d.goal = starts_with(intent, "ask_") ? "answer_customer_question"
                                         : "continue_sales_flow";
    d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
    if (!queries.empty()) {
        if (queries.size() > 4) queries.resize(4);
        d.entities["kb_queries"] = queries;
    }
    d.knowledge_required = starts_with(intent, "ask_");
    d.sales_guidance_required = true;
    d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
    return d;
}

std::optional<AgentDecision> ReasoningEngine::followup_decision(
    const Perception& p, const SessionState& state,
    const std::set<std::string>& covered) const {
    std::string kind = p.followup_kind;
    if (kind.empty()) {
        if (!state.last_topic.empty() &&
            (p.is_followup || word_count(p.text) <= 5))
            kind = "elaborate";
        else
            return std::nullopt;
    }

    if (kind == "new_query") {
        AgentDecision d;
        d.intent = "new_query"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
        d.knowledge_required = false; d.sales_guidance_required = false;
        d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
        d.entities = json::object();
        d.entities["followup"] = "new_query";
        d.confidence = 0.8; d.source = "rules";
        return d;
    }
    if (kind == "clarify") {
        AgentDecision d;
        d.intent = "clarification"; d.goal = "answer_customer_question";
        d.conversation_stage = state.stage.empty() ? "value_build" : state.stage;
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = p.has_history;
        d.entities = json::object();
        d.entities["followup"] = "clarify";
        d.confidence = 0.85; d.source = "rules";
        return d;
    }
    if (kind == "continue_cue") {
        if (state.last_topic == "location" && covered.count("location")) {
            if (state.last_intent != "continuation" &&
                (!covered.count("education") || !covered.count("healthcare"))) {
                AgentDecision d;
                d.intent = "continuation"; d.goal = "continue_sales_flow";
                d.conversation_stage = "value_build";
                d.knowledge_required = true; d.sales_guidance_required = true;
                d.response_strategy = "answer_question"; d.resume_sales_flow = true;
                d.entities = json::object();
                d.entities["followup"] = "location_progress";
                d.entities["kb_queries"] = json::array({
                    CATEGORY_QUERIES.at("education"),
                    CATEGORY_QUERIES.at("healthcare"),
                    CATEGORY_QUERIES.at("project_status")});
                d.confidence = 0.85; d.source = "rules";
                return d;
            }
            AgentDecision d;
            d.intent = "continuation"; d.goal = "continue_sales_flow";
            d.conversation_stage = "visit_cta";
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "offer_next_step"; d.resume_sales_flow = true;
            d.entities = json::object();
            d.entities["followup"] = "visit_cta_progress";
            d.confidence = 0.85; d.source = "rules";
            return d;
        }
        if (state.last_intent == "continuation") {
            AgentDecision d;
            d.intent = "continuation"; d.goal = "continue_sales_flow";
            d.conversation_stage = "visit_cta";
            d.knowledge_required = false; d.sales_guidance_required = true;
            d.response_strategy = "offer_next_step"; d.resume_sales_flow = true;
            d.entities = json::object();
            d.entities["followup"] = "visit_cta_progress";
            d.confidence = 0.85; d.source = "rules";
            return d;
        }
        auto queries = queries_for("continue", state, covered);
        AgentDecision d;
        d.intent = "continuation"; d.goal = "continue_sales_flow";
        d.conversation_stage = state.stage.empty() ? "value_build" : state.stage;
        d.knowledge_required = true; d.sales_guidance_required = true;
        d.response_strategy = "answer_question"; d.resume_sales_flow = true;
        d.entities = json::object();
        d.entities["kb_queries"] = queries;
        d.entities["followup"] = "continue";
        d.confidence = 0.85; d.source = "rules";
        return d;
    }
    if (kind == "next_step") {
        AgentDecision d;
        d.intent = "continuation"; d.goal = "continue_sales_flow";
        d.conversation_stage =
            (state.stage == "value_build" || state.stage == "presentation" ||
             state.stage == "visit_cta" || state.stage == "conversion" ||
             state.stage == "callback")
                ? "visit_cta"
                : (state.stage.empty() ? "discovery" : state.stage);
        d.knowledge_required = false; d.sales_guidance_required = true;
        d.response_strategy = "offer_next_step"; d.resume_sales_flow = p.has_history;
        d.entities = json::object();
        d.entities["followup"] = "next_step";
        d.confidence = 0.85; d.source = "rules";
        return d;
    }

    auto queries = queries_for(kind, state, covered);
    AgentDecision d;
    d.intent = "general_question"; d.goal = "answer_customer_question";
    d.conversation_stage = state.stage.empty() ? "discovery" : state.stage;
    d.knowledge_required = true; d.sales_guidance_required = false;
    d.response_strategy = "answer_question"; d.resume_sales_flow = true;
    d.entities = json::object();
    d.entities["kb_queries"] = queries;
    d.entities["followup"] = kind;
    d.confidence = 0.8; d.source = "rules";
    return d;
}

std::vector<std::string> ReasoningEngine::queries_for(
    const std::string& kind, const SessionState& state,
    const std::set<std::string>& covered) const {
    auto catq = [](const std::string& cat) -> std::string {
        auto it = CATEGORY_QUERIES.find(cat);
        return it != CATEGORY_QUERIES.end() ? it->second : "";
    };
    if (kind == "elaborate" || kind == "resume") {
        std::string cat = CATEGORY_QUERIES.count(state.last_topic)
                              ? state.last_topic : "overview";
        return {catq(cat)};
    }
    if (kind == "unique") {
        for (const char* c : {"configuration", "philosophy", "amenities", "overview"})
            if (!covered.count(c)) return {catq(c)};
        return {catq("configuration"), catq("philosophy")};
    }
    if (kind == "evaluate")
        return {catq("investment"), catq("philosophy")};
    if (kind == "advantages")
        return {catq("philosophy"), catq("location"), catq("amenities")};
    for (const auto& c : CATEGORY_ORDER)
        if (!covered.count(c)) return {catq(c)};
    return {catq("philosophy"), catq("investment")};
}

std::string ReasoningEngine::next_stage(const AgentDecision& decision,
                                        const std::string& current,
                                        const SessionState* state) {
    if (decision.intent == "permission_granted") {
        if (state && entities_get_int(state->entities, "_call_flow_total") != 0 &&
            entities_get_str(state->entities, "_call_flow_done").empty())
            return "opening";
        return "value_build";
    }
    if (decision.intent == "price_objection" || decision.intent == "hesitation" ||
        decision.intent == "location_objection" || decision.intent == "value_objection" ||
        decision.intent == "soft_rejection" || decision.intent == "trust_objection" ||
        decision.intent == "investment_objection" ||
        decision.intent == "comparison_objection")
        return "objection";
    if (decision.intent == "wants_callback") return "callback";
    if (decision.intent == "visit_interest" || decision.intent == "send_details" ||
        decision.intent == "ask_booking") {
        if (state && !entities_get_str(state->entities, "visit_when").empty())
            return "conversion";
        return "visit_cta";
    }
    if (decision.intent == "not_interested" || decision.intent == "goodbye")
        return "closed";
    if (decision.intent == "continuation")
        return !decision.conversation_stage.empty() ? decision.conversation_stage
               : (!current.empty() ? current : "value_build");
    if (decision.intent == "clarification")
        return !current.empty() ? current
               : (!decision.conversation_stage.empty() ? decision.conversation_stage
                  : "value_build");
    if (decision.intent == "ask_investment" || decision.intent == "ask_amenities" ||
        decision.intent == "ask_size")
        return "value_build";
    if (starts_with(decision.intent, "ask_") ||
        decision.intent == "general_question") {
        std::string nw;
        if (current == "opening" || current == "objection" || current.empty())
            nw = "discovery";
        else nw = current;
        if (state && nw == "discovery" &&
            !entities_get_str(state->entities, "purpose").empty())
            return "qualification";
        if (state && (nw == "discovery" || nw == "qualification") &&
            (entities_get_int(state->entities, "bhk") != 0 ||
             entities_get_double(state->entities, "budget_lakh") != 0.0 ||
             !entities_get_str(state->entities, "timeline").empty()))
            return "presentation";
        return nw;
    }
    return current.empty() ? "discovery" : current;
}

}  // namespace pk
