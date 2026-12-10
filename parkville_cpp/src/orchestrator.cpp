#include "orchestrator.h"

#include "util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <sstream>

namespace pk {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
double round1(double v) { return std::round(v * 10.0) / 10.0; }

// ---------- small json/entity helpers (Python dict semantics) ----------

// Pick first existing path among candidates; empty string if none.
std::string pick_path(std::initializer_list<const char*> candidates) {
    for (const char* c : candidates)
        if (file_exists(c)) return c;
    return candidates.size() ? *candidates.begin() : std::string();
}

std::string jstr(const json& j, const char* k, const std::string& dflt = "") {
    if (j.is_object() && j.contains(k)) {
        const auto& v = j[k];
        if (v.is_string()) return v.get<std::string>();
        if (v.is_number_integer() || v.is_number_unsigned())
            return std::to_string(v.get<long long>());
        if (v.is_number_float()) return std::to_string(v.get<double>());
        if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    }
    return dflt;
}
int jint(const json& j, const char* k, int dflt = 0) {
    if (j.is_object() && j.contains(k) && j[k].is_number())
        return j[k].get<int>();
    return dflt;
}
double jnum(const json& j, const char* k, double dflt = 0.0) {
    if (j.is_object() && j.contains(k) && j[k].is_number())
        return j[k].get<double>();
    return dflt;
}
bool jbool(const json& j, const char* k, bool dflt = false) {
    if (j.is_object() && j.contains(k) && j[k].is_boolean())
        return j[k].get<bool>();
    return dflt;
}
// Python truthiness for entity values.
bool jtruth(const json& j, const char* k) {
    if (!j.is_object() || !j.contains(k)) return false;
    const auto& v = j[k];
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0.0;
    if (v.is_string()) return !v.get<std::string>().empty();
    if (v.is_array()) return !v.empty();
    if (v.is_object()) return !v.empty();
    return true;
}
std::vector<std::string> jstrlist(const json& j, const char* k) {
    std::vector<std::string> out;
    if (j.is_object() && j.contains(k) && j[k].is_array())
        for (const auto& v : j[k])
            if (v.is_string()) out.push_back(v.get<std::string>());
    return out;
}
void jset(json& j, const char* k, const json& v) {
    if (!j.is_object()) j = json::object();
    j[k] = v;
}
void jdel(json& j, const char* k) {
    if (j.is_object()) j.erase(k);
}
void jmerge(json& dst, const json& src) {
    if (src.is_object())
        for (auto it = src.begin(); it != src.end(); ++it) dst[it.key()] = it.value();
}

// ---------- reply-language tables ----------

const std::map<std::string, std::string>& tr_table(
    const std::map<std::string, std::map<std::string, std::string>>& t,
    const std::string& kind) {
    static const std::map<std::string, std::string> empty;
    auto it = t.find(kind);
    return it == t.end() ? empty : it->second;
}
std::string tr(const std::map<std::string, std::string>& table,
               const std::string& lang) {
    auto it = table.find(lang);
    if (it != table.end()) return it->second;
    it = table.find("english");
    return it != table.end() ? it->second : "";
}
std::string norm_lang(const std::string& lang) {
    if (lang == "english" || lang == "hinglish" || lang == "hindi")
        return lang;
    return "english";
}

// {key} placeholder substitution (Python str.format subset).
std::string fmt(const std::string& tpl,
                const std::map<std::string, std::string>& vars) {
    std::string out = tpl;
    for (const auto& kv : vars) {
        std::string pat = "{" + kv.first + "}";
        size_t pos;
        while ((pos = out.find(pat)) != std::string::npos)
            out.replace(pos, pat.size(), kv.second);
    }
    return out;
}

// ---------- regexes ----------

const Regex CALLBACK_VAGUE_RE(
    "don'?t know|do not know|not sure|no idea|any\\s?time|"
    "whenever|whatever|you decide|your call|up to you|"
    "pata nahi|sure nahi|farak nahi|nahi pata|"
    "koi bhi|jo bhi|kabhi bhi|time nahi", true);
const Regex CALLBACK_TOPIC_RE(
    "price|kitna|kitne|cost|location|kahan|school|college|hospital"
    "|invest|visit|site|flat|bhk|carpet|amenit|return|yield|config"
    "|layout|possess|payment|loan|emi|worth|value|deposit|brokerage"
    "|document|agreement|facing|floor|tower|builder|project"
    "|parking|lift|gym|pool", true);
const Regex CALLBACK_BUSY_RE(
    "\\bbusy\\b|\\boccupied\\b|can'?t\\s+talk|cannot\\s+talk"
    "|not\\s+able\\s+to\\s+(?:talk|speak)|बिजी", true);

bool callback_stop_text(const std::string& message) {
    const std::string& m = message;
    return CALLBACK_BUSY_RE.search(m) || OPT_OUT_PERMANENT_RE.search(m) ||
           DECLINE_REJECTION_RE.search(m) || DECLINE_TEMPORARY_RE.search(m);
}

const Regex PLACEHOLDER_RE(
    "\\[(?:customer|client|user|name|customer name|client name|your name)"
    "[^\\]]*\\]", true);
const Regex MD_HEADING_RE("^\\s{0,3}#{1,6}\\s*|\\s#{1,6}\\s+", true);
const Regex MD_BOLD_RE("\\*\\*|__", false);
// ECMAScript regex has no lookahead; sentence_cut checks the char after
// each punctuation match instead (see below).
const std::regex SENTENCE_END_RE("[.!?]|\\n");
const std::regex Q_SENT_RE("[^.!?\\n]*\\?");
const std::regex NONWORD_RE("[^A-Za-z0-9_]+");
const Regex WHY_VISIT_RE(
    "\\b(why|kyu|kyun|benefit|fayda|faida)\\b", true);
const Regex TRAVEL_RE(
    "\\b(jaana|jana|ja\\s+raha|nikalna|travel|"
    "out\\s+of\\s+(?:town|station)|going\\s+out)\\b", true);
const Regex VISIT_WORD_RE(
    "\\b(visit|site|tour|meeting|appointment|dekhein|aane)\\b", true);
const Regex PHONE_PARTIAL_RE(
    "(?:phone|number|mobile|contact)\\D{0,20}\\d{3,9}([^0-9]|$)", true);

int sentence_cut(const std::string& text) {
    int cut = 0;
    for (std::sregex_iterator it(std::cbegin(text), std::cend(text), SENTENCE_END_RE),
         end; it != end; ++it) {
        std::string tok = it->str();
        size_t pos = it->position();
        if (tok == "\n") {
            cut = (int)pos + 1;
            continue;
        }
        // punctuation counts only when followed by whitespace
        size_t next = pos + tok.size();
        if (next < text.size() &&
            (text[next] == ' ' || text[next] == '\t' ||
             text[next] == '\n' || text[next] == '\r' ||
             text[next] == '\f' || text[next] == '\v'))
            cut = (int)pos + 1;
    }
    return cut;
}

std::string norm_echo(const std::string& text) {
    std::string low = to_lower(text);
    std::string out;
    for (char c : low) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
            (unsigned char)c >= 0x80)
            out += c;
        else
            out += ' ';
    }
    return trim(out);
}

std::string strip_customer_echo(const std::string& answer,
                                const std::string& message) {
    std::string msg = norm_echo(message);
    if (msg.size() < 12) return answer;
    std::vector<std::string> parts;
    {
        // split after sentence-ending punctuation
        std::string cur;
        for (size_t i = 0; i < answer.size(); ++i) {
            cur += answer[i];
            char c = answer[i];
            if ((c == '.' || c == '!' || c == '?' ||
                 (unsigned char)c == 0xA4 || (unsigned char)c == 0xBE) &&
                i + 1 < answer.size() &&
                (answer[i + 1] == ' ' || answer[i + 1] == '\n' ||
                 answer[i + 1] == '\t')) {
                // keep whitespace with next part
            }
        }
        // simpler: regex split on punctuation+space
        std::regex split_re("[.!?।]\\s+");
        std::sregex_token_iterator it(answer.begin(), answer.end(),
                                      split_re, -1), end;
        for (; it != end; ++it) parts.push_back(it->str());
    }
    if (parts.size() < 2) return answer;
    std::string first = norm_echo(parts[0]);
    if (first.size() < 8) return answer;
    if (first == msg || starts_with(first, msg) || starts_with(msg, first)) {
        std::string rest;
        for (size_t i = 1; i < parts.size(); ++i) {
            if (i > 1) rest += ' ';
            rest += parts[i];
        }
        rest = trim(rest);
        return rest.empty() ? answer : rest;
    }
    return answer;
}

std::string clean_fragment(const std::string& text) {
    std::string out = PLACEHOLDER_RE.sub("", text);
    out = MD_HEADING_RE.sub("", out);
    out = MD_BOLD_RE.sub("", out);
    out = std::regex_replace(out, std::regex("\\s+([,.!?;:])"), "$1");
    out = std::regex_replace(out, std::regex("([,;:])\\s*([,.!?;:])"), "$2");
    return out;
}

std::string norm_question_key(const std::string& q) {
    std::string low = to_lower(q);
    std::string collapsed =
        std::regex_replace(low, NONWORD_RE, " ");
    return trim(collapsed);
}

// ---------- topic/fallback tables ----------

const std::map<std::string, std::string> TOPIC_TERMS = {
    {"location", "location Oragadam address where connectivity corridor"},
    {"pricing", "price cost rate"},
    {"amenities", "amenities facilities clubhouse gym pool sports garden"},
    {"education", "school education curriculum cbse"},
    {"healthcare", "hospital clinic medical"},
    {"booking", "book visit site tour appointment"},
    {"investment", "investment roi rental yield"},
    {"configuration", "2 bhk smartfit size layout"},
    {"overview", "parkville project about"},
    {"philosophy", "minmax philosophy design"},
    {"project_status", "phase possession construction status rera"},
    {"compliance", "vastu compliant"},
    {"family", "school hospital education healthcare family"},
};

const std::set<std::string> SALES_INTENTS = {
    "price_objection", "value_objection", "location_objection",
    "hesitation", "send_details", "busy",
    "wants_callback", "not_interested", "visit_interest", "ask_booking",
    "soft_rejection", "trust_objection", "investment_objection",
    "comparison_objection", "homeowner",
};
const std::set<std::string> OBJECTION_INTENTS = {
    "price_objection", "value_objection", "hesitation",
    "location_objection", "soft_rejection", "trust_objection",
    "investment_objection", "comparison_objection", "homeowner",
};

const std::map<std::string, std::string>
GREETING_STAGE_REPLY = {
    {"english", "Welcome back! Want to pick up where we left off, or is there something specific about Parkville you'd like to know?"},
    {"hinglish", "Welcome back! Chaliye jahan tak pahunche the wahan se continue karein, ya Parkville ke baare mein kuch specific poochna hai?"},
    {"hindi", "वापसी पर स्वागत है! चलिए जहाँ तक पहुँचे थे वहीं से आगे बढ़ें, या Parkville के बारे में कुछ विशेष जानना है?"},
};
const std::map<std::string, std::string>
RESUME_GREETING = {
    {"english", "Welcome back! Shall we continue with Parkville, or would you like to know something specific?"},
    {"hinglish", "Welcome back! Kya hum Parkville par aage baat karein, ya kuch specific jaanna hai?"},
    {"hindi", "वापसी पर स्वागत है! क्या हम Parkville पर आगे बात करें, या कुछ विशेष जानना है?"},
};
const std::map<std::string, std::string>
BUSY_REPLY = {
    {"english", "No problem! I'll try reaching you again at a more convenient time."},
    {"hinglish", "Koi baat nahi! Main aapko kisi aur convenient time par dubara call karne ki koshish karungi."},
    {"hindi", "कोई बात नहीं! मैं आपको किसी और सुविधाजनक समय पर दोबारा कॉल करने की कोशिश करूँगी।"},
};
const std::map<std::string, std::string>
NOT_INTERESTED_REPLY = {
    {"english", "Thank you for letting me know. All the best, and feel free to reach out anytime if you'd like to know more about Parkville."},
    {"hinglish", "Thank you batane ke liye. All the best! Agar kabhi Parkville ke baare mein jaanna ho to message kar dena."},
    {"hindi", "बताने के लिए धन्यवाद। शुभकामनाएँ! अगर कभी Parkville के बारे में जानना हो तो संदेश कर दें।"},
};
const std::map<std::string, std::string>
NOT_HOMEOWNER_REPLY = {
    {"english", "No problem at all! Are you involved in the property decision, or is there someone else I should speak with about it?"},
    {"hinglish", "Koi baat nahi! Kya aap property ke decision mein involved hain, ya iske baare mein kisi aur se baat karni chahiye?"},
    {"hindi", "कोई बात नहीं! क्या आप property के decision में शामिल हैं, या इसके बारे में किसी और से बात करनी चाहिए?"},
};
const std::string CALL_OPENING_GUIDANCE =
    "This is the opening of a phone-style sales call and you speak "
    "first; there is no customer message yet. In 1-3 short, natural, "
    "spoken sentences: introduce yourself by name as the Parkville "
    "sales consultant calling from Hiranandani Parks, Oragadam, and "
    "politely ask whether you are speaking with the homeowner. Ask "
    "nothing else yet.";
const std::map<std::string, std::string>
FALLBACK_TOPIC_REPLY = {
    {"english", "On {topic}, I can share what is verified - for anything more specific our team confirms the exact detail for you. What aspect of {topic} would you like to know?"},
    {"hinglish", "{topic} ke baare mein main verified details share kar sakti hoon - jo specific ho, uski exact detail hamari team confirm karti hai. Aapko {topic} ka kaunsa aspect jaanna hai?"},
    {"hindi", "{topic} के बारे में मैं सत्यापित जानकारी साझा कर सकती हूँ - जो भी विशिष्ट हो, उसकी सटीक जानकारी हमारी टीम पुष्टि करती है। आप {topic} का कौन सा पहलू जानना चाहेंगे?"},
};
const std::map<std::string, std::string>
AMBIGUOUS_REPLY = {
    {"english", "Sorry, I didn't quite catch that - could you say it another way? Or would you like me to continue with {topic}?"},
    {"hinglish", "Sorry, ye samajh nahi aaya - ek baar phir se bata sakte hain? Ya main {topic} par aage baat karun?"},
    {"hindi", "माफ़ कीजिए, समझ नहीं आया - क्या आप एक बार फिर से बता सकते हैं? या मैं {topic} पर आगे बात करूँ?"},
};
const std::map<std::string, std::string>
ACK_REPLY = {
    {"english", "Sure -"},
    {"hinglish", "Theek hai -"},
    {"hindi", "ज़रूर -"},
};
const std::map<std::string, std::string>
LOCALIZED_THANKS = {
    {"hinglish", "Aapka swagat hai! Agar Parkville ke baare mein aur koi sawaal ho to bata dena."},
    {"hindi", "आपका स्वागत है! अगर Parkville के बारे में और कोई सवाल हो तो बताइए।"},
};
const std::map<std::string, std::string>
LOCALIZED_GREETING = {
    {"hinglish", "Hello! Main Parkville, Hiranandani Parks Oragadam se baat kar rahi hoon. Kya main aapki madad kar sakti hoon?"},
    {"hindi", "नमस्ते! मैं Parkville, हिरानंदानी पार्क्स ओरागडम से बात कर रही हूँ। क्या मैं आपकी मदद कर सकती हूँ?"},
};
const std::map<std::string, std::string>
GOODBYE_VISIT_REPLY = {
    {"english", "Thank you! I've noted your site-visit request for {when}. The team will confirm the slot with you - it is not blocked yet. Feel free to reach out anytime."},
    {"hinglish", "Thank you! Maine aapki {when} wali site visit request note kar li hai. Team slot confirm karegi - abhi block nahi hua. Kabhi bhi message kar dena."},
    {"hindi", "धन्यवाद! मैंने आपकी {when} वाली साइट विज़िट request नोट कर ली है। टीम slot confirm करेगी - अभी block नहीं हुआ। कभी भी संदेश कर दें।"},
};
const std::map<std::string, std::string>
GOODBYE_PENDING_REPLY = {
    {"english", "Thank you! Your site-visit interest is noted - the team will confirm the slot with you. Have a great day!"},
    {"hinglish", "Thank you! Aapki site visit ki interest note kar li hai - team slot confirm karegi. Have a great day!"},
    {"hindi", "धन्यवाद! आपकी साइट विज़िट में रुचि नोट कर ली है - टीम slot confirm करेगी। Have a great day!"},
};
const std::map<std::string, std::string>
CALLBACK_GOODBYE = {
    {"english", "{greet} I'll arrange the callback for {when} - the team will confirm the exact slot. Thank you for your time. Have a lovely day. Goodbye!"},
    {"hinglish", "{greet} Main {when} ke liye callback arrange kar dungi - team exact slot confirm karegi. Aapka time dene ke liye thank you. Have a lovely day. Goodbye!"},
    {"hindi", "{greet} मैं {when} के लिए callback arrange करूँगी - टीम exact slot confirm करेगी। आपके समय के लिए धन्यवाद। Have a lovely day. Goodbye!"},
};
const std::map<std::string, std::string>
LOCALIZED_FALLBACK = {
    {"hinglish", "Maaf kijiye, is bare mein main verified details hi share kar sakti hoon - jo specific ho, team confirm karti hai. Kya main aapko Parkville ke baare mein bata sakti hoon?"},
    {"hindi", "माफ़ कीजिए, इस बारे में मैं सत्यापित जानकारी ही साझा कर सकती हूँ - जो विशिष्ट हो, टीम पुष्टि करती है। क्या मैं आपको Parkville के बारे में बता सकती हूँ?"},
};

const std::map<std::string, std::map<std::string, std::string>>
INSTANT_ACK_BY_INTENT = {
    {"ask_price", {{"english", "Sure, let me share the pricing details - "}, {"hinglish", "Ji bilkul, price ki details bataati hoon - "}, {"hindi", "जी बिल्कुल, कीमत की जानकारी बताती हूँ - "}}},
    {"price_objection", {{"english", "I understand your concern on the budget - "}, {"hinglish", "Ji, budget ka concern bilkul samajhti hoon - "}, {"hindi", "जी, बजट की बात मैं बिल्कुल समझती हूँ - "}}},
    {"ask_location", {{"english", "Sure, here are the location details - "}, {"hinglish", "Ji haan, location ke baare mein bataati hoon - "}, {"hindi", "जी हाँ, लोकेशन के बारे में बताती हूँ - "}}},
    {"ask_amenities", {{"english", "Sure, let me share the amenities - "}, {"hinglish", "Ji bilkul, amenities ke baare mein bataati hoon - "}, {"hindi", "जी बिल्कुल, सुविधाओं के बारे में बताती हूँ - "}}},
    {"ask_schools", {{"english", "Sure, here are the school details - "}, {"hinglish", "Ji haan, schools ke baare mein bataati hoon - "}, {"hindi", "जी हाँ, स्कूलों के बारे में बताती हूँ - "}}},
    {"ask_hospital", {{"english", "Sure, let me share the hospital details - "}, {"hinglish", "Ji haan, hospital ke baare mein bataati hoon - "}, {"hindi", "जी हाँ, अस्पताल के बारे में बताती हूँ - "}}},
    {"ask_family", {{"english", "Sure, let me share how it fits a family - "}, {"hinglish", "Ji bilkul, family ke hisaab se bataati hoon - "}, {"hindi", "जी बिल्कुल, परिवार के हिसाब से बताती हूँ - "}}},
    {"ask_booking", {{"english", "Certainly, let me share how visits work - "}, {"hinglish", "Ji zaroor, site visit ki process bataati hoon - "}, {"hindi", "जी ज़रूर, साइट विज़िट की प्रक्रिया बताती हूँ - "}}},
    {"visit_interest", {{"english", "Glad to hear that - "}, {"hinglish", "Bahut accha, ji zaroor - "}, {"hindi", "बहुत अच्छा, जी ज़रूर - "}}},
    {"wants_callback", {{"english", "Certainly - "}, {"hinglish", "Ji zaroor - "}, {"hindi", "जी ज़रूर - "}}},
    {"hesitation", {{"english", "I completely understand - "}, {"hinglish", "Main bilkul samajhti hoon - "}, {"hindi", "मैं बिल्कुल समझती हूँ - "}}},
    {"soft_rejection", {{"english", "I understand - "}, {"hinglish", "Main samajhti hoon - "}, {"hindi", "मैं समझती हूँ - "}}},
    {"trust_objection", {{"english", "That's a fair point - "}, {"hinglish", "Yeh baat sahi hai - "}, {"hindi", "यह बात सही है - "}}},
    {"investment_objection", {{"english", "That's a reasonable concern - "}, {"hinglish", "Yeh concern bilkul sahi hai - "}, {"hindi", "यह चिंता बिल्कुल सही है - "}}},
    {"comparison_objection", {{"english", "That's smart to compare - "}, {"hinglish", "Compare karna smart hai - "}, {"hindi", "तुलना करना समझदारी है - "}}},
};
const std::map<std::string, std::string>
INSTANT_ACK_DEFAULT = {
    {"english", "Sure, let me share that - "},
    {"hinglish", "Ji bilkul, bataati hoon - "},
    {"hindi", "जी बिल्कुल, बताती हूँ - "},
};

const std::map<std::string, std::string> TOPIC_LABELS = {
    {"location", "the location and connectivity"},
    {"pricing", "pricing"},
    {"amenities", "the amenities"},
    {"education", "the schools"},
    {"healthcare", "the hospital and medical facilities"},
    {"booking", "the site visit"},
    {"investment", "the investment aspect"},
    {"configuration", "the apartment layout"},
    {"overview", "the project"},
    {"philosophy", "the design philosophy"},
    {"project_status", "the project status"},
    {"compliance", "the compliance details"},
    {"family", "the family aspects"},
};

}  // namespace

json gen_timings_json(const GenTimings& g) {
    json out = g.ctx.is_object() ? g.ctx : json::object();
    out["prompt_ms"] = g.prompt_ms;
    out["llm_ttft_ms"] = g.ttft_ms >= 0 ? json(g.ttft_ms) : json();
    out["llm_gen_ms"] = g.gen_ms;
    out["context_overflow_retries"] = g.overflow_retries;
    return out;
}

// ---------------- AgentReply ----------------

json AgentReply::to_json() const {
    return json{
        {"answer", answer},           {"session_id", session_id},
        {"intent", intent},           {"stage", stage},
        {"decision", decision},       {"engine", engine},
        {"latency_ms", latency_ms},   {"timings", timings},
        {"interests", interests},     {"lead", lead},
        {"streamed_text", streamed_text},
    };
}

// ---------------- LlmIntentClassifier ----------------

const char* const LLM_CLASSIFIER_PROMPT =
    "You classify a customer message for a property sales agent. "
    "Interpret the message in the given conversation context: a "
    "short reply usually answers the agent's last question or "
    "accepts its last offer (e.g. assent after 'Is this a good "
    "time to talk?' means permission_granted; 'ker dijiye' after "
    "a site-visit offer means visit_interest). Reply with ONLY a "
    "JSON object: {\"intent\": one of ";

LlmIntentClassifier::LlmIntentClassifier(LlamaServerClient* client,
                                         int max_tokens)
    : client_(client), max_tokens_(max_tokens) {}

std::optional<AgentDecision> LlmIntentClassifier::classify(
    const std::string& text, const std::string& context) {
    std::string prompt = std::string(LLM_CLASSIFIER_PROMPT);
    // intent names list (sorted like Python's sorted(_INTENT_NAMES))
    static const std::vector<std::string> names = {
        "acknowledgement", "ask_amenities", "ask_booking", "ask_family",
        "ask_hospital", "ask_investment", "ask_location", "ask_minmax",
        "ask_price", "ask_project_status", "ask_schools", "ask_size",
        "ask_vastu", "busy", "general_question", "goodbye", "greeting",
        "hesitation", "homeowner", "investment_objection", "new_query",
        "not_interested", "permission_granted", "price_objection",
        "send_details", "soft_rejection", "thanks", "trust_objection",
        "unknown", "visit_interest", "wants_callback",
        "comparison_objection",
    };
    prompt += join(names, ", ");
    prompt += ", \"goal\": \"answer_customer_question|handle_objection|"
              "continue_sales_flow|close_conversation|acknowledge_and_defer\", "
              "\"knowledge_required\": true|false, \"sales_guidance_required\": "
              "true|false, \"confidence\": 0..1}. Message: " + text;
    if (!context.empty()) prompt += "\nConversation context: " + context;
    std::string raw;
    try {
        raw = client_->chat(
            {{"user", prompt}}, 0.0, max_tokens_, 1.0);
    } catch (...) {
        return std::nullopt;
    }
    // extract {...} (DOTALL)
    std::smatch m;
    static const std::regex brace_re("\\{.*\\}",
        std::regex_constants::ECMAScript);
    std::string s = raw;
    std::smatch mm;
    if (!std::regex_search(s, mm, brace_re)) return std::nullopt;
    json data;
    try { data = json::parse(mm.str()); }
    catch (...) { return std::nullopt; }
    AgentDecision decision;
    try { decision = decision_from_mapping(data); }
    catch (...) { return std::nullopt; }
    if (decision.source != "llm" || decision.intent == "unknown" ||
        decision.confidence < 0.4)
        return std::nullopt;
    return decision;
}

// ---------------- ParkvilleAgent ----------------

ParkvilleAgent::ParkvilleAgent(
    AgentConfig cfg,
    std::unique_ptr<KnowledgeEngine> knowledge_,
    std::unique_ptr<MemoryEngine> memory_,
    std::unique_ptr<SalesEngine> sales_,
    std::unique_ptr<ResponseGenerator> generator_,
    DecisionClassifier* classifier_,
    std::unique_ptr<LeadStore> lead_store,
    BookingHandler booking_handler_,
    std::function<LocalDate()> now_fn)
    : config(std::move(cfg)),
      knowledge(std::move(knowledge_)),
      memory(std::move(memory_)),
      sales(std::move(sales_)),
      generator(std::move(generator_)),
      booking_handler(std::move(booking_handler_)),
      now_fn_(std::move(now_fn)) {
    if (!knowledge)
        knowledge = std::make_unique<KnowledgeEngine>(
            config.faqs_path.empty()
                ? pick_path({"parkville/knowledge_base/kb.json",
                             "knowledge_base/kb.json",
                             "parkville/knowledge_base/faqs.json"})
                : config.faqs_path,
            config.top_k, config.min_score);
    if (!memory) memory = std::make_unique<MemoryEngine>();
    if (!sales)
        sales = std::make_unique<SalesEngine>(
            config.sales_script_path.empty()
                ? pick_path({"parkville/config/sales_script.json",
                             "config/sales_script.json"})
                : config.sales_script_path);
    if (!generator) {
        ParkvilleConfig pc;
        pc.server_url = config.server_url;
        pc.temperature = config.temperature;
        pc.max_tokens = config.max_tokens;
        pc.repeat_penalty = config.repeat_penalty;
        pc.timeout_seconds = config.timeout_seconds;
        generator = std::make_unique<ResponseGenerator>(
            nullptr, pc,
            config.agent_prompt_path.empty()
                ? pick_path({"parkville/config/agent_prompt.txt",
                             "config/agent_prompt.txt"})
                : config.agent_prompt_path,
            config.unavailable_message);
    }
    if (classifier_ == nullptr && config.use_llm_classifier) {
        owned_classifier_ = std::make_unique<LlmIntentClassifier>(
            generator->client.get());
        classifier = owned_classifier_.get();
    } else {
        classifier = classifier_;
    }
    perception = std::make_unique<PerceptionEngine>(*sales);
    reasoning = std::make_unique<ReasoningEngine>(*sales, classifier);
    personalization = std::make_unique<PersonalizationEngine>();
    evaluation = std::make_unique<EvaluationEngine>();
    followups = std::make_unique<FollowUpPlanner>();
    leads = std::move(lead_store);
    if (!leads) leads = std::make_unique<LeadStore>();
    token_budget_ = build_token_budget();
    opening_pitches_ = load_opening_pitches(
        config.opening_pitch_path.empty()
            ? pick_path({"parkville/config/opening_pitch.json",
                         "config/opening_pitch.json"})
            : config.opening_pitch_path);
}

json ParkvilleAgent::load_opening_pitches(const std::string& path) const {
    if (path.empty()) return json::object();
    try {
        json data = json::parse(read_file(path));
        return json{
            {"pitches", data.value("pitches", json::object())},
            {"intro", data.value("introduction", json::object())},
            {"beats", data.value("beats", json::object())},
            {"agent_name", data.value("agent_name", "")},
            {"audio", data.value("audio_assets", json::object())},
            {"default", data.value("default_language", "en")},
        };
    } catch (...) {
        return json::object();
    }
}

std::unique_ptr<TokenBudget> ParkvilleAgent::build_token_budget() {
    token_counter_ = std::make_unique<AutoTokenCounter>(
        [this](const std::string& text) {
            return generator->client->count_tokens(text);
        },
        config.tokenizer_ratio);
    int ctx = config.llm_context_size;
    if (!ctx) ctx = generator->client->context_size();
    if (!ctx) ctx = 4096;
    int reserve = config.output_reserve
                      ? config.output_reserve
                      : config.max_tokens + 32;
    return std::make_unique<TokenBudget>(
        token_counter_.get(), ctx, reserve, config.context_safety_margin);
}

std::string ParkvilleAgent::pitch_lang(const std::string& language) {
    std::string l = to_lower(language);
    if (l == "english") return "en";
    if (l == "hindi") return "hi";
    return language;
}

std::vector<json> ParkvilleAgent::intro_variants(const json& entry) {
    std::vector<json> out;
    if (entry.is_string()) {
        if (!entry.get<std::string>().empty())
            out.push_back({{"id", ""}, {"angle", ""},
                           {"text", entry.get<std::string>()}});
        return out;
    }
    if (!entry.is_array()) return out;
    for (const auto& v : entry) {
        if (v.is_string()) {
            if (!v.get<std::string>().empty())
                out.push_back({{"id", ""}, {"angle", ""},
                               {"text", v.get<std::string>()}});
        } else if (v.is_object() && v.contains("text") &&
                   v["text"].is_string()) {
            std::string vid = jstr(v, "id");
            out.push_back({{"id", vid},
                           {"angle", jstr(v, "angle", vid)},
                           {"text", v["text"].get<std::string>()}});
        }
    }
    return out;
}

std::string ParkvilleAgent::opening_pitch(
    const std::string& language, const std::string& customer_name) const {
    if (opening_pitches_.empty() || !opening_pitches_.is_object() ||
        opening_pitches_.empty())
        return "";
    std::string lang = pitch_lang(
        !language.empty() ? language
                          : (config.opening_language.empty()
                                 ? jstr(opening_pitches_, "default", "en")
                                 : config.opening_language));
    const json& pitches = opening_pitches_["pitches"];
    std::string dflt = jstr(opening_pitches_, "default", "en");
    std::string text;
    if (pitches.is_object()) {
        if (pitches.contains(lang) && pitches[lang].is_string())
            text = pitches[lang].get<std::string>();
        else if (pitches.contains(dflt) && pitches[dflt].is_string())
            text = pitches[dflt].get<std::string>();
    }
    if (text.find("{name}") != std::string::npos) {
        std::string nm = trim(customer_name);
        replace_all(text, "{name}", nm.empty() ? "the homeowner" : nm);
    }
    std::string agent_name = jstr(opening_pitches_, "agent_name");
    if (text.find("{agent}") != std::string::npos)
        replace_all(text, "{agent}",
                    agent_name.empty() ? "the sales team" : agent_name);
    return text;
}

std::vector<std::string> ParkvilleAgent::call_beat_ids() const {
    std::vector<std::string> ids;
    const json& beats = opening_pitches_["beats"];
    if (beats.is_object())
        for (auto it = beats.begin(); it != beats.end(); ++it)
            if (it.value().is_object()) ids.push_back(it.key());
    return ids;
}

std::string ParkvilleAgent::call_beat(const std::string& language,
                                      SessionState& state) {
    if (opening_pitches_.empty() || !opening_pitches_.is_object())
        return "";
    const json& beats = opening_pitches_["beats"];
    std::vector<std::string> ids = call_beat_ids();
    if (ids.empty() || !beats.is_object()) return "";
    int step = entities_get_int(state.entities, "_call_step", 0);
    if (step >= (int)ids.size()) {
        jset(state.entities, "_call_flow_done", true);
        return "";
    }
    const json& beat = beats[ids[step]];
    std::string dflt = jstr(opening_pitches_, "default", "en");
    std::string lang = pitch_lang(language.empty() ? dflt : language);
    std::string text;
    if (beat.is_object()) {
        if (beat.contains(lang) && beat[lang].is_string())
            text = beat[lang].get<std::string>();
        else if (beat.contains(dflt) && beat[dflt].is_string())
            text = beat[dflt].get<std::string>();
    }
    text = trim(text);
    jset(state.entities, "_call_step", step + 1);
    if (step + 1 >= (int)ids.size())
        jset(state.entities, "_call_flow_done", true);
    return text;
}

std::string ParkvilleAgent::intro_pitch(const std::string& language,
                                        SessionState* state) {
    if (opening_pitches_.empty() || !opening_pitches_.is_object())
        return "";
    std::string dflt = jstr(opening_pitches_, "default", "en");
    std::string lang = pitch_lang(language.empty() ? dflt : language);
    const json& intro = opening_pitches_["intro"];
    if (!intro.is_object()) return "";

    auto variants_for = [&](const std::string& l) {
        return intro_variants(intro.contains(l) ? intro[l] : json());
    };
    std::vector<json> variants = variants_for(lang);
    if (variants.empty()) variants = variants_for(dflt);
    if (variants.empty()) return "";

    std::string angle;
    if (state) angle = trim(jstr(state->entities, "_intro_angle"));
    if (!angle.empty()) {
        const std::vector<json>* pools[2] = {&variants, nullptr};
        for (const std::vector<json>* pool : pools) {
            if (!pool) {
                std::vector<json> dv = variants_for(dflt);
                for (const auto& v : dv) {
                    if (angle == jstr(v, "angle") || angle == jstr(v, "id"))
                        return jstr(v, "text");
                }
                continue;
            }
            for (const auto& v : *pool) {
                if (angle == jstr(v, "angle") || angle == jstr(v, "id"))
                    return jstr(v, "text");
            }
        }
        return jstr(variants[0], "text");
    }
    static std::mt19937 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, variants.size() - 1);
    const json& chosen = variants[dist(rng)];
    if (state) {
        std::string key = jstr(chosen, "angle");
        if (key.empty()) key = jstr(chosen, "id");
        if (!key.empty()) jset(state->entities, "_intro_angle", key);
    }
    return jstr(chosen, "text");
}

std::string ParkvilleAgent::opening_audio(
    const std::string& language) const {
    if (opening_pitches_.empty() || !opening_pitches_.is_object())
        return "";
    std::string lang = language.empty() ? config.opening_language : language;
    const json& audio = opening_pitches_["audio"];
    if (audio.is_object() && audio.contains(lang) &&
        audio[lang].is_string())
        return audio[lang].get<std::string>();
    return "";
}

json ParkvilleAgent::metrics() const {
    json knowledge_stats = json::object();
    if (knowledge) knowledge_stats = knowledge->cache_stats();
    json session_stats = json::object();
    if (memory) session_stats = memory->session_cache_stats();
    return json{
        {"opening_cache_hits", opening_cache_hits_},
        {"knowledge", knowledge_stats},
        {"session_cache", session_stats},
    };
}

// ---------------- retrieval ----------------

std::set<std::string> ParkvilleAgent::covered_categories(
    const SessionState& state) {
    std::set<std::string> covered;
    for (const auto& entry_id : state.shared_topics) {
        std::string cat = knowledge->category_of(entry_id);
        if (!cat.empty()) covered.insert(cat);
    }
    if (CATEGORY_QUERIES.count(state.last_topic))
        covered.insert(state.last_topic);
    return covered;
}

std::pair<KnowledgeResponse, bool> ParkvilleAgent::retrieve(
    const std::string& message, const SessionState& state,
    const AgentDecision& decision, bool direct) {
    std::set<std::string> exclude;
    if (!direct)
        exclude.insert(state.shared_topics.begin(), state.shared_topics.end());
    json queries_j = decision.entities.value("kb_queries", json::array());
    std::vector<std::string> queries;
    if (queries_j.is_array())
        for (const auto& q : queries_j)
            if (q.is_string()) queries.push_back(q.get<std::string>());
    if (!queries.empty()) {
    if (queries.size() == 1) {
        KnowledgeResponse kr = knowledge->retrieve(
            queries.front(), "",
            config.top_k + (int)exclude.size(), exclude
        );

        if (kr.results.empty() && !exclude.empty()) {
            kr = knowledge->retrieve(
                queries.front(), "", config.top_k, {}
            );
        }

        return {kr, false};
    }

    return {retrieve_many(queries, exclude), false};
}
    std::string context_terms;
    int words = 0;
    {
        std::istringstream iss(message);
        std::string w;
        while (iss >> w) words++;
    }
    bool short_followup = words <= 4;
    if (!state.last_topic.empty() &&
        (MemoryEngine::is_anaphoric(message) || short_followup)) {
        auto it = TOPIC_TERMS.find(state.last_topic);
        context_terms = it != TOPIC_TERMS.end() ? it->second : state.last_topic;
    }
    KnowledgeResponse kr = knowledge->retrieve(
        message, context_terms, config.top_k + (int)exclude.size(), exclude);
    if (kr.results.empty() && !exclude.empty())
        kr = knowledge->retrieve(message, context_terms, config.top_k, {});
    bool speculative =
        decision.intent == "general_question" || decision.intent == "unknown";
    return {kr, speculative};
}

KnowledgeResponse ParkvilleAgent::retrieve_many(
    const std::vector<std::string>& queries,
    const std::set<std::string>& exclude_ids) {
    std::map<std::string, KnowledgeResult> merged;
    std::vector<std::string> order;
    std::set<std::string> conflicts;
    for (const auto& q : queries) {
        KnowledgeResponse kr = knowledge->retrieve(
            q, "", config.top_k + (int)exclude_ids.size(), exclude_ids);
        for (const auto& c : kr.conflicts) conflicts.insert(c);
        for (const auto& r : kr.results) {
            std::string key = !r.entry_id.empty() ? r.entry_id : r.question;
            if (!merged.count(key)) {
                merged[key] = r;
                order.push_back(key);
            }
        }
    }
    std::vector<KnowledgeResult> results;
    for (const auto& k : order) results.push_back(merged[k]);
    if ((int)results.size() > config.top_k)
        results.resize(config.top_k);
    if (results.empty() && !exclude_ids.empty())
        return retrieve_many(queries, {});
    KnowledgeResponse out;
    out.results = results;
    out.conflicts.assign(conflicts.begin(), conflicts.end());
    out.low_confidence = results.empty();
    return out;
}

// ---------------- simulated call ----------------

AgentReply ParkvilleAgent::start_call(const std::string& session_id_in,
                                      const std::string& language) {
    json timings = json::object();
    auto t0 = Clock::now();
    std::string session_id = session_id_in;
    if (session_id.empty()) session_id = new_session_id();
    auto t = Clock::now();
    SessionState& state = memory->load(session_id);
    timings["memory_ms"] = round1(ms_since(t));

    // a session that already has conversation must never get a second
    // opening pitch
    std::string last;
    for (auto it = state.history.rbegin(); it != state.history.rend(); ++it) {
        if (it->role == "assistant" && !trim(it->content).empty()) {
            last = it->content;
            break;
        }
    }
    if (!last.empty()) {
        timings["total_ms"] = round1(ms_since(t0));
        AgentReply r;
        r.answer = last;
        r.session_id = session_id;
        r.intent = "call_resume";
        r.stage = state.stage;
        r.engine = "resume";
        r.latency_ms = jnum(timings, "total_ms");
        r.timings = timings;
        return r;
    }

    std::string opening = opening_pitch(
        language, jstr(state.entities, "lead_name"));
    std::string engine;
    if (!opening.empty()) {
        opening_cache_hits_++;
        timings["opening"] = "cache_hit";
        engine = "opening_cache";
    } else {
        std::vector<json> history =
            memory->prompt_history(state, config.history_window);
        std::string memory_summary = memory->memory_summary(state);
        t = Clock::now();
        std::string opening_guidance = CALL_OPENING_GUIDANCE;
        for (const char* key : {"opening", "permission_handling"}) {
            std::string stage_text = sales->stage_guidance(key);
            if (!stage_text.empty())
                opening_guidance +=
                    std::string("\nScript stage (") + key + "): " +
                    stage_text;
        }
        GenResult gr = generator->generate_tracked(
            "(call connected)", "", opening_guidance, memory_summary,
            history, "", token_budget_.get());
        jmerge(timings, gen_timings_json(gr.timings));
        timings["llm_total_ms"] = round1(ms_since(t));
        opening = gr.text;
        engine = "llm";
    }

    jset(state.entities, "_call_session", true);
    jset(state.entities, "_call_flow_total",
         (int)call_beat_ids().size());
    state = memory->record_agent_turn(state, opening);
    timings["total_ms"] = round1(ms_since(t0));
    AgentReply r;
    r.answer = opening;
    r.session_id = session_id;
    r.intent = "call_opening";
    r.stage = state.stage;
    r.engine = engine;
    r.latency_ms = jnum(timings, "total_ms");
    r.timings = timings;
    return r;
}

AgentReply ParkvilleAgent::respond(const std::string& session_id,
                                   const std::string& message) {
    AgentReply out;
    pipeline(session_id, message, &out, {}, {}, false, false);
    return out;
}

void ParkvilleAgent::respond_stream(
    const std::string& session_id, const std::string& message,
    AgentReply* out, const EventSink& sink,
    const std::function<bool()>& cancelled, bool stream_tokens,
    bool instant_ack) {
    pipeline(session_id, message, out, sink, cancelled, stream_tokens,
             instant_ack);
}

static std::string instant_ack_text(const std::string& intent,
                                    const std::string& language) {
    std::string lang = norm_lang(language);
    auto it = INSTANT_ACK_BY_INTENT.find(intent);
    if (it != INSTANT_ACK_BY_INTENT.end()) {
        std::string v = tr(it->second, lang);
        if (!v.empty()) return v;
    }
    return tr(INSTANT_ACK_DEFAULT, lang);
}

// ---------------- main pipeline ----------------

void ParkvilleAgent::pipeline(
    const std::string& session_id_in, const std::string& message_in,
    AgentReply* out, const EventSink& sink,
    const std::function<bool()>& cancelled, bool stream_tokens,
    bool instant_ack) {
    json timings = json::object();
    auto t0 = Clock::now();
    auto mark = [&](const char* name, Clock::time_point& t) {
        auto now = Clock::now();
        timings[name] = round1(
            std::chrono::duration<double, std::milli>(now - t).count());
        t = now;
    };

    std::string message = trim(message_in);
    std::string session_id = session_id_in;
    if (session_id.empty()) session_id = new_session_id();
    auto t = Clock::now();
    SessionState& state = memory->load(session_id);
    mark("memory_ms", t);
    if (sink) sink("meta", session_id, nullptr);

    Perception perception = this->perception->perceive(message, state);
    if (!perception.language.empty())
        jset(state.entities, "reply_lang", perception.language);
    std::set<std::string> covered = covered_categories(state);
    AgentDecision decision =
        reasoning->decide(perception, state, covered);
    std::string stage =
        ReasoningEngine::next_stage(decision, state.stage, &state);
    if (decision.intent == "soft_rejection")
        jset(state.entities, "_soft_rejections",
             entities_get_int(state.entities, "_soft_rejections", 0) + 1);
    if (decision.intent == "permission_granted")
        jset(state.entities, "_intro_delivered", true);
    if (decision.intent == "team_confirm")
        jset(state.entities, "pending_team_item",
             (state.last_topic.empty() ? "general" : state.last_topic) +
                 ": " + message.substr(0, 120));
    mark("perception_reasoning_ms", t);

    // deterministic lead collection
    LeadTurn lt = lead_turn(state, message, decision, stage);
    std::optional<json> saved_lead;
    if (lt.has_lead) saved_lead = lt.lead;
    if (lt.has_lead) stage = "closed";
    if (lt.has_booking) {
        std::string pg = pending_goal(decision);
        AgentReply reply = finish(
            state, session_id, message, decision, stage, lt.booking_answer,
            "", pg.empty() ? std::optional<std::string>()
                           : std::optional<std::string>(pg),
            {}, {}, "booking", timings, t0,
            "", turn_signal(decision, perception),
            saved_lead ? &*saved_lead : nullptr);
        if (out) *out = reply;
        if (sink) sink("final", "", &reply);
        return;
    }

    // knowledge retrieval
    bool direct = starts_with(decision.intent, "ask_") ||
                  SALES_INTENTS.count(decision.intent) ||
                  perception.signal != nullptr;
    bool knowledge_required =
        decision.knowledge_required ||
        starts_with(decision.intent, "ask_") ||
        decision.intent == "general_question" ||
        decision.intent == "price_objection" ||
        decision.intent == "send_details" ||
        decision.intent == "visit_interest" ||
        decision.intent == "ask_booking";

    std::string facts, topic;
    std::vector<std::string> shared_ids, interests;
    if (knowledge_required) {
        json ks = knowledge->cache_stats();
        auto kr_spec = retrieve(message, state, decision, direct);
        KnowledgeResponse& kr = kr_spec.first;
        bool speculative = kr_spec.second;
        json ke = knowledge->cache_stats();
        bool hit = jnum(ke, "hits") > jnum(ks, "hits") &&
                   jnum(ke, "misses") == jnum(ks, "misses");
        bool miss = jnum(ke, "misses") > jnum(ks, "misses");
        timings["faq_cache"] = hit ? "hit" : (miss ? "miss" : "none");
        mark("knowledge_ms", t);
        bool weak = speculative &&
                    (kr.results.empty() || kr.results[0].score < 3.0);
        if (kr.has_answer() && !weak) {
            facts = kr.format_facts();
            topic = !kr.results[0].category.empty()
                        ? kr.results[0].category
                        : kr.results[0].entry_id;
            for (const auto& r : kr.results)
                if (!r.entry_id.empty()) shared_ids.push_back(r.entry_id);
            std::set<std::string> cats;
            for (const auto& r : kr.results)
                if (!r.category.empty()) cats.insert(r.category);
            interests.assign(cats.begin(), cats.end());
        } else if (starts_with(decision.intent, "ask_") ||
                   decision.intent == "general_question" ||
                   decision.intent == "unknown") {
            std::string fb = contextual_fallback(state, decision.intent);
            AgentReply reply = finish(
                state, session_id, message, decision, stage, fb, "",
                "", {}, {}, "fallback", timings, t0,
                "", turn_signal(decision, perception),
                saved_lead ? &*saved_lead : nullptr);
            if (out) *out = reply;
            if (sink) sink("final", "", &reply);
            return;
        }
    }

    if (facts.empty() && OBJECTION_INTENTS.count(decision.intent) &&
        decision.knowledge_required)
        facts = sales->verified_claims();

    bool is_qa = starts_with(decision.intent, "ask_") ||
                 decision.intent == "general_question" ||
                 decision.intent == "new_query";

    // guidance assembly
    t = Clock::now();
    std::string guidance;
    auto add_note = [&](const std::string& note) {
        guidance = guidance.empty() ? note : guidance + "\n" + note;
    };
    if (perception.signal || SALES_INTENTS.count(decision.intent) ||
        is_qa || stage != "discovery") {
        const SalesSignal* sig =
            (decision.intent == "soft_rejection") ? nullptr
                                                  : perception.signal.get();
        guidance = sales->guidance_for(sig, stage, is_qa);
    }
    for (const auto& aux_key :
         aux_stage_guidance(state, perception, stage, is_qa)) {
        std::string aux_text = sales->stage_guidance(aux_key);
        if (!aux_text.empty())
            add_note("Stage guidance (" + aux_key + "): " + aux_text);
    }
    if (decision.intent == "permission_granted")
        add_note("PERMISSION GRANTED: acknowledge briefly, give a "
                 "confident, concise Parkville introduction with one "
                 "or two verified highlights, then lead naturally with "
                 "one purposeful discovery question.");
    std::string active_priority = jstr(decision.entities, "priority_choice");
    if (active_priority.empty())
        active_priority = state.primary_buying_priority;
    if (active_priority.empty()) {
        if (decision.intent == "ask_size")
            active_priority = "space";
        else if (decision.intent == "ask_location" ||
                 decision.intent == "location_objection")
            active_priority = "location";
        else if (decision.intent == "ask_investment" ||
                 perception.question_intent == "ask_investment" ||
                 jstr(perception.entities, "purpose") == "investment")
            active_priority = "investment";
    }

    bool invest_ctx =
        decision.intent == "ask_investment" ||
        perception.question_intent == "ask_investment" ||
        jstr(perception.entities, "purpose") == "investment" ||
        (active_priority == "investment" &&
         (decision.intent == "value_objection" ||
          decision.intent == "hesitation" ||
          decision.intent == "price_objection" ||
          decision.intent == "general_question"));
    if (invest_ctx)
        add_note("INVESTMENT INTELLIGENCE: explain verified investment "
                 "considerations FIRST (Rs 65 lakh + taxes entry price "
                 "pending team confirmation, 1070 sq ft 2-BHK SmartFit, "
                 "360-acre Hiranandani Parks township, Oragadam "
                 "corporate/industrial hub with 100+ companies, and "
                 "township schools/hospital/clubhouse) and note actual "
                 "returns depend on market/rental demand. If their "
                 "investment goal is unclear, ask ONE discovery "
                 "question - rental income or long-term appreciation, "
                 "or whether they have a budget range in mind. Offer a "
                 "site visit ONLY if interest is clear; otherwise keep "
                 "resolving the concern. Do NOT immediately ask for "
                 "timeline or return figures, and never quote yields "
                 "or guaranteed appreciation.");
    if (decision.intent == "ask_size")
        add_note("SPACE SELLING: recognize space as their buying priority. "
                 "Highlight 1070 sq ft 2-BHK SmartFit homes with ergonomic "
                 "layouts, cross-ventilated rooms, and spacious balconies; "
                 "explain layout utilization and natural airflow, and "
                 "naturally suggest a site visit so they can experience the "
                 "flat layout firsthand. Do NOT pivot to investment or "
                 "location unless asked.");
    std::string fu = jstr(decision.entities, "followup");
    if (fu == "unique" || fu == "advantages" || fu == "evaluate")
        add_note("VALUE PRESENTATION: use FEATURE -> PRACTICAL VALUE -> "
                 "RELEVANCE with specific verified details. Avoid vague "
                 "filler like 'premium lifestyle', 'smart investment', "
                 "'future-ready asset', or 'excellent returns'.");

    std::set<std::string> stated_set;
    for (const auto& s : jstrlist(state.entities, "stated_interests"))
        stated_set.insert(s);
    std::string buying_purpose = state.buying_purpose;
    bool has_buying_purpose =
        !buying_purpose.empty() && buying_purpose != "exploring" &&
        buying_purpose != "undecided";
    bool comparing_now = perception.signal &&
                         perception.signal->name == "comparing";
    bool interest_established =
        state.sales_readiness == "interested" ||
        state.sales_readiness == "considering_visit" ||
        state.site_visit_interest || stage == "visit_cta" ||
        stage == "conversion";
    bool engaged_interest =
        interest_established || has_buying_purpose || !stated_set.empty() ||
        comparing_now;
    static const std::set<std::string> CLOSING_INTENTS = {
        "busy", "not_interested", "team_confirm", "goodbye", "thanks",
        "wants_callback", "soft_rejection"};
    if (!is_qa && !CLOSING_INTENTS.count(decision.intent) &&
        !OBJECTION_INTENTS.count(decision.intent) &&
        ((stage == "value_build" || stage == "presentation" ||
          stage == "visit_cta" || stage == "conversion") ||
         engaged_interest))
        add_note("ETHICAL OPPORTUNITY: weave ONE fresh verified "
                 "curiosity angle into the reply - Parkville is the "
                 "new residential offering inside the already-"
                 "established 360-acre Hiranandani Parks township "
                 "(residents, schools and hospital already exist "
                 "there), Oragadam's real industrial and employment "
                 "ecosystem, the SmartFit 2-BHK design, or that "
                 "exploring plans and pricing early is worthwhile. "
                 "Pick an angle the customer has NOT already heard; "
                 "never repeat covered benefits and NEVER invent "
                 "scarcity, deadlines, discounts, rental figures or "
                 "appreciation.");
    bool unresolved_objection = OBJECTION_INTENTS.count(decision.intent);
    bool visit_ready = interest_established ||
                       (engaged_interest && covered.size() >= 1) ||
                       covered.size() >= 2;
    bool cta_on_qa = interest_established ||
                     (engaged_interest && covered.size() >= 2) ||
                     covered.size() >= 3;
    if (visit_ready && !unresolved_objection &&
        !CLOSING_INTENTS.count(decision.intent) &&
        (!is_qa || cta_on_qa))
        add_note("PROACTIVE SITE VISIT: the customer has shown "
                 "genuine interest - you may naturally introduce "
                 "experiencing Parkville in person (a site visit) as "
                 "the next useful step, AT MOST ONCE and without "
                 "pressure. Frame it as helping them decide "
                 "comfortably - seeing the actual SmartFit layout, "
                 "amenities and township surroundings - not as a "
                 "demand. If they hesitate, understand the "
                 "hesitation instead of repeating the invitation. "
                 "Verified angles only: new residential offering "
                 "inside an established 360-acre township, "
                 "Oragadam's industrial ecosystem, current verified "
                 "configurations and pricing. Never fabricate "
                 "urgency.");
    if (decision.intent == "acknowledgement")
        add_note("ACKNOWLEDGEMENT: the customer gave a brief reply "
                 "('right', 'i see', 'ok', 'haan', 'dono hi'). If your "
                 "previous message asked a question, treat this reply "
                 "as the ANSWER to it - act on it and move the "
                 "conversation forward naturally. Never repeat your "
                 "previous question or explanation. A response without "
                 "a question is perfectly fine; ask only when it "
                 "genuinely advances the conversation. NEVER reply "
                 "with only an acknowledgement like 'Sure', 'Okay' "
                 "or 'Great' - that dead-ends the call. Once the "
                 "opening is done, continue with one fresh verified "
                 "angle, a relevant next step, or a gentle discovery "
                 "question; never repeat the project introduction, "
                 "the FOMO pitch, or benefits already covered.");
    if (fu == "interest_statement") {
        std::vector<std::string> stated =
            jstrlist(decision.entities, "stated_interests");
        bool both = jbool(decision.entities, "both_interests");
        std::string what = stated.empty() ? "their interests"
                                          : join(stated, " and ");
        std::string note =
            "CUSTOMER INTERESTS: the customer told you what they are "
            "looking for (" +
            what + "). This is a statement, not a question - do NOT "
            "answer it like a query. Acknowledge their interests warmly, "
            "connect the most relevant verified benefits to EACH "
            "interest they mentioned, and continue naturally. Never "
            "force them to pick only one interest. A response without a "
            "question is fine; ask at most one gentle follow-up.";
        if (both)
            note += " They explicitly want BOTH - acknowledge both and "
                    "explain how the project serves each.";
        add_note(note);
    }
    {
        std::vector<std::string> asked_qs =
            jstrlist(state.entities, "_asked_questions");
        if (!asked_qs.empty()) {
            size_t start = asked_qs.size() > 4 ? asked_qs.size() - 4 : 0;
            std::vector<std::string> shown(asked_qs.begin() + start,
                                           asked_qs.end());
            std::string joined;
            for (size_t i = 0; i < shown.size(); ++i) {
                if (i) joined += " | ";
                joined += "\"" + shown[i] + "\"";
            }
            add_note("QUESTIONS ALREADY ASKED - never ask any of these "
                     "again or rephrase them: " + joined +
                     ". If one was already answered, move on.");
        }
    }
    if (decision.intent == "unknown")
        add_note("AMBIGUOUS MESSAGE: the customer's message could not "
                 "be understood confidently. Do NOT invent facts, do "
                 "NOT repeat your previous answer, and do NOT end the "
                 "call. Ask ONE short natural clarifying question or "
                 "gently continue the pending topic from CHAT HISTORY.");
    if (decision.intent == "ask_location")
        add_note("LOCATION SELLING: explain Parkville's verified location "
                 "clearly first (inside the 360-acre Hiranandani Parks "
                 "township at Oragadam, with 100+ MNCs and auto/industrial "
                 "hub). Never claim 'fastest-growing', exact distances, "
                 "travel times, or guaranteed returns, and do NOT dump "
                 "unrelated tower amenities (gym, chess, amphitheatre). "
                 "Ask ONE concise question about what matters most for "
                 "them - commute, workplace, Chennai connectivity, or "
                 "schools/hospital.");
    if (decision.intent == "clarification")
        add_note("CLARIFICATION: the customer asked 'How so?' or 'Why?' "
                 "about your immediately preceding statement in CHAT "
                 "HISTORY. Explain the practical reason clearly using "
                 "VERIFIED FACTS without repeating prior wording.");
    if (decision.intent == "continuation") {
        std::string fu_kind = jstr(decision.entities, "followup");
        if (fu_kind == "location_progress")
            add_note("LOCATION PROGRESSION: the customer said 'Okay, so...' "
                     "after hearing about Oragadam. Do NOT repeat Oragadam "
                     "or 100+ companies, and do NOT list tower games/gym. "
                     "Explain that Hiranandani Parks is an established phased "
                     "township with CBSE schools and Parvathy Hospital "
                     "inside the community, and ask what matters most for "
                     "their commute or daily routine.");
        else if (fu_kind == "visit_cta_progress")
            add_note("VISIT PROGRESSION: location context is already "
                     "covered and the customer said 'Yeah, so...'. Do NOT "
                     "repeat location facts. Recommend experiencing "
                     "Hiranandani Parks in person so they can evaluate the "
                     "township environment and surroundings firsthand, and "
                     "ask if they would be open to a site visit.");
        else if (fu_kind == "next_step")
            add_note("NEXT STEP: the customer asks what happens now or "
                     "what you want from them. Do NOT repeat earlier "
                     "explanations. In one or two natural sentences "
                     "explain the useful next step - e.g. a site visit "
                     "to experience the SmartFit layout and the "
                     "township firsthand, or a short call with the "
                     "Sales Manager for exact pricing - and invite "
                     "them to choose. If they already showed visit "
                     "interest, move straight to arranging the visit.");
        else
            add_note("CONTINUATION: advance the sales conversation from "
                     "CHAT HISTORY using NEW facts or a clear next step. "
                     "Repeating your previous reply is a failure.");
    }
    if ((decision.intent == "ask_booking" || decision.intent == "visit_interest") &&
        (WHY_VISIT_RE.search(message) || contains(message, "क्यों") ||
         contains(message, "फायदा")))
        add_note("WHY VISIT: explain calmly that a phone overview helps, "
                 "but visiting Hiranandani Parks in person lets them "
                 "experience the 360-acre township environment, layout, "
                 "and Oragadam surroundings firsthand before deciding. "
                 "Invite a visit naturally without pushing.");
    if (fu == "new_query")
        add_note("The customer says they have ANOTHER question but did "
                 "not say what it is. Do not guess the topic: ask one "
                 "short question about what they would like to know.");
    if (decision.intent == "location_objection")
        add_note("LOCATION CONCERN: explain the verified location "
                 "first (inside the 360-acre Hiranandani Parks township, "
                 "Oragadam - a fast-growing corridor with 100+ "
                 "companies and a major automobile hub), separating "
                 "what already exists from future development. Never "
                 "state exact distances or travel times. Then ask ONE "
                 "question to learn which aspect worries them - "
                 "commute, distance from Chennai, workplace, schools, "
                 "hospitals, transport or growth. Do not assume.");
    if (decision.intent == "value_objection") {
        if (!active_priority.empty()) {
            static const std::map<std::string, std::string> VISIT_FOCUS = {
                {"space", "the 1070 sq ft SmartFit layout, cross-ventilation, and spacious balconies in person"},
                {"location", "the 360-acre Hiranandani Parks Oragadam township surroundings, schools, and hospital firsthand"},
                {"investment", "the established 360-acre township quality and Oragadam hub firsthand"},
            };
            std::string vf = VISIT_FOCUS.count(active_priority)
                                 ? VISIT_FOCUS.at(active_priority)
                                 : VISIT_FOCUS.at("space");
            std::string up = to_upper_ascii(active_priority);
            add_note("VALUE CONCERN (" + up + "): acknowledge "
                     "the doubt calmly without arguing and do NOT close early. "
                     "Follow: Acknowledge -> Revisit " + active_priority +
                     " priority -> Verified relevant benefits (avoid repeating prior points verbatim) -> "
                     "If interest is clear, evaluating " + vf + " on a site "
                     "visit can help -> End with at most one gentle clarifying "
                     "question. No invented yields or discounts.");
        } else {
            add_note("VALUE CONCERN: acknowledge the doubt honestly, then "
                     "explain verified value - SmartFit space-efficient "
                     "layouts, cross-ventilation, Vastu-compliant design, "
                     "township amenities, schools/hospital/retail, and "
                     "Oragadam's growing job market - tied to priorities "
                     "the customer actually stated. No invented returns, "
                     "yields or discounts. If the concern is still "
                     "unclear, ask what specifically feels unsuitable - "
                     "do not assume price or layout.");
        }
    }
    if (decision.intent == "price_objection") {
        std::string up = to_upper_ascii(
            active_priority.empty() ? "value" : active_priority);
        add_note("PRICE PERSUASION (" + up + "): "
                 "acknowledge the budget concern warmly - a property "
                 "purchase is a significant decision and they should "
                 "feel confident before deciding. Explain the value as "
                 "MORE than the starting price: a SmartFit 2-BHK home "
                 "inside an established 360-acre township with schools, "
                 "hospital, sports and recreational facilities. Do NOT "
                 "repeat the same price figure, never invent discounts, "
                 "EMI plans or guaranteed appreciation, and do not "
                 "argue. When their interest is clear, suggest "
                 "experiencing the property in person before deciding - "
                 "seeing the actual layout, amenities and surroundings "
                 "helps them judge the value for themselves.");
    }
    if (decision.intent == "hesitation") {
        std::string up = to_upper_ascii(
            active_priority.empty() ? "value" : active_priority);
        add_note("HESITATION PERSUASION (" + up + "): "
                 "acknowledge uncertainty warmly without pressure or premature closing. "
                 "If the customer says 'idea nahi' / 'aap batao' / 'unsure', do NOT "
                 "repeat the same priority question - present the strongest verified value "
                 "for their " + (active_priority.empty() ? "interest" : active_priority) +
                 " (SmartFit 1070 sq ft + 360-acre "
                 "Oragadam township) and offer a site visit or Sales Manager discussion "
                 "only if their interest is clear - never pressure.");
    }
    if (OBJECTION_INTENTS.count(decision.intent))
        add_note("OBJECTION HANDLING: acknowledge the concern without "
                 "apologizing or arguing, give ONE concise "
                 "fact-grounded answer from VERIFIED FACTS, then ask "
                 "AT MOST ONE useful follow-up question. Never claim "
                 "you lack details, never invent returns, yields, "
                 "discounts or guarantees. Once the concern is "
                 "addressed, a site visit may be the natural next "
                 "step if their interest is clear - never while the "
                 "objection itself is unresolved.");
    if (decision.intent == "soft_rejection")
        add_note("SOFT REJECTION: 'not interested' can mean busy, not "
                 "looking right now, or unconvinced about this "
                 "project - do NOT pitch, repeat benefits or offer a "
                 "site visit. Acknowledge the change naturally and ask "
                 "ONE gentle clarifying question to learn the real "
                 "reason (timing, budget, or fit). If they decline "
                 "again, close politely.");
    if (decision.intent == "trust_objection")
        add_note("TRUST CONCERN: the customer doubts the claims or "
                 "credibility. Acknowledge the doubt calmly - never "
                 "get defensive or dismissive. Share only what "
                 "VERIFIED FACTS state and invite them to verify on a "
                 "site visit or through the team. Never invent "
                 "credentials, ratings, awards or guarantees.");
    if (decision.intent == "investment_objection")
        add_note("INVESTMENT RETURN CONCERN: never quote yields, "
                 "percentages, rental figures or guaranteed "
                 "appreciation - none are verified. Explain the "
                 "verified demand context honestly (Oragadam "
                 "corporate/industrial hub, 100+ companies, "
                 "established 360-acre township, Rs 65 lakh + taxes "
                 "entry price) as factors, not promises. Ask ONE "
                 "question if useful - rental income or long-term "
                 "appreciation.");
    if (decision.intent == "homeowner")
        add_note("ALREADY A HOMEOWNER: the customer already owns a "
                 "home - this is context, not a rejection. Acknowledge "
                 "warmly, do NOT assume investment interest. Offer the "
                 "relevant perspective gently: Parkville could suit an "
                 "additional family home, a future property, or a "
                 "lifestyle upgrade - let them say which fits. Verified "
                 "facts only; never claim it is cheap or guaranteed to "
                 "appreciate.");
    if (decision.intent == "comparison_objection")
        add_note("COMPARISON CONCERN: do NOT criticize other projects "
                 "or claim Parkville is automatically better. Ask ONE "
                 "question about which factors matter most to them "
                 "(price, location, amenities, configuration) and "
                 "relate verified Parkville strengths to those "
                 "factors so they can compare fairly.");
    if (decision.intent == "team_confirm")
        add_note("TEAM CONFIRMATION: the customer asked the team to "
                 "confirm a specific detail. Acknowledge that this "
                 "detail needs team confirmation and is noted as "
                 "pending. Do NOT claim anyone was notified, a "
                 "callback scheduled, or the detail confirmed - no "
                 "external action has happened. Do NOT switch to a "
                 "site visit or new pitch. Stay on their concern.");
    else if (!fu.empty() || !jstrlist(decision.entities, "kb_queries").empty())
        add_note("FOLLOW-UP: the customer is continuing an earlier "
                 "topic or gave a vague reference ('it', 'that', "
                 "'what else'). Interpret it from CHAT HISTORY. The "
                 "VERIFIED FACTS above are NEW information - mention "
                 "them explicitly. Repeating your previous answer is "
                 "a failure.");
    {
        std::vector<std::string> plan =
            jstrlist(decision.entities, "answer_plan");
        if (plan.size() > 1) {
            std::vector<std::string> labels;
            for (const auto& i : plan) {
                auto it = INTENT_CATEGORY.find(i);
                labels.push_back(it != INTENT_CATEGORY.end() ? it->second : i);
            }
            add_note("ANSWER PLAN: the customer asked about several "
                     "things in this order: " + join(labels, ", ") +
                     ". Cover EACH topic briefly in that order using only "
                     "VERIFIED FACTS. If a fact is missing for a topic, "
                     "say so honestly for that part only. Do NOT "
                     "re-introduce yourself or repeat your greeting. "
                     "Keep it concise.");
        }
    }
    if (perception.has_history)
        add_note("CONVERSATION CONTINUITY: this is an ongoing "
                 "conversation - do NOT re-introduce yourself, "
                 "repeat your name/greeting, or restart the pitch. "
                 "Do NOT echo the customer's message back; answer "
                 "it directly and concisely.");
    {
        std::set<std::string> covered_set(covered.begin(), covered.end());
        std::string pers = personalization->personalize(
            state, decision, perception, covered_set);
        if (!pers.empty()) add_note(pers);
    }
    if (!lt.note.empty()) add_note(lt.note);
    if ((decision.intent == "continuation" || decision.intent == "acknowledgement") &&
        covered.size() >= 2 && state.pending_goal.empty() &&
        stage != "closed" && stage != "callback" && stage != "objection")
        add_note("NATURAL CLOSE: their questions appear resolved - "
                 "you may wrap up naturally: briefly confirm you have "
                 "covered what they wanted to know, then offer ONE "
                 "next step (a site visit to see it firsthand, or "
                 "anything else they would like clarified). Keep it "
                 "short; do not re-pitch or list benefits again.");
    add_note("CONVERSATION STYLE: answer the customer's actual "
             "question FIRST, acknowledge their concern or interest, "
             "add one relevant verified benefit, then continue "
             "naturally. Ask a question ONLY when it genuinely "
             "advances the sales conversation - a confident "
             "statement is a complete reply. Never use brochure-bot "
             "questions ('What matters most to you?', 'Which feature "
             "do you prefer?', 'What would you like to explore?', "
             "'Which factor is important to you?', 'Would you prefer "
             "investment or family?'). If they already said they "
             "want BOTH, never ask them to choose.");
    mark("guidance_ms", t);

    // template short-circuit
    auto templ = template_reply(message, decision, state);
    if (templ.has_value()) {
        std::string pg = pending_goal(decision);
        std::optional<std::string> pgv;
        if (pg.empty() && starts_with(decision.intent, "ask_"))
            pgv = "";
        else if (pg.empty())
            pgv = std::nullopt;
        else
            pgv = pg;
        AgentReply reply = finish(
            state, session_id, message, decision, stage, *templ, topic,
            pgv, shared_ids, interests, "template", timings, t0,
            "", turn_signal(decision, perception),
            saved_lead ? &*saved_lead : nullptr);
        if (out) *out = reply;
        if (sink) sink("final", "", &reply);
        return;
    }

    // follow-up planner
    std::string followup_q = followups->plan(
        state, decision, perception, covered);
    if (!followup_q.empty()) {
        if (all_visit_cta_questions().count(followup_q) &&
            stage != "conversion" && stage != "callback" &&
            stage != "closed" && stage != "objection")
            stage = "visit_cta";
        add_note("FOLLOW-UP SUGGESTION: if it fits naturally, you may "
                 "end with at most one short question like: \"" +
                 followup_q + "\". Never ask more than one question "
                 "and never repeat a question already asked.");
    }

    std::vector<json> history =
        memory->prompt_history(state, config.history_window);
    std::string memory_summary = memory->memory_summary(state);
    std::string visit_allowed;
    for (const char* k : {"visit_when", "lead_date", "lead_date_iso",
                          "lead_time"}) {
        std::string v = jstr(state.entities, k);
        if (!v.empty()) {
            if (!visit_allowed.empty()) visit_allowed += " ";
            visit_allowed += v;
        }
    }
    {
        std::string lp = jstr(state.entities, "lead_phone");
        if (lp.size() >= 4) {
            if (!visit_allowed.empty()) visit_allowed += " ";
            visit_allowed += lp.substr(lp.size() - 4);
        }
    }
    std::string allowed_text;
    std::string vc = sales->verified_claims();
    allowed_text = facts;
    if (!vc.empty()) {
        if (!allowed_text.empty()) allowed_text += "\n";
        allowed_text += vc;
    }
    if (!visit_allowed.empty()) {
        if (!allowed_text.empty()) allowed_text += "\n";
        allowed_text += visit_allowed;
    }
    std::string evidence = message + " ";
    for (const auto& tt : state.history)
        if (tt.role == "user") evidence += tt.content + " ";

    t = Clock::now();
    auto t_gen = t;
    if (instant_ack && !jtruth(state.entities, "_lead_collect") && sink)
        sink("ack", instant_ack_text(decision.intent, perception.language),
            nullptr);

    std::vector<std::string> released, raw_parts;
    std::string pending;
    double first_delta_ms = -1.0;
    std::string engine = "llm";
    bool cancelled_turn = false;
    bool early_abort = false;
    std::vector<std::string> stream_rejection_issues;


    // streaming generation with per-sentence validation
    bool stream_abort = false;
    auto combined_cancelled = [&]() {
        return stream_abort || (cancelled && cancelled());
    };
    GenResult gr = generator->generate_stream(
        message, facts, guidance, memory_summary, history,
        perception.language, token_budget_.get(), false,
        [&](const std::string& chunk) {
            if (cancelled && cancelled()) {
                cancelled_turn = true;
                stream_abort = true;
                return;
            }
            if (chunk.empty()) return;
            raw_parts.push_back(chunk);
            pending += chunk;
            if (stream_tokens) {
                released.push_back(chunk);
                if (first_delta_ms < 0)
                    first_delta_ms = ms_since(t_gen);
                if (sink) sink("delta", chunk, nullptr);
                int cut = sentence_cut(pending);
                if (cut) {
                    std::string ready = pending.substr(0, cut);
                    pending = pending.substr(cut);
                    if (!trim(ready).empty()) {
                        EvalReport frag = evaluation->validate_fragment(
                            ready, facts, allowed_text, evidence);
                        if (frag.critical()) {
    stream_rejection_issues = frag.critical_issues;
    early_abort = true;
    stream_abort = true;
    return;
}
                    }
                }
                return;
            }
            int cut = sentence_cut(pending);
            if (!cut) return;
            std::string ready = pending.substr(0, cut);
            pending = pending.substr(cut);
            if (!trim(ready).empty()) {
                EvalReport frag = evaluation->validate_fragment(
                    ready, facts, allowed_text, evidence);
                if (frag.critical()) {
                    early_abort = true;
                    stream_abort = true;
                    return;
                }
                std::vector<std::string> stripped;
                std::string shown = evaluation->redact_unsupported_personalization(
                    ready, evidence, stripped);
                shown = strip_customer_echo(shown, message);
                size_t lead_ws = ready.find_first_not_of(" \t\n");
                std::string lead = lead_ws == std::string::npos
                                       ? ""
                                       : ready.substr(0, lead_ws);
                std::string shown_trim = trim(shown);
                shown = clean_fragment(
                    lead + (shown_trim.empty() ? "" : shown.substr(
                         shown.find_first_not_of(" \t\n"))));
                if (!trim(shown).empty()) {
                    if (released.empty()) shown = trim(shown);
                    released.push_back(shown);
                    if (first_delta_ms < 0)
                        first_delta_ms = ms_since(t_gen);
                    if (sink) sink("delta", shown, nullptr);
                }
            }
        },
        combined_cancelled);
    jmerge(timings, gen_timings_json(gr.timings));
    mark("llm_total_ms", t);
    if (first_delta_ms >= 0) timings["first_delta_ms"] = round1(first_delta_ms);
    std::string answer;
    for (const auto& p : raw_parts) answer += p;

    auto pg_opt = [&]() -> std::optional<std::string> {
        std::string pg = pending_goal(decision);
        if (pg.empty() && starts_with(decision.intent, "ask_"))
            return "";
        if (pg.empty()) return std::nullopt;
        return pg;
    };

    if (cancelled_turn) {
        answer.clear();
        for (const auto& p : released) answer += p;
        if (decision.intent == "ask_family" &&
            std::find(interests.begin(), interests.end(), "family") ==
                interests.end())
            interests.push_back("family");
        AgentReply reply = finish(
            state, session_id, message, decision, stage, answer, topic,
            pg_opt(), shared_ids, interests, "cancelled", timings, t0,
            followup_q, turn_signal(decision, perception),
            saved_lead ? &*saved_lead : nullptr);
        reply.streamed_text.clear();
        for (const auto& p : released) reply.streamed_text += p;
        if (out) *out = reply;
        if (sink) sink("final", "", &reply);
        return;
    }

    // redact unsupported personalization clauses
    {
        std::vector<std::string> stripped;
        answer = evaluation->redact_unsupported_personalization(
            answer, evidence, stripped);
    }

    bool allow_similar = direct;
    bool same_intent = state.last_intent == decision.intent;
    auto te = Clock::now();
    EvalReport report;
    if (early_abort) {
    report.critical_issues.push_back("stream_fragment_rejected");
    report.critical_issues.insert(
        report.critical_issues.end(),
        stream_rejection_issues.begin(),
        stream_rejection_issues.end()
    );
}     else {
        report = evaluation->evaluate(
            answer, facts, allowed_text, perception.language, state.history,
            allow_similar, decision.intent, same_intent, evidence,
            followup_q.empty() ?
                (!starts_with(decision.intent, "ask_") ||
                 decision.intent == "ask_booking")
            : true);
    }
    timings["eval_ms"] = round1(ms_since(te));
    json issues = report.all_issues();
    if (!issues.empty())
        timings["eval_issues"] = issues;

    if (answer == config.unavailable_message &&
        !question_like_intent(decision.intent)) {
        auto fb = turn_fallback(state, decision,
                                saved_lead ? &*saved_lead : nullptr);
        answer = fb.first;
        engine = fb.second;
    }

    bool unsafe = report.critical() ||
                  std::find(report.major_issues.begin(),
                            report.major_issues.end(),
                            "incomplete_reply") !=
                      report.major_issues.end();
    if (unsafe && answer != config.fallback_message &&
        answer != config.unavailable_message) {
        auto fb = turn_fallback(state, decision,
                                saved_lead ? &*saved_lead : nullptr);
        answer = fb.first;
        engine = fb.second;
        timings["selected_response"] = "fallback";
    } else {
        timings["selected_response"] = "generated";
    }

    if (!stream_tokens && engine == "llm" && !trim(pending).empty()) {
        std::vector<std::string> stripped;
        std::string shown = evaluation->redact_unsupported_personalization(
            pending, evidence, stripped);
        shown = strip_customer_echo(shown, message);
        size_t lead_ws = pending.find_first_not_of(" \t\n");
        std::string lead = lead_ws == std::string::npos
                               ? ""
                               : pending.substr(0, lead_ws);
        std::string shown_trim = trim(shown);
        shown = clean_fragment(
            lead + (shown_trim.empty()
                        ? ""
                        : shown.substr(shown.find_first_not_of(" \t\n"))));
        if (!trim(shown).empty()) {
            shown = released.empty() ? trim(shown) : trim_copy(shown);
            // rstrip for non-first fragments
            if (!released.empty()) {
                while (!shown.empty() &&
                       (shown.back() == ' ' || shown.back() == '\t' ||
                        shown.back() == '\n'))
                    shown.pop_back();
            }
            released.push_back(shown);
            if (sink) sink("delta", shown, nullptr);
        }
    }

    if (decision.intent == "ask_family" &&
        std::find(interests.begin(), interests.end(), "family") ==
            interests.end())
        interests.push_back("family");

    // final whole-answer cleanup
    answer = PLACEHOLDER_RE.sub("", answer);
    answer = MD_HEADING_RE.sub(" ", answer);
    answer = MD_BOLD_RE.sub("", answer);
    answer = strip_customer_echo(answer, message);
    answer = std::regex_replace(answer, std::regex("\\s+([,.!?;:])"), "$1");
    answer = std::regex_replace(
        answer, std::regex("([,;:])\\s*([,.!?;:])"), "$2");
    answer = trim(answer);
    if (answer.empty()) {
        auto it = LOCALIZED_FALLBACK.find(session_lang(state, message));
        answer = it != LOCALIZED_FALLBACK.end()
                     ? it->second
                     : config.fallback_message;
    }

    AgentReply reply = finish(
        state, session_id, message, decision, stage, answer, topic,
        pg_opt(), shared_ids, interests, engine, timings, t0, followup_q,
        turn_signal(decision, perception),
        saved_lead ? &*saved_lead : nullptr);
    for (const auto& p : released) reply.streamed_text += p;
    if (out) *out = reply;
    if (sink) sink("final", "", &reply);
}

// ---------------- lead collection ----------------

const std::map<std::string, std::string> LEAD_TYPE_LABELS_MAP = {
    {"site_visit", "site visit"},
    {"sales_manager_call", "Sales Manager call"},
};

LocalDate ParkvilleAgent::now() const {
    return now_fn_ ? now_fn_() : today_ist();
}

ParkvilleAgent::LeadTurn ParkvilleAgent::lead_turn(
    SessionState& state, const std::string& message_in,
    const AgentDecision& decision_in, const std::string& stage) {
    LeadTurn result;
    json& ents = state.entities;
    if (jtruth(ents, "_call_ended")) return result;
    std::string message = message_in;
    AgentDecision decision = decision_in;
    std::string intent = decision.intent;
    LocalDate nowd = now();
    json details = extract_contact_details(message, &nowd);

    // LLM-classified kill intents during callback collection are
    // unverifiable on bare answers - downgrade to unknown.
    if (jtruth(ents, "_lead_collect") &&
        jstr(ents, "lead_type") == "sales_manager_call" &&
        decision.source == "llm" &&
        (intent == "busy" || intent == "soft_rejection" ||
         intent == "not_interested") &&
        !callback_stop_text(message))
        intent = "unknown";

    std::string lang = session_lang(state, message);

    // busy on outbound call
    if (intent == "busy") {
        bool collecting_cb = jtruth(ents, "_lead_collect") &&
                             jstr(ents, "lead_type") ==
                                 "sales_manager_call";
        bool collecting_other = jtruth(ents, "_lead_collect") &&
                                jstr(ents, "lead_type") !=
                                    "sales_manager_call";
        if (collecting_cb) {
            jset(ents, "_lead_collect", false);
            jset(ents, "_callback_closed", true);
            jset(ents, "contact_opt_out", "temporary");
            result.note =
                "CALLBACK DEFERRED: the customer is still busy. "
                "Acknowledge politely, say you will try again "
                "at a more convenient time, and end naturally. "
                "Do NOT ask for a callback time again.";
            result.has_booking = true;
            result.booking_answer = booking_reply("callback_deferred", lang);
            return result;
        }
        bool can_offer =
            !collecting_other && !jtruth(ents, "_lead_saved") &&
            !jtruth(ents, "_callback_closed") &&
            jstr(ents, "contact_opt_out") != "permanent" &&
            jstr(ents, "lead_status") != "declined" &&
            jstr(ents, "lead_status") != "opted_out";
        if (can_offer) {
            jset(ents, "_lead_collect", true);
            jset(ents, "lead_type", "sales_manager_call");
            jset(ents, "contact_opt_out", "temporary");
            result.has_booking = true;
            result.booking_answer = booking_reply("ask_callback", lang);
            return result;
        }
        if (collecting_other) jset(ents, "_lead_collect", false);
        jset(ents, "contact_opt_out", "temporary");
        result.note =
            "CALLBACK DEFERRED: do not ask for a callback time "
            "again. Acknowledge politely and end naturally.";
        result.has_booking = true;
        result.booking_answer = booking_reply("callback_deferred", lang);
        return result;
    }

    // explicit opt-out / decline resolves before collection
    std::string opt_out = jstr(decision.entities, "contact_opt_out");
    if (!opt_out.empty() ||
        ((intent == "not_interested" || intent == "busy") &&
         jtruth(ents, "_lead_collect"))) {
        SiteVisitState vs =
            SiteVisitState::from_dict(ents.value("visit_state", json()));
        jset(ents, "_lead_collect", false);
        if (!opt_out.empty()) jset(ents, "contact_opt_out", opt_out);
        if (opt_out == "permanent") {
            jset(ents, "lead_status", "opted_out");
            vs.request_status = "opted_out";
            jdel(ents, "visit_when");
            if (!jtruth(ents, "_lead_saved")) {
                jdel(ents, "lead_phone");
                jdel(ents, "lead_phone_invalid");
                jdel(ents, "lead_name");
            }
        } else if (intent == "not_interested") {
            jset(ents, "lead_status", "declined");
            vs.request_status = "declined";
            jdel(ents, "visit_when");
        }
        jset(ents, "visit_state", vs.to_dict());
        result.note =
            "CUSTOMER DECLINE/OPT-OUT: stop all lead collection "
            "and booking questions immediately. Acknowledge "
            "politely and close (or defer when temporary). "
            "Never ask for name, phone, date or time again, "
            "and never claim anything was saved or booked.";
        return result;
    }

    if (jstr(ents, "contact_opt_out") == "permanent") {
        jset(ents, "_lead_collect", false);
        return result;
    }

    if (intent == "soft_rejection" && jtruth(ents, "_lead_collect")) {
        if (jstr(ents, "lead_type") == "sales_manager_call")
            jset(ents, "_callback_closed", true);
        jset(ents, "_lead_collect", false);
    }

    // travel phrasing is not a visit slot
    if (TRAVEL_RE.search(message) && !VISIT_WORD_RE.search(message)) {
        if (details.is_object()) {
            details.erase("date");
            details.erase("time");
        }
    }

    // preserve voluntarily provided details
    if (details.is_object() && jstr(details, "phone").size())
        ; // handled below via json access
    auto dget = [&](const char* k) -> std::string {
        return details.is_object() ? jstr(details, k) : "";
    };
    auto dtruth = [&](const char* k) {
        return details.is_object() && jtruth(details, k);
    };
    if (dtruth("phone")) {
        jset(ents, "lead_phone", dget("phone"));
        jdel(ents, "lead_phone_invalid");
    } else if (dtruth("phone_invalid")) {
        jset(ents, "lead_phone_invalid", true);
    }
    if (dtruth("name") &&
        (dtruth("name_strong") || jtruth(ents, "_name_asked"))) {
        if (jstr(ents, "lead_name").empty() || dtruth("name_strong")) {
            jset(ents, "lead_name", dget("name"));
            if (dtruth("name_strong")) jset(ents, "_name_strong", true);
        }
    }
    if (dtruth("lead_type")) jset(ents, "lead_type", dget("lead_type"));
    if (dget("consent") == "no")
        jset(ents, "lead_consent", "no");
    else if (dget("consent") == "yes" && jtruth(ents, "lead_phone"))
        jset(ents, "lead_consent", "yes");

    bool asking_why_visit =
        intent == "ask_booking" && WHY_VISIT_RE.search(message);
    if (!jtruth(ents, "_lead_collect") && !jtruth(ents, "_lead_saved") &&
        !asking_why_visit &&
        jstr(ents, "contact_opt_out") != "permanent" &&
        (intent == "visit_interest" || intent == "wants_callback" ||
         intent == "ask_booking") &&
        (stage == "visit_cta" || stage == "conversion" ||
         stage == "callback")) {
        jset(ents, "_lead_collect", true);
        if (!ents.contains("lead_type") ||
            jstr(ents, "lead_type").empty())
            jset(ents, "lead_type",
                 intent == "wants_callback" ? "sales_manager_call"
                                            : "site_visit");
    }

    std::optional<bool> visit_req;
    if (jtruth(ents, "_lead_collect") || intent == "visit_interest" ||
        (intent == "ask_booking" && !asking_why_visit))
        visit_req = true;
    SiteVisitState vs = sync_visit_state(
        state, details, visit_req, &nowd);

    // repeat/modified booking after a saved lead
    if (jtruth(ents, "_lead_saved") && !jtruth(ents, "_lead_collect")) {
        if (intent == "visit_interest" || dtruth("date") ||
            dtruth("time")) {
            std::string slot_desc;
            {
                std::string pd = "(" + vs.preferred_visit_date + ")";
                for (const std::string* p :
                     {&vs.preferred_visit_date_text,
                      vs.preferred_visit_date.empty() ? nullptr : &pd,
                      &vs.preferred_visit_time}) {
                    if (p && !p->empty()) {
                        if (!slot_desc.empty()) slot_desc += " ";
                        slot_desc += *p;
                    }
                }
            }
            if (dtruth("date") || dtruth("time")) {
                Lead lead_upd;
                lead_upd.lead_id = jstr(ents, "lead_id");
                lead_upd.customer_name = jstr(ents, "lead_name");
                lead_upd.phone = jstr(ents, "lead_phone");
                lead_upd.lead_type =
                    jstr(ents, "lead_type", "site_visit");
                lead_upd.preferred_date =
                    !vs.preferred_visit_date.empty()
                        ? vs.preferred_visit_date
                        : (!jstr(ents, "lead_date_iso").empty()
                               ? jstr(ents, "lead_date_iso")
                               : jstr(ents, "lead_date"));
                lead_upd.preferred_time =
                    !vs.preferred_visit_time.empty()
                        ? vs.preferred_visit_time
                        : jstr(ents, "lead_time");
                std::string summary = MemoryEngine::build_summary(state);
                lead_upd.conversation_summary =
                    summary.substr(0, std::min<size_t>(summary.size(), 500));
                lead_upd.consent = jstr(ents, "lead_consent", "yes");
                lead_upd.lead_status = "pending_confirmation";
                lead_upd.session_id = state.session_id;
                lead_upd.timezone = config.timezone;
                lead_upd.booking_status = "pending_confirmation";
                try {
                    Lead saved_upd = leads->save(lead_upd);
                    std::string bk =
                        apply_booking_result(vs, ents, saved_upd);
                    jset(ents, "visit_state", vs.to_dict());
                    if (bk == "rejected") {
                        jset(ents, "_lead_collect", true);
                        result.note =
                            "BOOKING REJECTED: " + slot_desc +
                            " is not available. Apologize and ask for a "
                            "different day or time.";
                        return result;
                    }
                    if (bk == "confirmed") {
                        result.has_lead = true;
                        result.lead = lead_summary_dict(&saved_upd);
                        result.note = "BOOKING CONFIRMED for " + slot_desc +
                                      ". Confirm politely.";
                        return result;
                    }
                    result.has_lead = true;
                    result.lead = lead_summary_dict(&saved_upd);
                    result.note =
                        "LEAD UPDATED (pending confirmation): " +
                        slot_desc + ". Acknowledge the updated "
                        "preferred slot and explain final confirmation "
                        "remains pending with the team.";
                    return result;
                } catch (...) {
                }
            }
            result.note =
                "VISIT ALREADY REQUESTED (" + vs.request_status +
                "): preferred slot " + slot_desc +
                ". Acknowledge politely that the request is already "
                "noted and pending team confirmation (not yet booked).";
        }
        return result;
    }

    if (!jtruth(ents, "_lead_collect")) return result;

    std::string label = "site visit";
    {
        auto it = LEAD_TYPE_LABELS_MAP.find(jstr(ents, "lead_type", "site_visit"));
        if (it != LEAD_TYPE_LABELS_MAP.end()) label = it->second;
    }

    if (jstr(ents, "lead_consent") == "no") {
        jset(ents, "_lead_collect", false);
        jset(ents, "lead_status", "declined");
        vs.request_status = "declined";
        jset(ents, "visit_state", vs.to_dict());
        result.note =
            "LEAD COLLECTION STOPPED: the customer declined to "
            "share contact details. Do not ask for them again. "
            "Acknowledge politely, do not claim anything was "
            "saved or booked, and close the conversation "
            "naturally.";
        return result;
    }

    std::vector<std::string> missing = missing_lead_fields(state);
    std::string date_txt = !vs.preferred_visit_date_text.empty()
                               ? vs.preferred_visit_date_text
                               : jstr(ents, "lead_date");
    std::string time_txt = !vs.preferred_visit_time.empty()
                               ? vs.preferred_visit_time
                               : jstr(ents, "lead_time");
    bool has_slot = !date_txt.empty() && !time_txt.empty();
    std::string slot_text = slot_phrase(date_txt, time_txt);

    if (vs.slot_confirmed && (dtruth("date") || dtruth("time"))) {
        vs.slot_confirmed = false;
        jset(ents, "_slot_asked", true);
    }

    // step 1: read back the proposed slot once
    if (has_slot && !vs.slot_confirmed) {
        if (!jtruth(ents, "_slot_asked")) {
            jset(ents, "_slot_asked", true);
            result.has_booking = true;
            result.booking_answer =
                booking_reply("confirm_slot", lang, slot_text);
            return result;
        }
        if (is_slot_confirmation(message)) {
            vs.slot_confirmed = true;
            jset(ents, "visit_state", vs.to_dict());
        } else if (dtruth("date") || dtruth("time")) {
            result.has_booking = true;
            result.booking_answer =
                booking_reply("confirm_slot", lang, slot_text);
            return result;
        } else if (is_slot_correction_no(message)) {
            result.has_booking = true;
            result.booking_answer = booking_reply("correct_slot", lang);
            return result;
        } else if (dtruth("phone_invalid") ||
                   (!dtruth("phone") && PHONE_PARTIAL_RE.search(message))) {
            result.has_booking = true;
            result.booking_answer =
                booking_reply("invalid_phone", lang);
            return result;
        } else if (dtruth("name") || dtruth("phone")) {
            result.has_booking = true;
            result.booking_answer = booking_reply(
                "confirm_slot_details", lang, slot_text);
            return result;
        } else {
            result.note =
                "LEAD COLLECTION: the proposed slot (" + slot_text +
                ") still awaits the customer's yes/no. Answer their "
                "message naturally and do NOT re-ask for the date, "
                "time or contact details already collected.";
            return result;
        }
    }

    // step 2: collect remaining contact details
    bool contact_pending = false;
    if (vs.slot_confirmed) {
        bool need_phone =
            jstr(ents, "lead_phone").empty() &&
            vs.customer_contact.empty();
        bool need_name =
            jstr(ents, "lead_type") == "sales_manager_call" &&
            jstr(ents, "lead_name").empty();
        if (need_phone || need_name) {
            contact_pending = true;
            if (dtruth("phone_invalid") ||
                (need_phone && !dtruth("phone") &&
                 PHONE_PARTIAL_RE.search(message))) {
                result.has_booking = true;
                result.booking_answer =
                    booking_reply("invalid_phone", lang);
                return result;
            }
            if (need_phone && !jtruth(ents, "_contact_asked")) {
                jset(ents, "_contact_asked", true);
                result.has_booking = true;
                result.booking_answer = booking_reply(
                    "ask_phone", lang, slot_text, label);
                return result;
            }
            if (need_name) {
                int name_asks = entities_get_int(ents, "_name_asks", 0);
                bool is_q = contains(message, "?") ||
                            starts_with(intent, "ask_") ||
                            intent == "new_query";
                if (name_asks < 2 && !is_q) {
                    jset(ents, "_name_asks", name_asks + 1);
                    jset(ents, "_name_asked", true);
                    result.has_booking = true;
                    result.booking_answer = booking_reply("ask_name", lang);
                    return result;
                }
            }
        }
    }

    // callback vague-answer handling
    if (jtruth(ents, "_lead_collect") &&
        jstr(ents, "lead_type") == "sales_manager_call" && !has_slot &&
        !contains(message, "?") && !starts_with(intent, "ask_") &&
        intent != "new_query") {
        bool vague = CALLBACK_VAGUE_RE.search(message) &&
                     !CALLBACK_TOPIC_RE.search(message);
        bool bare = intent == "acknowledgement" || intent == "thanks";
        if (vague || bare) {
            int asks = entities_get_int(ents, "_callback_asks", 0);
            if (date_txt.empty() && time_txt.empty() && vague &&
                !jtruth(ents, "_callback_day_asked")) {
                jset(ents, "_callback_day_asked", true);
                jset(ents, "_callback_asks", asks + 1);
                result.has_booking = true;
                result.booking_answer =
                    booking_reply("callback_another_day", lang);
                return result;
            }
            if (asks >= 1 || (vague && jtruth(ents, "_callback_day_asked"))) {
                jset(ents, "_lead_collect", false);
                jset(ents, "_callback_closed", true);
                result.has_booking = true;
                result.booking_answer =
                    booking_reply("callback_deferred", lang);
                return result;
            }
            jset(ents, "_callback_asks", asks + 1);
        }
    }

    // no slot yet and not a question: ask for the missing part
    if (!has_slot && !contains(message, "?") &&
        !starts_with(intent, "ask_") && intent != "new_query") {
        if (!date_txt.empty() && time_txt.empty()) {
            result.has_booking = true;
            result.booking_answer =
                booking_reply("ask_time", lang, "", label);
            return result;
        }
        if (!time_txt.empty() && date_txt.empty()) {
            result.has_booking = true;
            result.booking_answer =
                booking_reply("ask_day", lang, "", label);
            return result;
        }
        result.has_booking = true;
        result.booking_answer =
            booking_reply("ask_slot", lang, "", label);
        return result;
    }

    if (contact_pending || !has_slot || !vs.slot_confirmed) {
        std::string have_txt;
        {
            std::vector<std::string> have;
            if (!jstr(ents, "lead_name").empty())
                have.push_back("name " + jstr(ents, "lead_name"));
            if (!jstr(ents, "lead_phone").empty())
                have.push_back("phone " +
                               mask_phone(jstr(ents, "lead_phone")));
            std::string dd = !vs.preferred_visit_date_text.empty()
                                 ? vs.preferred_visit_date_text
                                 : jstr(ents, "lead_date");
            if (!vs.preferred_visit_date.empty())
                dd += " (" + vs.preferred_visit_date + ")";
            std::string td = !vs.preferred_visit_time.empty()
                                 ? vs.preferred_visit_time
                                 : jstr(ents, "lead_time");
            if (!dd.empty()) have.push_back("preferred date " + dd);
            if (!td.empty()) have.push_back("preferred time " + td);
            have_txt = have.empty() ? "nothing yet" : join(have, ", ");
        }
        result.note =
            "LEAD COLLECTION: you are collecting details for a " + label +
            ". Already have: " + have_txt + ". Still needed: " +
            join(missing, ", ") +
            ". Do NOT re-ask anything in 'Already have' and do NOT "
            "ask for phone verification. Preserve the exact date "
            "(never call a future Sunday 'aaj'). Ask ONLY for the "
            "next missing detail in one short, natural question. "
            "Never say the visit or call is booked - the team "
            "confirms it.";
        return result;
    }

    // slot confirmed and contact collected: persist the lead once
    jset(ents, "_lead_collect", false);
    jset(ents, "_lead_asked_confirm", false);
    jset(ents, "_slot_asked", false);
    jset(ents, "_contact_asked", false);
    jset(ents, "_name_asked", false);
    jset(ents, "_name_asks", 0);

    Lead lead;
    {
        std::vector<std::string> req_bits;
        if (jtruth(ents, "bhk"))
            req_bits.push_back(jstr(ents, "bhk") + " BHK");
        if (jtruth(ents, "family_size"))
            req_bits.push_back("family of " + jstr(ents, "family_size"));
        if (jtruth(ents, "location_pref"))
            req_bits.push_back(jstr(ents, "location_pref"));
        std::string purpose_src = jstr(ents, "purpose");
        if (purpose_src.empty()) purpose_src = state.customer_goal;
        static const std::map<std::string, std::string> PURPOSE = {
            {"family", "Self-use"}, {"investment", "Investment"}};
        std::string purpose = "Other";
        auto pit = PURPOSE.find(purpose_src);
        if (pit != PURPOSE.end()) purpose = pit->second;
        double budget = entities_get_double(ents, "budget_lakh", 0.0);
        lead.customer_name = jstr(ents, "lead_name");
        lead.phone = jstr(ents, "lead_phone");
        lead.lead_type = jstr(ents, "lead_type", "site_visit");
        lead.customer_purpose = purpose;
        if (budget > 0) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "Rs %glakh", budget);
            lead.budget = buf;
        }
        lead.property_requirement = join(req_bits, "; ");
        lead.preferred_date =
            !vs.preferred_visit_date.empty()
                ? vs.preferred_visit_date
                : (!jstr(ents, "lead_date_iso").empty()
                       ? jstr(ents, "lead_date_iso")
                       : (!jstr(ents, "lead_date").empty()
                              ? jstr(ents, "lead_date")
                              : (!vs.preferred_visit_date_text.empty()
                                     ? vs.preferred_visit_date_text
                                     : jstr(ents, "visit_when"))));
        lead.preferred_time =
            !jstr(ents, "lead_time").empty()
                ? jstr(ents, "lead_time")
                : vs.preferred_visit_time;
        lead.main_interest =
            !state.customer_goal.empty()
                ? state.customer_goal
                : (!state.customer_priorities.empty()
                       ? state.customer_priorities[0]
                       : "");
        lead.objections = join(state.objections, ", ");
        std::string summary = MemoryEngine::build_summary(state);
        lead.conversation_summary =
            summary.substr(0, std::min<size_t>(summary.size(), 500));
        lead.consent = jstr(ents, "lead_consent", "yes");
        lead.lead_status = "pending_confirmation";
        lead.session_id = state.session_id;
        lead.timezone = config.timezone;
        lead.booking_status = "pending_confirmation";
    }

    Lead saved;
    try {
        saved = leads->save(lead);
    } catch (const std::exception& e) {
        std::string what = e.what();
        if (what.find("invalid phone") != std::string::npos) {
            jset(ents, "_lead_collect", true);
            result.note =
                "LEAD COLLECTION: the phone number could not be "
                "validated. Ask the customer to share a valid 10-digit "
                "mobile number once more.";
            return result;
        }
        jset(ents, "lead_status", "save_failed");
        result.note =
            "LEAD SAVE FAILED: apologize briefly, say the team "
            "will reach out to confirm the " + label +
            " anyway, and close politely. Do NOT claim "
            "the details were saved.";
        return result;
    }

    jset(ents, "lead_id", saved.lead_id);
    jset(ents, "_lead_saved", true);
    std::string bk_status = apply_booking_result(vs, ents, saved);
    jset(ents, "visit_state", vs.to_dict());

    if (bk_status == "rejected") {
        jset(ents, "_lead_collect", true);
        result.note =
            "BOOKING REJECTED for " + date_txt + " " + time_txt + ". "
            "Explain politely that this slot is unavailable and ask "
            "for another preferred day or time.";
        return result;
    }
    if (bk_status == "confirmed") {
        if (jstr(ents, "lead_type") == "sales_manager_call")
            jset(ents, "_call_ended", true);
        result.has_lead = true;
        result.lead = lead_summary_dict(&saved);
        result.has_booking = true;
        result.booking_answer = booking_reply(
            "confirmed", lang, slot_text, label);
        return result;
    }
    std::string dup_note = saved.duplicate
                               ? " (an equivalent lead already existed and was updated)"
                               : "";
    bool is_cb = jstr(ents, "lead_type") == "sales_manager_call";
    if (is_cb) jset(ents, "_call_ended", true);
    result.has_lead = true;
    result.lead = lead_summary_dict(&saved);
    result.has_booking = true;
    result.booking_answer = booking_reply(
        is_cb ? "callback_done" : "saved", lang, slot_text, label,
        jstr(ents, "lead_name"));
    result.note = "LEAD SAVED" + dup_note + " (id " + saved.lead_id + ").";
    return result;
}

// ---------------- booking helpers ----------------

std::string ParkvilleAgent::apply_booking_result(
    SiteVisitState& vs, json& ents, const Lead& saved) {
    (void)saved;
    if (!booking_handler) {
        vs.request_status = "pending_confirmation";
        vs.confirmation_status = "pending_confirmation";
        jset(ents, "lead_status", "pending_confirmation");
        return "";
    }
    json res;
    try {
        res = booking_handler(vs, saved);
        if (!res.is_object()) res = json::object();
    } catch (...) {
        vs.request_status = "pending_confirmation";
        vs.confirmation_status = "pending_confirmation";
        jset(ents, "lead_status", "pending_confirmation");
        return "";
    }
    std::string status = jstr(res, "status");
    bool confirmed = jbool(res, "confirmed");
    if (confirmed || status == "confirmed") {
        vs.request_status = "confirmed";
        vs.confirmation_status = "confirmed";
        jset(ents, "lead_status", "confirmed");
        return "confirmed";
    }
    // explicit false or rejected
    if ((res.contains("confirmed") && res["confirmed"].is_boolean() &&
         !res["confirmed"].get<bool>()) ||
        status == "rejected") {
        vs.request_status = "rejected";
        vs.confirmation_status = "rejected";
        jset(ents, "lead_status", "rejected");
        return "rejected";
    }
    vs.request_status = "pending_confirmation";
    vs.confirmation_status = "pending_confirmation";
    jset(ents, "lead_status", "pending_confirmation");
    return "";
}

bool ParkvilleAgent::is_callback(const SessionState& state,
                                 const json* saved_lead) {
    const json& ents = state.entities;
    if (jstr(ents, "lead_type") == "sales_manager_call") return true;
    return saved_lead && saved_lead->is_object() &&
           jstr(*saved_lead, "lead_type") == "sales_manager_call";
}

bool ParkvilleAgent::has_active_visit(const SessionState& state,
                                      const json* saved_lead) {
    const json& ents = state.entities;
    SiteVisitState vs = SiteVisitState::from_dict(
        ents.value("visit_state", json()));
    return saved_lead != nullptr || jtruth(ents, "_lead_collect") ||
           jtruth(ents, "_lead_saved") || vs.visit_requested;
}

std::string ParkvilleAgent::slot_phrase(const std::string& date_txt,
                                        const std::string& time_txt) {
    std::string phrase;
    std::string d = trim(date_txt), tt = trim(time_txt);
    if (!d.empty() && !tt.empty()) phrase = d + " at " + tt;
    else phrase = d + tt;
    if (phrase.empty()) return "";
    phrase[0] = (char)std::toupper((unsigned char)phrase[0]);
    return phrase;
}

std::string ParkvilleAgent::booking_reply(
    const std::string& kind, const std::string& lang_in,
    const std::string& slot, const std::string& label_in,
    const std::string& name) const {
    static const std::map<std::string, std::map<std::string, std::string>>
    BOOKING_REPLIES = {
        {"confirm_slot", {{"english", "{slot} - have I got that right?"}, {"hinglish", "{slot} - kya yeh sahi hai?"}, {"hindi", "{slot} - क्या यह सही है?"}}},
        {"confirm_slot_details", {{"english", "Noted, thank you. Just to confirm - {slot} - have I got that right?"}, {"hinglish", "Note kar liya, dhanyavaad. Bas confirm karna hai - {slot} - kya yeh sahi hai?"}, {"hindi", "नोट कर लिया, धन्यवाद। बस पुष्टि करनी है - {slot} - क्या यह सही है?"}}},
        {"correct_slot", {{"english", "Sorry - which detail should I correct, the day or the time?"}, {"hinglish", "Maaf kijiye - kaunsa detail theek karna hai, din ya time?"}, {"hindi", "क्षमा करें - कौन सा विवरण सुधारना है, दिन या समय?"}}},
        {"ask_phone", {{"english", "Please share your 10-digit mobile number so I can note your {label} request."}, {"hinglish", "Kripya apna 10-digit mobile number share kar dijiye taaki main aapka {label} request note kar sakoon."}, {"hindi", "कृपया अपनी 10 अंकों की मोबाइल संख्या बताएं ताकि मैं आपका {label} अनुरोध दर्ज कर सकूँ।"}}},
        {"ask_name", {{"english", "May I have your name to note this request?"}, {"hinglish", "Kripya apna naam bata dijiye taaki main request note kar sakoon."}, {"hindi", "कृपया अपना नाम बताएं ताकि मैं अनुरोध दर्ज कर सकूँ।"}}},
        {"invalid_phone", {{"english", "I couldn't catch that number - please share your 10-digit mobile number."}, {"hinglish", "Number samajh nahi aaya - kripya apna 10-digit mobile number share kar dijiye."}, {"hindi", "नंबर समझ नहीं आया - कृपया अपनी 10 अंकों की मोबाइल संख्या बताएं।"}}},
        {"ask_slot", {{"english", "Sure - I've noted your {label} request. Which day and time would you prefer?"}, {"hinglish", "Bilkul! Main aapki {label} request note kar leta hoon. Aap kis din aur kis time {label} ke liye prefer karenge?"}, {"hindi", "ज़रूर! मैंने आपका {label} अनुरोध नोट कर लिया है। आप किस दिन और किस समय {label} के लिए पसंद करेंगे?"}}},
        {"ask_callback", {{"english", "No problem at all! I understand. When would be a better time for me to call you back - later today or tomorrow?"}, {"hinglish", "Koi baat nahi! Main samajh sakti hoon. Aapke liye call back karne ka better time kab hoga - aaj baad mein ya kal?"}, {"hindi", "कोई बात नहीं! मैं समझ सकती हूँ। आपके लिए कॉल बैक करने का बेहतर समय कब होगा - आज बाद में या कल?"}}},
        {"callback_another_day", {{"english", "No problem - is there another day that would work better for the callback?"}, {"hinglish", "Koi baat nahi - kya callback ke liye koi aur din better rahega?"}, {"hindi", "कोई बात नहीं - क्या कॉल बैक के लिए कोई और दिन बेहतर रहेगा?"}}},
        {"callback_deferred", {{"english", "No problem! I'll try reaching you again at a more convenient time."}, {"hinglish", "Koi baat nahi! Main aapko kisi aur convenient time par dubara call karne ki koshish karungi."}, {"hindi", "कोई बात नहीं! मैं आपको किसी और सुविधाजनक समय पर दोबारा कॉल करने की कोशिश करूँगी।"}}},
        {"slot_rejected", {{"english", "Sorry - {slot} is not available. What other day and time would work for the callback?"}, {"hinglish", "Maaf kijiye - {slot} available nahi hai. Callback ke liye koi aur din aur time batayein?"}, {"hindi", "क्षमा करें - {slot} उपलब्ध नहीं है। कॉल बैक के लिए कोई और दिन और समय बताएँ?"}}},
        {"ask_day", {{"english", "Which day would you prefer for your {label}?"}, {"hinglish", "Aap {label} ke liye kaunsa din prefer karenge?"}, {"hindi", "आप {label} के लिए कौन सा दिन पसंद करेंगे?"}}},
        {"ask_time", {{"english", "What time of day works for you - morning, afternoon or evening?"}, {"hinglish", "Aapko subah, dopahar ya shaam - kis time pasand hoga?"}, {"hindi", "आपको सुबह, दोपहर या शाम - किस समय पसंद होगा?"}}},
        {"saved", {{"english", "Thank you! I've noted your contact number and your preference for {slot}. Our sales team will check the availability and confirm your {label} - it stays pending their confirmation for now."}, {"hinglish", "Dhanyavaad! Maine aapka contact number aur {slot} ki preference note kar li hai. Hamari sales team availability check karke aapki {label} confirm karegi - abhi ye unki confirmation ke liye pending hai."}, {"hindi", "धन्यवाद! मैंने आपका संपर्क नंबर और {slot} की पसंद नोट कर ली है। हमारी सेल्स टीम उपलब्धता जाँचकर आपकी {label} की पुष्टि करेगी - अभी यह उनकी पुष्टि के लिए pending है।"}}},
        {"callback_done", {{"english", "{greet} I've noted your callback request for {slot}. Our sales team will contact you then - they'll confirm the exact slot. Thank you for your time. Have a lovely day. Goodbye!"}, {"hinglish", "{greet} Maine aapka callback request {slot} ke liye note kar liya hai. Hamari sales team aapko tab contact karegi - exact slot woh confirm karegi. Aapka time dene ke liye dhanyavaad. Have a lovely day. Goodbye!"}, {"hindi", "{greet} मैंने {slot} के लिए आपका कॉलबैक अनुरोध नोट कर लिया है। हमारी सेल्स टीम आपसे संपर्क करेगी - exact slot की पुष्टि वे करेंगी। आपके समय के लिए धन्यवाद। शुभ दिन! अलविदा!"}}},
        {"confirmed", {{"english", "Perfect - your {label} for {slot} is confirmed. The team will share the details shortly."}, {"hinglish", "Badhiya - {slot} ke liye aapki {label} confirm ho gayi hai. Team details share karegi."}, {"hindi", "बढ़िया - {slot} के लिए आपकी {label} कन्फर्म हो गई है। टीम विवरण साझा करेगी।"}}},
    };
    auto it = BOOKING_REPLIES.find(kind);
    const auto& table =
        it != BOOKING_REPLIES.end()
            ? it->second
            : BOOKING_REPLIES.at("confirm_slot");
    std::string lang = norm_lang(lang_in);
    std::string nm = trim(name);
    std::string shown;
    if (!nm.empty())
        shown = (char)std::toupper((unsigned char)nm[0]) + nm.substr(1);
    std::string greet =
        shown.empty() ? "Thank you!" : "Thank you, " + shown + "!";
    std::string tpl = tr(table, lang);
    return fmt(tpl, {{"slot", slot},
                     {"label", label_in.empty() ? "site visit" : label_in},
                     {"name", nm},
                     {"greet", greet}});
}

std::string ParkvilleAgent::visit_fallback(
    const SessionState& state, const std::string& lang_in,
    const json* saved_lead) {
    if (is_callback(state, saved_lead))
        return callback_fallback(state, lang_in, saved_lead);
    const json& ents = state.entities;
    SiteVisitState vs = SiteVisitState::from_dict(
        ents.value("visit_state", json()));
    std::string date_txt = !vs.preferred_visit_date_text.empty()
                               ? vs.preferred_visit_date_text
                               : jstr(ents, "lead_date");
    std::string time_txt = !vs.preferred_visit_time.empty()
                               ? vs.preferred_visit_time
                               : jstr(ents, "lead_time");
    std::string slot_txt;
    for (const std::string* p : {&date_txt, &time_txt})
        if (!p->empty()) {
            if (!slot_txt.empty()) slot_txt += " ";
            slot_txt += *p;
        }
    std::vector<std::string> missing = missing_lead_fields(state);
    std::string lang = norm_lang(lang_in);

    if (vs.confirmation_status == "confirmed") {
        if (lang == "hindi")
            return "बिल्कुल! " + slot_txt +
                   " के लिए आपकी साइट विज़िट कन्फर्म हो गई है।";
        if (lang == "hinglish")
            return "Bilkul! " + slot_txt +
                   " ke liye aapki site visit confirm ho gayi hai.";
        return "Your site visit for " + slot_txt + " is confirmed.";
    }
    if (vs.confirmation_status == "rejected") {
        if (lang == "hindi")
            return slot_txt +
                   " का स्लॉट उपलब्ध नहीं है। कृपया कोई अन्य "
                   "पसंदीदा दिन और समय बताएं।";
        if (lang == "hinglish")
            return "Maaf kijiye, " + slot_txt +
                   " ka slot available nahi hai. Kya aap koi aur din "
                   "aur time suggest karengi?";
        return "That " + slot_txt +
               " slot is unavailable. What other day and time would "
               "work for you?";
    }

    bool has_slot = !date_txt.empty() && !time_txt.empty();
    std::string slot_phr = slot_phrase(date_txt, time_txt);
    bool already_saved =
        saved_lead != nullptr || jtruth(ents, "_lead_saved") ||
        vs.request_status == "pending_confirmation";
    if (has_slot && !vs.slot_confirmed && !already_saved)
        return booking_reply("confirm_slot", lang, slot_phr);

    if (saved_lead != nullptr || jtruth(ents, "_lead_saved") ||
        vs.request_status == "pending_confirmation" ||
        (missing.empty() &&
         (vs.slot_confirmed || !ents.contains("visit_state")))) {
        std::string sv = slot_txt.empty() ? "your visit" : slot_txt;
        if (lang == "hindi")
            return "बिल्कुल! मैंने आपका संपर्क नंबर और " + sv +
                   " की पसंदीदा समय नोट कर लिया है। हमारी सेल्स टीम "
                   "उपलब्धता जाँचकर साइट विज़िट की पुष्टि करेगी - स्लॉट "
                   "अभी टीम पुष्टि के अधीन है।";
        if (lang == "hinglish")
            return "Bilkul! Maine aapka contact number aur " + sv +
                   " ki preferred timing note kar li hai. Hamari sales "
                   "team availability check karke site visit confirm "
                   "karegi - slot abhi team confirmation pending hai.";
        return "Thank you! I've noted your contact number and your "
               "preference for " + sv + ". Our sales team will check "
               "the availability and confirm your site visit - the "
               "slot is pending team confirmation for now.";
    }

    std::string nxt = missing.empty() ? "" : missing[0];
    if (nxt == "preferred time" && !date_txt.empty()) {
        if (lang == "hindi")
            return "जी बिल्कुल! " + date_txt +
                   " नोट कर लिया है। आप किस समय विज़िट करना पसंद करेंगी?";
        if (lang == "hinglish")
            return "Sure! " + date_txt +
                   " note kar leti hoon. Aap kis time prefer karengi?";
        return "Sure! I've noted " + date_txt + ". What time would you prefer?";
    }
    if (nxt == "preferred day" || nxt == "preferred day and time") {
        if (lang == "hindi")
            return "बिल्कुल! आपके लिए कौन सा दिन और समय सुविधाजनक रहेगा?";
        if (lang == "hinglish")
            return "Bilkul! Aapke liye kaunsa din aur time convenient rahega?";
        return "Certainly! Which day and time would work best for you?";
    }
    if (nxt == "phone") {
        std::string ack;
        if (!slot_txt.empty()) {
            if (lang == "hinglish")
                ack = slot_txt + " note kar liya hai. ";
            else if (lang == "english")
                ack = "I've noted " + slot_txt + ". ";
            else
                ack = slot_txt + " नोट कर लिया है। ";
        }
        if (lang == "hindi")
            return ack +
                   "अनुरोध सबमिट करने के लिए कृपया अपना 10 अंकों का "
                   "मोबाइल नंबर बताएं।";
        if (lang == "hinglish")
            return ack +
                   "Request note karne ke liye apna 10-digit mobile "
                   "number share kar dijiye.";
        return ack +
               "Please share your 10-digit mobile number so I can "
               "note your request.";
    }
    std::string ack;
    if (!slot_txt.empty()) {
        if (lang == "hinglish")
            ack = slot_txt + " note kar liya hai. ";
        else if (lang == "english")
            ack = "I've noted " + slot_txt + ". ";
        else
            ack = slot_txt + " नोट कर लिया है। ";
    }
    if (lang == "hindi")
        return ack + "कृपया अपना नाम बताएं ताकि मैं अनुरोध दर्ज कर सकूँ।";
    if (lang == "hinglish")
        return ack +
               "Kripya apna naam bata dijiye taaki main request note "
               "kar sakoon.";
    return ack + "May I have your name to note this request?";
}

std::string ParkvilleAgent::callback_fallback(
    const SessionState& state, const std::string& lang_in,
    const json* saved_lead) {
    (void)saved_lead;
    const json& ents = state.entities;
    SiteVisitState vs = SiteVisitState::from_dict(
        ents.value("visit_state", json()));
    std::string date_txt = !vs.preferred_visit_date_text.empty()
                               ? vs.preferred_visit_date_text
                               : jstr(ents, "lead_date");
    std::string time_txt = !vs.preferred_visit_time.empty()
                               ? vs.preferred_visit_time
                               : jstr(ents, "lead_time");
    std::string slot_txt;
    for (const std::string* p : {&date_txt, &time_txt})
        if (!p->empty()) {
            if (!slot_txt.empty()) slot_txt += " ";
            slot_txt += *p;
        }
    std::string slot_phr = slot_phrase(date_txt, time_txt);
    std::string lang = norm_lang(lang_in);

    if (vs.confirmation_status == "confirmed")
        return booking_reply("confirmed", lang, slot_phr, "callback");
    if (vs.confirmation_status == "rejected")
        return booking_reply("slot_rejected", lang, slot_phr);

    bool has_slot = !date_txt.empty() && !time_txt.empty();
    bool already_saved =
        saved_lead != nullptr || jtruth(ents, "_lead_saved") ||
        vs.request_status == "pending_confirmation";
    if (has_slot && !vs.slot_confirmed && !already_saved)
        return booking_reply("confirm_slot", lang, slot_phr);
    if (already_saved || vs.request_status == "pending_confirmation")
        return booking_reply("saved", lang, slot_phr, "callback");

    if (!has_slot) {
        if (!date_txt.empty() && time_txt.empty())
            return booking_reply("ask_time", lang);
        if (!time_txt.empty() && date_txt.empty())
            return booking_reply("ask_day", lang);
        return booking_reply("ask_slot", lang, "", "callback");
    }
    if (jstr(ents, "lead_phone").empty() && vs.customer_contact.empty())
        return booking_reply("ask_phone", lang, slot_phr, "callback");
    return booking_reply("ask_name", lang);
}

// ---------------- fallbacks / templates ----------------

std::string ParkvilleAgent::session_lang(const SessionState& state,
                                         const std::string& message) {
    std::string lang = jstr(state.entities, "reply_lang");
    if (lang == "english" || lang == "hinglish" || lang == "hindi")
        return lang;
    return detect_reply_language(message);
}

std::string ParkvilleAgent::contextual_fallback(
    const SessionState& state, const std::string& intent) {
    std::string lang = session_lang(state);
    if (intent == "unknown") {
        std::string topic = state.last_topic;
        std::string label = !topic.empty()
                                ? TOPIC_LABELS.count(topic)
                                      ? TOPIC_LABELS.at(topic)
                                      : "what we were discussing"
                                : "Parkville";
        return fmt(tr(AMBIGUOUS_REPLY, lang),
                   {{"topic", label}});
    }
    if (!question_like_intent(intent) && has_active_visit(state, nullptr))
        return visit_fallback(state, lang);
    auto it = INTENT_CATEGORY.find(intent);
    std::string topic = it != INTENT_CATEGORY.end() ? it->second
                                                  : state.last_topic;
    if (!topic.empty()) {
        std::string label = TOPIC_LABELS.count(topic)
                                ? TOPIC_LABELS.at(topic)
                                : "what we were discussing";
        return fmt(tr(FALLBACK_TOPIC_REPLY, lang),
                   {{"topic", label}});
    }
    return config.fallback_message;
}

std::pair<std::string, std::string> ParkvilleAgent::turn_fallback(
    SessionState& state, const AgentDecision& decision,
    const json* saved_lead) {
    const std::string& intent = decision.intent;
    if (question_like_intent(intent))
        return {contextual_fallback(state, intent), "fallback"};
    if (has_active_visit(state, saved_lead))
        return {visit_fallback(state, session_lang(state), saved_lead),
                "visit_fallback"};
    return {contextual_fallback(state, intent), "fallback"};
}

bool ParkvilleAgent::question_like_intent(const std::string& intent) {
    static const std::set<std::string> Q = {
        "general_question", "new_query", "clarification", "unknown"};
    return Q.count(intent) ||
           (starts_with(intent, "ask_") && intent != "ask_booking");
}

std::optional<std::string> ParkvilleAgent::template_reply(
    const std::string& message, const AgentDecision& decision,
    SessionState& state) {
    std::string lang = session_lang(state, message);
    const std::string& intent = decision.intent;
    if (intent == "unknown" && !decision.knowledge_required) {
        std::string topic = state.last_topic;
        std::string label = !topic.empty()
                                ? TOPIC_LABELS.count(topic)
                                      ? TOPIC_LABELS.at(topic)
                                      : "what we were discussing"
                                : "Parkville";
        return fmt(tr(AMBIGUOUS_REPLY, lang),
                   {{"topic", label}});
    }
    if (intent == "greeting") {
        bool has_user = false;
        for (const auto& tt : state.history)
            if (tt.role == "user" && !trim(tt.content).empty()) {
                has_user = true;
                break;
            }
        if (!has_user)
            return LOCALIZED_GREETING.count(lang)
                       ? LOCALIZED_GREETING.at(lang)
                       : config.greeting_message;
        if (state.pending_goal == "resume_conversation")
            return tr(RESUME_GREETING, lang);
        return tr(GREETING_STAGE_REPLY, lang);
    }
    // saved callback request + bare ack -> natural close
    if (jtruth(state.entities, "_lead_saved") &&
        jstr(state.entities, "lead_type") == "sales_manager_call" &&
        (intent == "acknowledgement" || intent == "thanks" ||
         intent == "goodbye" || intent == "continuation")) {
        jset(state.entities, "_call_ended", true);
        std::string when = jstr(state.entities, "visit_when");
        if (when.empty()) {
            std::string d = jstr(state.entities, "lead_date");
            std::string tt = jstr(state.entities, "lead_time");
            when = d;
            if (!tt.empty()) {
                if (!when.empty()) when += " ";
                when += tt;
            }
            when = trim(when);
        }
        if (when.empty()) when = "your preferred time";
        std::string name = trim(jstr(state.entities, "lead_name"));
        std::string greet =
            name.empty() ? "Thank you!"
                         : "Thank you, " +
                               (char)std::toupper((unsigned char)name[0]) +
                               name.substr(1) + "!";
        return fmt(tr(CALLBACK_GOODBYE, lang),
                   {{"when", when}, {"greet", greet}});
    }
    if (intent == "thanks") {
        auto it = LOCALIZED_THANKS.find(lang);
        return it != LOCALIZED_THANKS.end()
                   ? it->second
                   : config.thanks_message;
    }
    if (intent == "goodbye") {
        std::string when = jstr(state.entities, "visit_when");
        if (!when.empty())
            return fmt(tr(GOODBYE_VISIT_REPLY, lang),
                       {{"when", when}});
        if (state.pending_goal == "confirm_visit_slot")
            return tr(GOODBYE_PENDING_REPLY, lang);
        auto it = LOCALIZED_THANKS.find(lang);
        return it != LOCALIZED_THANKS.end()
                   ? it->second
                   : config.thanks_message;
    }
    if (intent == "busy") return tr(BUSY_REPLY, lang);
    if (intent == "acknowledgement") {
        if (jtruth(state.entities, "_lead_collect")) return std::nullopt;
        if (jtruth(state.entities, "_call_session")) {
            std::string beat = call_beat(lang, state);
            if (!beat.empty()) return beat;
        }
        for (auto it = state.history.rbegin(); it != state.history.rend();
             ++it) {
            if (it->role == "assistant" && !trim(it->content).empty()) {
                if (contains(it->content, "?")) return std::nullopt;
                break;
            }
        }
        if (state.stage != "" && state.stage != "opening" &&
            state.stage != "closed" ||
            jtruth(state.entities, "_intro_delivered") ||
            jtruth(state.entities, "_call_flow_done"))
            return std::nullopt;
        std::string ack = tr(ACK_REPLY, lang);
        // rstrip " -" then add "."
        while (!ack.empty() && (ack.back() == ' ' || ack.back() == '-'))
            ack.pop_back();
        return ack + ".";
    }
    if (intent == "not_interested")
        return tr(NOT_INTERESTED_REPLY, lang);
    if (intent == "not_homeowner")
        return tr(NOT_HOMEOWNER_REPLY, lang);
    if (intent == "permission_granted") {
        std::string beat = call_beat(lang, state);
        if (!beat.empty()) return beat;
        std::string intro = intro_pitch(lang, &state);
        if (!intro.empty()) {
            jset(state.entities, "_call_flow_done", true);
            return intro;
        }
    }
    if (intent == "continuation" &&
        jstr(decision.entities, "followup") == "next_step") {
        bool interested = state.site_visit_interest ||
                          state.stage == "visit_cta" ||
                          state.stage == "conversion" ||
                          state.stage == "callback";
        if (lang == "hindi") {
            if (interested)
                return "अगला कदम एक छोटी सी साइट विज़िट है - आप "
                       "SmartFit लेआउट और टाउनशिप को खुद देख सकेंगी "
                       "और हमारी टीम बाकी सवालों के जवाब दे देगी। "
                       "क्या इस हफ्ते विज़िट कर सकती हैं?";
            return "अब से दो आसान रास्ते हैं: साइट विज़िट करके फ्लैट "
                   "और टाउनशिप खुद देखना, या हमारी सेल्स मैनेजर से "
                   "एक छोटी सी कॉल पर सटीक कीमत जानना। कौन सा "
                   "उपाय बेहतर रहेगा?";
        }
        if (lang == "hinglish") {
            if (interested)
                return "Agla kadam ek chhoti si site visit hai - "
                       "aap SmartFit layout aur township ko khud "
                       "dekh sakengi aur hamari team baaki sawaalon "
                       "ke jawab de degi. Kya is hafte visit kar "
                       "sakti hain?";
            return "Ab se do aasaan raaste hain: site visit karke "
                   "flat aur township khud dekhna, ya hamari sales "
                   "manager se ek chhoti si call par exact pricing "
                   "jaanna. Kaunsa option aapke liye better rahega?";
        }
        if (interested)
            return "The best next step is a short site visit - "
                   "you'd see the SmartFit layout and the township "
                   "firsthand, and our team can answer anything "
                   "else. Would a visit this week work for you?";
        return "Two easy options from here: a site visit to "
               "experience the flat and township firsthand, or a "
               "quick call with our Sales Manager for exact "
               "pricing. Which would work better for you?";
    }
    return std::nullopt;
}

std::vector<std::string> ParkvilleAgent::aux_stage_guidance(
    const SessionState& state, const Perception& p,
    const std::string& stage, bool is_qa) {
    std::vector<std::string> keys;
    bool is_call = jtruth(state.entities, "_call_session");
    bool flow_pending = jtruth(state.entities, "_call_flow_total") &&
                        !jtruth(state.entities, "_call_flow_done");
    bool pending_perm = is_call &&
                        (state.call_permission != "granted" || flow_pending);
    if (pending_perm) keys.push_back("permission_handling");
    if ((stage == "discovery" || stage == "qualification" ||
         stage == "value_build" || stage == "presentation") &&
        (!is_qa || pending_perm))
        keys.push_back("engagement");
    if (p.signal &&
        (p.signal->name == "family_discussion" ||
         p.signal->name == "comparing" || p.signal->name == "hesitation"))
        keys.push_back("follow_up");
    return keys;
}

std::string ParkvilleAgent::pending_goal(
    const AgentDecision& decision) const {
    static const std::map<std::string, std::string> M = {
        {"busy", "resume_conversation"},
        {"send_details", "customer_reviewing_details"},
        {"wants_callback", "offer_sales_manager_call"},
        {"visit_interest", "confirm_visit_slot"},
        {"team_confirm", "await_team_confirmation"},
        {"hesitation", "reassure_and_offer_options"},
        {"price_objection", "address_budget_concern"},
    };
    auto it = M.find(decision.intent);
    return it != M.end() ? it->second : "";
}

std::string ParkvilleAgent::turn_signal(
    const AgentDecision& decision, const Perception& p) {
    if (decision.intent == "soft_rejection") return "soft_rejection";
    return p.signal ? p.signal->name : "";
}

AgentReply ParkvilleAgent::start_conversation(
    const std::string& session_id_in) {
    json timings = json::object();
    auto t0 = Clock::now();
    std::string session_id = session_id_in;
    if (session_id.empty()) session_id = new_session_id();
    SessionState& state = memory->load(session_id);
    timings["memory_ms"] = round1(ms_since(t0));
    bool engaged = false;
    for (const auto& tt : state.history)
        if (tt.role == "user" && !trim(tt.content).empty()) {
            engaged = true;
            break;
        }
    if (engaged) return respond(session_id, "hi");
    AgentDecision decision;
    decision.intent = "proactive_opening";
    decision.goal = "continue_sales_flow";
    decision.conversation_stage = "opening";
    decision.response_strategy = "greet";
    timings["total_ms"] = round1(ms_since(t0));
    return finish(state, session_id, "", decision, "opening",
                  config.proactive_opening, "", std::nullopt, {}, {},
                  "template", timings, t0);
}

void ParkvilleAgent::remember_questions(SessionState& state,
                                        const std::string& answer) {
    std::vector<std::string> asked =
        jstrlist(state.entities, "_asked_questions");
    std::set<std::string> seen;
    for (const auto& q : asked) seen.insert(norm_question_key(q));
    std::string s = answer;
    for (std::sregex_iterator it(std::cbegin(s), std::cend(s), Q_SENT_RE), end;
         it != end; ++it) {
        std::string q = trim(it->str());
        std::string key = norm_question_key(q);
        if (!q.empty() && !key.empty() && !seen.count(key)) {
            asked.push_back(q);
            seen.insert(key);
        }
    }
    if (!asked.empty()) {
        if (asked.size() > 8)
            asked.erase(asked.begin(), asked.end() - 8);
        json arr = json::array();
        for (const auto& q : asked) arr.push_back(q);
        jset(state.entities, "_asked_questions", arr);
    }
}

AgentReply ParkvilleAgent::finish(
    SessionState& state, const std::string& session_id,
    const std::string& message, const AgentDecision& decision,
    const std::string& stage, const std::string& answer,
    const std::string& topic,
    const std::optional<std::string>& pending_goal_,
    const std::vector<std::string>& shared_ids,
    const std::vector<std::string>& interests,
    const std::string& engine, const json& timings_in,
    std::chrono::steady_clock::time_point started,
    const std::string& asked_followup,
    const std::string& signal_name, const json* lead) {
    json& ents = state.entities;
    std::vector<std::string> stated =
        jstrlist(decision.entities, "stated_interests");
    if (!stated.empty()) {
        std::set<std::string> prev;
        for (const auto& s : jstrlist(ents, "stated_interests"))
            prev.insert(s);
        for (const auto& s : stated) prev.insert(s);
        json arr = json::array();
        for (const auto& s : prev) arr.push_back(s);
        jset(ents, "stated_interests", arr);
    }
    remember_questions(state, answer);
    const std::string* pg_ptr =
        pending_goal_.has_value() ? &*pending_goal_ : nullptr;
    const std::string* stage_ptr = &stage;
    const std::vector<std::string>* shared_ptr =
        shared_ids.empty() ? nullptr : &shared_ids;
    const std::vector<std::string>* interests_ptr =
        interests.empty() ? nullptr : &interests;
    state = memory->record_turn(
        state, message, answer, decision.intent, topic, pg_ptr, stage_ptr,
        shared_ptr, interests_ptr, asked_followup, signal_name,
        config.summary_threshold, config.summary_keep);
    double latency =
        started == std::chrono::steady_clock::time_point{}
            ? 0.0
            : ms_since(started);
    json timings = timings_in.is_object() ? timings_in : json::object();
    timings["total_ms"] = round1(latency);
    AgentReply r;
    r.answer = answer;
    r.session_id = session_id;
    r.intent = decision.intent;
    r.stage = state.stage;
    r.decision = decision.to_dict();
    r.engine = engine;
    r.latency_ms = jnum(timings, "total_ms");
    r.timings = timings;
    r.interests = interests;
    r.lead = lead ? *lead : json();
    return r;
}

}  // namespace pk
