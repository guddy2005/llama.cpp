#include "sales_engine.h"

#include "util.h"

#include <algorithm>

namespace pk {
namespace {

// Signal types checked in priority order (ported verbatim).
const char* SIGNAL_ORDER[] = {
    "not_interested", "pause", "bare_no", "busy", "wants_callback",
    "wants_human", "send_details", "team_confirm", "comparing",
    "exploring", "family_discussion", "location_objection",
    "value_objection", "price_objection", "trust_objection",
    "investment_objection", "hesitation", "visit_interest",
};
const size_t SIGNAL_ORDER_COUNT = sizeof(SIGNAL_ORDER) / sizeof(SIGNAL_ORDER[0]);

// Question-intent patterns. Python uses (?<![Devanagari]) lookbehind which
// ECMAScript lacks; the lookbehind only prevents mid-word Devanagari
// matches, so the Devanagari alternatives are kept verbatim (slightly
// more permissive at cluster boundaries - documented limitation).
std::map<std::string, std::string> question_intent_patterns() {
    return {
        {"ask_price",
         "\\b(price|cost|kitna|kitne|kitni|rate|rates|pricing|dama|keemat)\\w*\\b"
         "|(कीमत|दाम|प्राइस)"},
        {"ask_location",
         "\\b(where|location|kahan|kidhar|address|area|pata|distance|reach"
         "|connect\\w*|commut\\w*|transport\\w*|metro\\b|highway|airport|corridor"
         "|compan(?:y|ies)|mncs?|firms?)\\w*\\b"
         "|(कहाँ|कहां|किधर|पता|लोकेशन|दूरी|कनेक्टिविटी)"},
        {"ask_amenities",
         "(amenit\\w*|facilit\\w*|club\\w*|gym\\w*|pool\\w*|swim\\w*|games?\\b"
         "|play area|sports?\\w*|golf|garden\\w*|clubhouse"
         "|kya\\s+kya|what\\s+all|what'?s\\s+there|what\\s+is\\s+there"
         "|what\\s+facilit\\w*|kya\\s+cheez\\w*"
         "|(सुविधा|अमेनिटी|जिम|पूल))"},
        {"ask_schools",
         "(school\\w*|college\\w*|education|curriculum|cbse|orchids|thriveni"
         "|(स्कूल|कॉलेज|शिक्षा))"},
        {"ask_hospital",
         "(hospital\\w*|clinic\\w*|doctor\\w*|medical|healthcare|parvathy"
         "|(अस्पताल|क्लिनिक|डॉक्टर))"},
        {"ask_booking",
         "\\b(book\\w*|booking\\w*|reserve\\w*|reservation\\w*|site visit|visit\\w*"
         "|tour\\w*|appointment\\w*|register\\w*)\\b"
         "|(बुकिंग|बुक|विज़िट|टूर)"},
        {"ask_investment",
         "\\b(invest\\w*|investment|roi|returns?|appreciation|rental|yield"
         "|rent|rents|renting|rentable|kiraya|kiraye|good buy)\\w*\\b"
         "|(निवेश|रिटर्न|यील्ड|किराया)"},
        {"ask_size",
         "(size|sq\\s?ft|sqft|carpet|saleable|how big|1070"
         "|(कितना बड़ा|स्क्वायर|स्पेस|साइज|साइज़|लेआउट|बालकनी))"},
        {"ask_vastu", "\\b(vastu)\\w*\\b|(वास्तु)"},
        {"ask_project_status",
         "\\b(phase|possession|ready|rera|construction|status|launch)\\w*\\b"
         "|(प्रोजेक्शन|पज़ेशन|रेरा|फेज|निर्माण)"},
        {"ask_minmax",
         "\\b(minmax|min max|philosophy|smartfit|smart fit|design)\\w*\\b"
         "|(मिनमैक्स|स्मार्टफिट|डिज़ाइन)"},
        {"ask_family",
         "\\b(famil\\w*|bachch\\w*|bacch\\w*|children|kids?|ghar)\\b"
         "|\\b(suitable|fit|good|best|perfect|right)\\s+for\\s+(family|us|me)\\b"
         "|(परिवार|फैमिली|बच्चों|बच्चे)"},
    };
}

}  // namespace

SalesEngine::SalesEngine(const std::string& script_path) {
    script_ = json::parse(read_file(script_path));
    if (script_.contains("signals") && script_["signals"].is_object()) {
        for (auto it = script_["signals"].begin(); it != script_["signals"].end(); ++it) {
            const std::string& name = it.key();
            auto& cfg = it.value();
            std::vector<Regex> pats;
            if (cfg.contains("patterns") && cfg["patterns"].is_array())
                for (const auto& p : cfg["patterns"])
                    if (p.is_string()) pats.emplace_back(p.get<std::string>(), true);
            compiled_[name] = std::move(pats);
        }
    }
    for (const auto& kv : question_intent_patterns())
        question_intents_[kv.first] = Regex(kv.second, true);
}

std::unique_ptr<SalesSignal> SalesEngine::detect_signal(
    const std::string& text) const {
    std::string lowered = to_lower(text);
    for (size_t i = 0; i < SIGNAL_ORDER_COUNT; ++i) {
        const std::string name = SIGNAL_ORDER[i];
        auto it = compiled_.find(name);
        if (it == compiled_.end()) continue;
        for (const auto& pat : it->second)
            if (pat.search(lowered)) {
                auto sig = std::make_unique<SalesSignal>();
                sig->name = name;
                sig->guidance = script_["signals"][name].value("guidance", "");
                return sig;
            }
    }
    return nullptr;
}

std::string SalesEngine::detect_question_intent(const std::string& text) const {
    auto intents = detect_question_intents(text);
    return intents.empty() ? "" : intents[0];
}

std::vector<std::string> SalesEngine::detect_question_intents(
    const std::string& text) const {
    // all matching categories, strongest (longest) match first
    std::vector<std::pair<long, std::string>> matches;
    std::string low = to_lower(text);
    for (const auto& kv : question_intents_) {
        std::smatch m;
        if (kv.second.search(low, &m))
            matches.emplace_back((long)m.length(), kv.first);
    }
    std::sort(matches.begin(), matches.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> out;
    for (const auto& p : matches) out.push_back(p.second);
    return out;
}

std::vector<std::string> SalesEngine::ordered_question_intents(
    const std::string& text) const {
    std::string low = to_lower(text);
    std::vector<std::pair<long, std::string>> hits;
    for (const auto& kv : question_intents_) {
        std::smatch m;
        if (kv.second.search(low, &m))
            hits.emplace_back((long)m.position(), kv.first);
    }
    std::sort(hits.begin(), hits.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> out;
    for (const auto& p : hits) out.push_back(p.second);
    return out;
}

std::string SalesEngine::stage_guidance(const std::string& stage) const {
    if (script_.contains("stages") && script_["stages"].is_object()) {
        auto it = script_["stages"].find(stage);
        if (it != script_["stages"].end() && it->is_string())
            return it->get<std::string>();
    }
    return "";
}

std::string SalesEngine::guidance_for(const SalesSignal* signal,
                                      const std::string& stage,
                                      bool compact) const {
    std::vector<std::string> parts;
    if (!compact) {
        std::string obj = script_.value("objective", "");
        if (!obj.empty()) parts.push_back(obj);
    }
    if (script_.contains("data_conflicts") &&
        script_["data_conflicts"].is_array())
        for (const auto& c : script_["data_conflicts"])
            if (c.is_string())
                parts.push_back("Data note: " + c.get<std::string>());
    if (!compact) {
        std::string st = stage_guidance(stage);
        if (!st.empty())
            parts.push_back("Current stage (" + stage + "): " + st);
    }
    if (signal)
        parts.push_back("Customer signal (" + signal->name + "): " +
                        signal->guidance);
    std::vector<std::string> nz;
    for (const auto& p : parts) if (!p.empty()) nz.push_back(p);
    return join(nz, "\n");
}

std::string SalesEngine::verified_claims() const {
    std::vector<std::string> lines;
    if (script_.contains("verified_claims") &&
        script_["verified_claims"].is_array())
        for (const auto& c : script_["verified_claims"])
            if (c.is_string()) lines.push_back("- " + c.get<std::string>());
    return join(lines, "\n");
}

}  // namespace pk
