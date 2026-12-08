#include "personalization.h"

#include "util.h"

namespace pk {

namespace {
std::string jstr_get(const json& j, const char* key) {
    if (j.is_object() && j.contains(key) && j[key].is_string())
        return j[key].get<std::string>();
    return "";
}
std::set<std::string> str_set(const std::vector<std::string>& v) {
    return std::set<std::string>(v.begin(), v.end());
}
}  // namespace

std::string PersonalizationEngine::personalize(
    const SessionState& state, const AgentDecision& decision,
    const Perception& p, const std::set<std::string>& covered) const {

    std::vector<std::string> parts;
    std::set<std::string> prefs(state.preferences.begin(),
                                state.preferences.end());
    const std::string& intent = decision.intent;
    bool is_qa = starts_with(intent, "ask_") ||
                 intent == "general_question" || intent == "new_query";

    std::string priority = jstr_get(decision.entities, "priority_choice");
    if (priority.empty()) priority = state.primary_buying_priority;
    if (priority.empty()) {
        if (intent == "ask_size") priority = "space";
        else if (intent == "ask_location" || intent == "location_objection")
            priority = "location";
        else if (intent == "ask_investment" || prefs.count("investment"))
            priority = "investment";
    }

    std::string sw = jstr_get(decision.entities, "priority_switch");
    if (!sw.empty())
        parts.push_back("PRIORITY SHIFT (" + sw + "): customer explicitly "
                        "updated their primary buying priority; adapt "
                        "immediately to the new priority while retaining "
                        "prior context.");

    if (priority == "space") {
        parts.push_back(
            "PRIORITY (SPACE): sell via PRIORITY -> VERIFIED FACT -> "
            "PRACTICAL BENEFIT -> relevant next step. Highlight 1070 sq ft 2-BHK "
            "SmartFit ergonomic layout, cross-ventilated rooms, and "
            "spacious balconies; explain layout efficiency and airflow, "
            "and suggest experiencing the flat layout in person. Do "
            "not pivot unprompted to investment or location.");
    } else if (priority == "location") {
        parts.push_back(
            "PRIORITY (LOCATION): sell via PRIORITY -> VERIFIED FACT -> "
            "PRACTICAL BENEFIT -> relevant next step. Highlight 360-acre "
            "Hiranandani Parks in Oragadam (100+ MNCs/auto hub) plus "
            "in-township CBSE schools and Parvathy Hospital; clarify "
            "commute, workplace, connectivity, or family convenience, "
            "and suggest visiting to see the township surroundings.");
    } else if (priority == "investment" || intent == "ask_investment" ||
               prefs.count("investment")) {
        parts.push_back(
            "PRIORITY (INVESTMENT): sell via PRIORITY -> VERIFIED FACT -> "
            "PRACTICAL BENEFIT -> relevant next step. Use Rs 65L+taxes entry "
            "price (team confirms exact price), 1070 sq ft SmartFit, "
            "360-acre township, Oragadam corporate/industrial hub, "
            "and township schools/hospital/clubhouse to explain "
            "practical buyer/rental demand; never guarantee returns, "
            "appreciation, or yields and never ask timeline too early.");
    }

    // purpose-driven sales narrative
    auto stated = str_set(entities_get_str_list(state.entities, "stated_interests"));
    std::string purpose = state.buying_purpose;
    if (purpose == "both" || (stated.count("family") && stated.count("investment"))) {
        parts.push_back(
            "PURPOSE (FAMILY + INVESTMENT): the customer wants both a "
            "family home and investment value - weave both into ONE "
            "natural explanation, never make them choose. Family "
            "side: 1070 sq ft SmartFit 2-BHK layout, cross-ventilated "
            "rooms, in-township CBSE schools, Parvathy Hospital, kids' "
            "play areas. Investment side: Oragadam's 100+ MNC and "
            "auto/industrial hub creates genuine renter and buyer "
            "demand, and the established 360-acre township makes it "
            "livable rather than speculative. Discuss rental "
            "potential as demand factors only - never quote yields, "
            "occupancy or appreciation.");
    } else if (purpose == "investment" ||
               (stated.size() == 1 && stated.count("investment"))) {
        parts.push_back(
            "PURPOSE (INVESTMENT): anchor the narrative on Oragadam's "
            "verified corporate and industrial ecosystem (100+ MNCs, "
            "auto hub) creating real renter and buyer demand, the "
            "360-acre established Hiranandani Parks township for "
            "liveability, and 1070 sq ft SmartFit quality at the "
            "Rs 65L+taxes entry price (team confirms exact). Frame "
            "rental interest as demand factors - never quote yields, "
            "occupancy rates or guaranteed appreciation.");
    } else if (purpose == "family_home" || purpose == "self_use" ||
               (stated.size() == 1 && stated.count("family"))) {
        parts.push_back(
            "PURPOSE (FAMILY HOME): this is a home for their family - "
            "lead with the 1070 sq ft SmartFit 2-BHK (ergonomic "
            "layout, cross-ventilated rooms, spacious balconies), "
            "then the lived-in benefits: in-township CBSE schools, "
            "Parvathy Hospital, kids' play areas, gardens and the "
            "clubhouse. Connect each feature to daily family routine "
            "rather than listing features.");
    } else if (purpose.empty() && stated.empty() && !is_qa) {
        parts.push_back(
            "PURPOSE UNKNOWN: do not assume family or investment. "
            "You may gently explore which fits them - at most one "
            "light question, and only when it genuinely advances "
            "the conversation.");
    }

    std::vector<std::string> secondary;
    for (const auto& s : state.secondary_interests)
        if (!s.empty() && s != priority) secondary.push_back(s);
    if (!priority.empty() && !secondary.empty() && !is_qa)
        parts.push_back("Secondary interests noted: " + join(secondary, ", ") +
                        ". Keep primary selling anchored on " + priority + ".");

    if (intent == "ask_family" || prefs.count("family") ||
        prefs.count("education") || prefs.count("healthcare"))
        parts.push_back(
            "Family-oriented customer: emphasize schools, hospital, "
            "kids' play areas, gardens and community living.");
    if (prefs.count("first_time_buyer"))
        parts.push_back(
            "First-time buyer: keep language simple and reassuring, "
            "explain jargon like SmartFit and MinMax briefly.");
    if (entities_get_int(state.entities, "bhk"))
        parts.push_back(
            "Customer is considering a " +
            std::to_string(entities_get_int(state.entities, "bhk")) +
            " BHK; keep the focus on 2 BHK SmartFit unless they ask otherwise.");
    if (entities_get_double(state.entities, "budget_lakh") != 0.0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "Stated budget around Rs %.6g lakh: "
                      "quote only verified pricing and do not push premium "
                      "positioning.",
                      entities_get_double(state.entities, "budget_lakh"));
        parts.push_back(buf);
    }
    if (!entities_get_str(state.entities, "timeline").empty())
        parts.push_back("Customer already stated timeline (" +
                        entities_get_str(state.entities, "timeline") +
                        "): do not ask for timeline again.");
    if (entities_get_int(state.entities, "family_size"))
        parts.push_back("Family of about " +
                        std::to_string(entities_get_int(state.entities, "family_size")) +
                        " people: relate benefits to their living needs, "
                        "not just features.");
    if (!entities_get_str(state.entities, "visit_when").empty())
        parts.push_back(
            "Customer's preferred site-visit time: " +
            entities_get_str(state.entities, "visit_when") +
            ". Treat it as a REQUEST pending team confirmation, never "
            "as a booked slot.");
    if (!entities_get_str(state.entities, "location_pref").empty())
        parts.push_back(
            "Customer cares about location/connectivity: lead with "
            "access, roads, airport/metro proximity and township "
            "connectivity before other features.");
    if (!state.objections.empty())
        parts.push_back("Customer raised concerns (" +
                        join(state.objections, ", ") +
                        "): acknowledge them gently; do not repeat the same pitch.");
    if (!state.unresolved_concerns.empty() && !is_qa)
        parts.push_back("Unresolved concerns: " +
                        join(state.unresolved_concerns, ", ") +
                        ". Address them with verified value before pushing ahead.");
    if (p.sentiment == "negative" && state.objections.empty())
        parts.push_back(
            "Customer sounds hesitant: be extra gentle and factual, "
            "avoid hard selling.");

    if ((!state.benefits_already_explained.empty()) &&
        (!is_qa || intent == "ask_investment" || intent == "ask_size"))
        parts.push_back("Benefits already covered: " +
                        join(state.benefits_already_explained, ", ") +
                        ". Build with fresh relevant benefits rather than repeating verbatim.");

    if (!covered.empty()) {
        std::vector<std::string> cov(covered.begin(), covered.end());
        parts.push_back("Already explained: " + join(cov, ", ") +
                        ". Do NOT repeat those facts; add new verified "
                        "information or ask what they would like next.");
    }
    if (!state.pending_goal.empty() && !is_qa)
        parts.push_back("Pending thread: " + state.pending_goal +
                        ". If natural, steer back toward it without pressure.");
    if (state.history.size() >= 16)
        parts.push_back("Conversation is getting long: keep replies shorter.");

    if (parts.empty()) return "";
    std::vector<std::string> out;
    for (const auto& p_ : parts) out.push_back("- " + p_);
    return join(out, "\n");
}

}  // namespace pk
