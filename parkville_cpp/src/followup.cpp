#include "personalization.h"

#include "models.h"
#include "util.h"

namespace pk {
namespace {

const std::set<std::string> SKIP_INTENTS = {
    "greeting", "thanks", "goodbye", "busy", "not_interested",
    "wants_callback", "ask_booking",
};
const std::set<std::string> SKIP_STAGES = {"closed", "callback"};
const std::set<std::string> OBJECTION_INTENTS = {
    "price_objection", "value_objection", "location_objection",
    "hesitation", "soft_rejection", "trust_objection",
    "investment_objection", "comparison_objection", "homeowner",
};
const int FIRST_ASK_AT = 2;
const int ASK_GAP = 2;

const char* FAMILY_Q =
    "Are schools and healthcare facilities important for your family?";
const char* INVEST_Q =
    "Are you looking primarily at rental potential or long-term "
    "property ownership?";
const char* SPECS_Q = "Would you like the apartment layout and specifications?";
const char* AMENITY_Q =
    "Shall I tell you about the apartment features "
    "or the township amenities?";
const char* VISIT_CTA_Q =
    "Seeing Parkville and the township in person gives the clearest feel "
    "- would you like to plan a site visit, or speak with our Sales Manager?";

std::string priority_visit_q(const std::string& priority) {
    if (priority == "space")
        return "Seeing the 1070 sq ft SmartFit layout and cross-ventilated "
               "rooms in person makes deciding easier - would you like to "
               "plan a site visit?";
    if (priority == "location")
        return "Visiting Hiranandani Parks in person lets you experience the "
               "Oragadam township surroundings and commute - would you like "
               "to plan a site visit?";
    if (priority == "investment")
        return "A site visit lets you evaluate the 1070 sq ft SmartFit "
               "quality and the 360-acre Oragadam township firsthand - "
               "would you like to plan a visit?";
    return VISIT_CTA_Q;
}

std::string norm_q(const std::string& text) {
    std::string low = to_lower(text);
    std::string out;
    for (char c : low) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out += c;
        else if (!out.empty() && out.back() != ' ') out += ' ';
    }
    return trim(out);
}

std::vector<std::string> candidates(const std::string& intent,
                                    const Perception& p,
                                    const std::set<std::string>& prefs,
                                    const std::set<std::string>& covered,
                                    const json& entities,
                                    const std::string& priority,
                                    bool visit_ok) {
    std::vector<std::string> out;
    std::string kind = p.followup_kind;
    std::string purpose = entities_get_str(entities, "purpose");

    if (purpose == "family" || prefs.count("family") || intent == "ask_family")
        if (!covered.count("education") || !covered.count("healthcare"))
            out.push_back(FAMILY_Q);
    if (purpose == "investment" || prefs.count("investment") ||
        intent == "ask_investment")
        if (!covered.count("investment")) out.push_back(INVEST_Q);

    if (intent == "ask_price" && !covered.count("configuration"))
        out.push_back(SPECS_Q);

    bool no_lead = entities_get_str(entities, "_lead_collect").empty() &&
                   entities_get_str(entities, "_lead_saved").empty();
    if (visit_ok && covered.count("pricing") && covered.size() >= 2 &&
        (intent == "ask_price" || intent == "ask_location" ||
         intent == "ask_amenities" || intent == "ask_investment" ||
         intent == "ask_size") && no_lead)
        out.push_back(priority_visit_q(priority));
    if (visit_ok && (priority == "space" || priority == "location" ||
                     priority == "investment") &&
        (intent == "ask_size" || intent == "ask_investment") && no_lead)
        out.push_back(priority_visit_q(priority));
    if (kind == "unique" && !covered.count("amenities"))
        out.push_back(AMENITY_Q);
    return out;
}

}  // namespace

std::string FollowUpPlanner::plan(
    const SessionState& state, const AgentDecision& decision,
    const Perception& p, const std::set<std::string>& covered) const {

    const std::string& intent = decision.intent;
    std::string stage = decision.conversation_stage;
    if (stage.empty()) stage = state.stage;

    if (SKIP_INTENTS.count(intent) || SKIP_STAGES.count(stage) ||
        OBJECTION_INTENTS.count(intent) || p.sentiment == "negative")
        return "";

    int user_turns = 0;
    for (const auto& t : state.history)
        if (t.role == "user" && !trim(t.content).empty()) user_turns++;
    int last_ask = entities_get_int(state.entities, "_fu_turn");
    if (user_turns < FIRST_ASK_AT || user_turns - last_ask < ASK_GAP)
        return "";

    std::set<std::string> prefs(state.preferences.begin(),
                                state.preferences.end());
    std::set<std::string> asked;
    for (const auto& q : state.asked_followups) asked.insert(norm_q(q));
    auto asked_qs = entities_get_str_list(state.entities, "_asked_questions");
    for (const auto& q : asked_qs) asked.insert(norm_q(q));

    std::string priority = state.primary_buying_priority;
    if (priority.empty())
        priority = entities_get_str(decision.entities, "priority_choice");

    bool visit_ok = state.site_visit_interest ||
        state.sales_readiness == "interested" ||
        state.sales_readiness == "considering_visit" ||
        stage == "visit_cta" || stage == "conversion" || stage == "callback" ||
        (covered.size() >= 2 &&
         (intent == "ask_price" || intent == "ask_investment" ||
          intent == "ask_size" || intent == "ask_location"));

    auto cands = candidates(intent, p, prefs, covered, state.entities,
                            priority, visit_ok);
    for (const auto& q : cands)
        if (!asked.count(norm_q(q))) return q;
    return "";
}

const std::set<std::string>& all_visit_cta_questions() {
    static const std::set<std::string> qs = {
        VISIT_CTA_Q,
        "Seeing the 1070 sq ft SmartFit layout and cross-ventilated "
        "rooms in person makes deciding easier - would you like to "
        "plan a site visit?",
        "Visiting Hiranandani Parks in person lets you experience the "
        "Oragadam township surroundings and commute - would you like "
        "to plan a site visit?",
        "A site visit lets you evaluate the 1070 sq ft SmartFit "
        "quality and the 360-acre Oragadam township firsthand - "
        "would you like to plan a visit?",
    };
    return qs;
}

}  // namespace pk
