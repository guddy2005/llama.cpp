#include "decision.h"

#include "util.h"

#include <cmath>

namespace pk {

const char* const INTENTS[] = {
    "greeting", "thanks", "goodbye",
    "ask_price", "ask_location", "ask_amenities", "ask_schools",
    "ask_hospital", "ask_booking", "ask_investment", "ask_size",
    "ask_vastu", "ask_project_status", "ask_minmax", "ask_family",
    "general_question",
    "price_objection", "hesitation", "send_details", "busy",
    "wants_callback", "not_interested", "visit_interest", "new_query",
    "location_objection", "value_objection", "team_confirm",
    "soft_rejection", "trust_objection", "investment_objection",
    "comparison_objection", "homeowner",
    "acknowledgement", "continuation", "clarification",
    "permission_granted", "not_homeowner", "unknown",
};
const char* const GOALS[] = {
    "answer_customer_question", "handle_objection", "continue_sales_flow",
    "close_conversation", "acknowledge_and_defer",
};
const char* const RESPONSE_STRATEGIES[] = {
    "greet", "answer_question", "handle_objection", "offer_next_step",
    "close", "acknowledge", "fallback",
};

namespace {
bool in_list(const char* const* list, size_t n, const std::string& v) {
    for (size_t i = 0; i < n; ++i) if (v == list[i]) return true;
    return false;
}
std::string coerce_str(const json& j, const char* const* list, size_t n,
                       const std::string& dflt, const char* key) {
    if (j.is_object() && j.contains(key) && j[key].is_string()) {
        std::string v = j[key].get<std::string>();
        if (in_list(list, n, v)) return v;
    }
    return dflt;
}
}  // namespace

AgentDecision decision_from_mapping(const json& data_in) {
    json data = data_in;
    if (data.is_string()) {
        try { data = json::parse(data.get<std::string>()); }
        catch (...) { return AgentDecision{.source = "fallback"}; }
    }
    if (!data.is_object()) return AgentDecision{.source = "fallback"};

    AgentDecision d;
    d.intent = coerce_str(data, INTENTS, sizeof(INTENTS)/sizeof(INTENTS[0]),
                          "unknown", "intent");
    d.goal = coerce_str(data, GOALS, sizeof(GOALS)/sizeof(GOALS[0]),
                        "answer_customer_question", "goal");
    static const char* STAGES[] = {
        "opening", "discovery", "qualification", "value_build",
        "presentation", "objection", "visit_cta", "conversion",
        "callback", "closed",
    };
    d.conversation_stage = coerce_str(
        data, STAGES, sizeof(STAGES)/sizeof(STAGES[0]), "discovery",
        "conversation_stage");
    if (data.contains("entities") && data["entities"].is_object())
        d.entities = data["entities"];
    d.knowledge_required = data.value("knowledge_required", false);
    d.sales_guidance_required = data.value("sales_guidance_required", false);
    d.response_strategy = coerce_str(
        data, RESPONSE_STRATEGIES, sizeof(RESPONSE_STRATEGIES)/sizeof(RESPONSE_STRATEGIES[0]),
        "answer_question", "response_strategy");
    d.resume_sales_flow = data.value("resume_sales_flow", false);
    try {
        if (data.contains("confidence"))
            d.confidence = data["confidence"].get<double>();
    } catch (...) { d.confidence = 0.0; }
    d.confidence = std::max(0.0, std::min(1.0, d.confidence));
    d.source = "llm";
    return d;
}

AgentDecision decision_from_json_string(const std::string& s) {
    try { return decision_from_mapping(json::parse(s)); }
    catch (...) { return AgentDecision{.source = "fallback"}; }
}

}  // namespace pk
