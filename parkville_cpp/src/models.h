#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

namespace pk {

using json = nlohmann::json;

extern const char* const STAGES[];
extern const size_t STAGE_COUNT;

// Ported from parkville/memory/models.py. Only non-sensitive
// conversation state is stored: message text, stage, intent, and coarse
// preference signals. No phone numbers, emails, or payment details.
struct ChatTurn {
    std::string role;     // "user" | "assistant"
    std::string content;
    std::string created_at;  // ISO-8601 UTC, set at construction
};

struct SessionState {
    std::string session_id;
    std::string stage = "opening";
    std::string last_intent;
    std::string last_topic;        // last answered knowledge category/topic
    std::string pending_goal;      // what the agent is waiting on
    std::string summary;           // rolling summary of older turns
    std::vector<std::string> shared_topics;    // KB entry ids already explained
    std::vector<std::string> asked_followups;  // follow-ups already suggested
    json entities = json::object();            // budget, bhk, timeline, ...
    std::vector<std::string> preferences;
    std::vector<std::string> objections;

    // conversational state, derived each turn from the live conversation
    std::string call_permission = "pending";  // pending | granted | declined
    std::string customer_goal = "exploring";  // exploring | family_home | investment
    std::vector<std::string> customer_priorities;
    std::vector<std::string> known_answers;   // topics already covered
    std::string current_topic;
    std::string last_customer_concern;
    std::string sales_readiness = "exploring";  // exploring | interested | considering_visit | not_interested
    std::string next_best_action;
    std::string primary_buying_priority;  // "" | "space" | "location" | "investment"
    std::vector<std::string> secondary_interests;
    std::string buying_purpose;           // "" | "family_home" | "self_use" | "investment" | "both"
    std::vector<std::string> stated_concerns;
    std::vector<std::string> benefits_already_explained;
    std::vector<std::string> unresolved_concerns;
    bool site_visit_interest = false;

    std::vector<ChatTurn> history;
    std::string created_at;
    std::string updated_at;
};

std::string utcnow_iso();
std::string new_session_id();

// JSON helpers for the entities column
std::string entities_get_str(const json& entities, const std::string& key,
                             const std::string& dflt = "");
int entities_get_int(const json& entities, const std::string& key, int dflt = 0);
double entities_get_double(const json& entities, const std::string& key,
                           double dflt = 0.0);
std::vector<std::string> entities_get_str_list(const json& entities,
                                                const std::string& key);
void entities_set(json& entities, const std::string& key, const json& value);

}  // namespace pk
