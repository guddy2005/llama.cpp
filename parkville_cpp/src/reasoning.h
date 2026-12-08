#pragma once

#include "decision.h"
#include "perception.h"
#include "sales_engine.h"
#include "util.h"

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace pk {
struct SessionState;

// Ported from parkville/agent/reasoning.py

extern const std::map<std::string, std::string> CATEGORY_QUERIES;
extern const std::vector<std::string> CATEGORY_ORDER;
// Used by the orchestrator for intent->category labels and the
// callback stop-text sanity check.
extern const std::map<std::string, std::string> INTENT_CATEGORY;
extern const Regex OPT_OUT_PERMANENT_RE;
extern const Regex DECLINE_TEMPORARY_RE;
extern const Regex DECLINE_REJECTION_RE;

// Optional LLM classifier for genuinely ambiguous messages.
class DecisionClassifier {
public:
    virtual ~DecisionClassifier() = default;
    virtual std::optional<AgentDecision> classify(
        const std::string& text, const std::string& context) = 0;
};

class ReasoningEngine {
public:
    ReasoningEngine(const SalesEngine& sales,
                    DecisionClassifier* classifier = nullptr);

    AgentDecision decide(const Perception& p, const SessionState& state,
                         const std::set<std::string>& covered = {});

    static std::string next_stage(const AgentDecision& decision,
                                  const std::string& current,
                                  const SessionState* state = nullptr);

private:
    const SalesEngine& sales_;
    DecisionClassifier* classifier_;

    AgentDecision ack_decision(const Perception& p,
                               const SessionState& state) const;
    std::optional<AgentDecision> resolve_polar(const Perception& p,
                                               const SessionState& state) const;
    std::optional<AgentDecision> resolve_offer_reply(
        const Perception& p, const SessionState& state) const;
    std::optional<AgentDecision> decline_decision(const Perception& p,
                                                  const SessionState& state) const;
    AgentDecision rejection_decision(const Perception& p,
                                     const SessionState& state) const;
    bool classifier_worth_it(const Perception& p,
                             const SessionState& state) const;
    std::string classifier_context(const SessionState& state) const;
    std::vector<std::string> answer_plan(const Perception& p) const;
    std::vector<std::string> topic_intents_in_order(const std::string& text) const;
    std::optional<AgentDecision> resolve_reference(const Perception& p,
                                                   const SessionState& state) const;
    static std::vector<std::string> stated_interests(const std::string& text);
    AgentDecision topic_decision(const std::string& intent,
                                 const SessionState& state,
                                 const Perception& p) const;
    std::optional<AgentDecision> followup_decision(
        const Perception& p, const SessionState& state,
        const std::set<std::string>& covered) const;
    std::vector<std::string> queries_for(const std::string& kind,
                                         const SessionState& state,
                                         const std::set<std::string>& covered) const;

    static std::string last_agent_question(const SessionState& state);
    static std::string last_agent_message(const SessionState& state);
};

// module-level helpers (ported verbatim)
bool is_permission_grant(const std::string& text);
bool is_acknowledgement(const std::string& text);
std::string polar_kind(const std::string& text);   // "yes"|"no"|""
bool is_booking_question(const std::string& text);
bool is_affirmation(const std::string& text);
std::string chosen_priority(const std::string& text);
std::vector<std::string> reply_tokens(const std::string& text);

}  // namespace pk
