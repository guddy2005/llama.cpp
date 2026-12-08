#pragma once

#include "decision.h"
#include "models.h"
#include "perception.h"

#include <set>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/personalization.py - deterministic
// personalization hints for the response prompt.
class PersonalizationEngine {
public:
    std::string personalize(const SessionState& state,
                            const AgentDecision& decision,
                            const Perception& p,
                            const std::set<std::string>& covered = {}) const;
};

// Ported from parkville/agent/followup.py - deterministic follow-up
// question planner (at most one short question per turn).
class FollowUpPlanner {
public:
    std::string plan(const SessionState& state,
                     const AgentDecision& decision,
                     const Perception& p,
                     const std::set<std::string>& covered) const;
};

// All site-visit CTA question strings the follow-up planner can emit
// (_ALL_VISIT_CTA_QS in followup.py).
const std::set<std::string>& all_visit_cta_questions();

}  // namespace pk
