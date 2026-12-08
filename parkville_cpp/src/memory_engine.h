#pragma once

#include "models.h"
#include "repository.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/memory/memory_engine.py.
// Per-session conversation state: entity extraction + conversational
// state derivation. No sensitive data (phone, email, payment) captured.

// Pull coarse, non-sensitive facts from a customer message.
json extract_entities(const std::string& text);

class MemoryEngine {
public:
    explicit MemoryEngine(SessionRepository* repo = nullptr,
                          std::unique_ptr<SessionRepository> owned = nullptr);

    SessionRepository* repository() { return repo_; }

    SessionState& load(const std::string& session_id);
    void evict(const std::string& session_id);
    json session_cache_stats() const;
    SessionState& new_session();

    // Persist one exchange and update conversational state.
    // pending_goal: nullptr keeps current, "" clears, other sets.
    SessionState& record_turn(SessionState& state,
                              const std::string& user_text,
                              const std::string& reply_text,
                              const std::string& intent = "",
                              const std::string& topic = "",
                              const std::string* pending_goal = nullptr,
                              const std::string* stage = nullptr,
                              const std::vector<std::string>* shared_ids = nullptr,
                              const std::vector<std::string>* interests = nullptr,
                              const std::string& asked_followup = "",
                              const std::string& signal = "",
                              int summary_threshold = 0,
                              int summary_keep = 0);

    // Persist an agent-initiated message (no customer turn).
    SessionState& record_agent_turn(SessionState& state,
                                    const std::string& reply_text,
                                    const std::string& intent = "",
                                    const std::string* stage = nullptr,
                                    const std::string* pending_goal = nullptr);

    std::vector<json> prompt_history(const SessionState& state,
                                     int limit = 8) const;
    std::string memory_summary(const SessionState& state) const;
    static std::string build_summary(const SessionState& state);
    static bool is_anaphoric(const std::string& text);

private:
    SessionRepository* repo_ = nullptr;
    std::unique_ptr<SessionRepository> owned_;
    std::map<std::string, SessionState> session_cache_;
    int session_cache_hits_ = 0;
    int session_repo_loads_ = 0;
};

// Refresh SessionState conversational fields after one exchange.
void update_conversation_state(SessionState& state,
                               const std::string& user_text,
                               const std::string& intent = "",
                               const std::string& signal = "",
                               const std::string& stage = "",
                               const std::string& topic = "",
                               const std::vector<std::string>& interests = {},
                               const std::string& reply_text = "");

// Next-step planner used by update_conversation_state.
std::string next_best_action(const SessionState& state,
                             const std::string& stage);

}  // namespace pk
