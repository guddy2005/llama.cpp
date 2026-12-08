#pragma once

#include "decision.h"
#include "evaluation.h"
#include "knowledge_engine.h"
#include "lead_capture.h"
#include "leads.h"
#include "memory_engine.h"
#include "models.h"
#include "perception.h"
#include "personalization.h"
#include "reasoning.h"
#include "response_generator.h"
#include "sales_engine.h"
#include "token_budget.h"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/orchestrator.py - the central decision
// maker. Pipeline per customer message:
//   memory load -> perception -> reasoning (AgentDecision) -> knowledge
//   retrieval -> sales guidance + personalization -> template
//   short-circuit or one LLM generation -> deterministic evaluation ->
//   memory update -> reply.

struct AgentConfig {
    std::string faqs_path;
    std::string agent_prompt_path;
    std::string sales_script_path;
    int top_k = 3;
    double min_score = 0.5;
    double temperature = 0.3;
    int max_tokens = 112;
    double repeat_penalty = 1.1;
    double timeout_seconds = 180.0;
    std::string server_url = "http://127.0.0.1:9931";
    int history_limit = 4;
    int history_window = 16;
    int llm_context_size = 0;      // 0 = auto-detect from server /props
    int context_safety_margin = 96;
    int output_reserve = 0;        // 0 = max_tokens + 32
    double tokenizer_ratio = 3.2;
    bool use_llm_classifier = true;
    int summary_threshold = 24;
    int summary_keep = 12;
    std::string fallback_message = FALLBACK_MESSAGE;
    std::string greeting_message = GREETING_MESSAGE;
    std::string thanks_message = THANKS_MESSAGE;
    std::string unavailable_message = UNAVAILABLE_MESSAGE;
    std::string proactive_opening =
        "Hi! I'm the Parkville sales consultant reaching out from "
        "Hiranandani Parks, Oragadam. Parkville offers SmartFit 2 BHK "
        "residences inside the 360-acre township - schools, hospital, "
        "clubhouse and more. Is now a good time for a quick chat "
        "about it?";
    std::string opening_pitch_path;
    std::string opening_language = "en";
    std::string timezone = "Asia/Kolkata";
};

struct AgentReply {
    std::string answer;
    std::string session_id;
    std::string intent;
    std::string stage;
    json decision = json::object();
    std::string engine;   // template | llm | fallback | booking |
                          // opening_cache | resume | cancelled | visit_fallback
    double latency_ms = 0.0;
    json timings = json::object();
    std::vector<std::string> interests;
    json lead;            // null when none
    std::string streamed_text;

    json to_json() const;
};

// Optional booking integration hook: invoked with the collected
// SiteVisitState and the saved Lead; return {"status","confirmed"}.
using BookingHandler =
    std::function<json(const SiteVisitState&, const Lead&)>;

// One compact LLM call mapping an ambiguous message to a validated
// AgentDecision. Only used when rules find nothing.
class LlmIntentClassifier : public DecisionClassifier {
public:
    LlmIntentClassifier(LlamaServerClient* client, int max_tokens = 120);
    std::optional<AgentDecision> classify(
        const std::string& text, const std::string& context) override;

private:
    LlamaServerClient* client_;
    int max_tokens_;
};

class ParkvilleAgent {
public:
    ParkvilleAgent(
        AgentConfig config = {},
        std::unique_ptr<KnowledgeEngine> knowledge = nullptr,
        std::unique_ptr<MemoryEngine> memory = nullptr,
        std::unique_ptr<SalesEngine> sales = nullptr,
        std::unique_ptr<ResponseGenerator> generator = nullptr,
        DecisionClassifier* classifier = nullptr,
        std::unique_ptr<LeadStore> lead_store = nullptr,
        BookingHandler booking_handler = {},
        std::function<LocalDate()> now_fn = {});

    // Non-streaming entry point.
    AgentReply respond(const std::string& session_id,
                       const std::string& message);

    // Streaming entry point. on_event receives:
    //   ("meta", session_id), ("ack", starter), ("delta", chunk),
    //   ("final", AgentReply). cancelled is polled for barge-in.
    void respond_stream(
        const std::string& session_id, const std::string& message,
        AgentReply* out,
        const std::function<void(const std::string&,
                                 const std::string&,
                                 const AgentReply*)>& on_event = {},
        const std::function<bool()>& cancelled = {},
        bool stream_tokens = false, bool instant_ack = false);

    AgentReply start_call(const std::string& session_id = "",
                          const std::string& language = "");
    AgentReply start_conversation(const std::string& session_id = "");

    std::string opening_pitch(const std::string& language = "",
                              const std::string& customer_name = "") const;
    std::vector<std::string> call_beat_ids() const;
    std::string call_beat(const std::string& language,
                          SessionState& state);
    std::string intro_pitch(const std::string& language,
                            SessionState* state = nullptr);
    std::string opening_audio(const std::string& language = "") const;

    json metrics() const;

    AgentConfig config;
    std::unique_ptr<KnowledgeEngine> knowledge;
    std::unique_ptr<MemoryEngine> memory;
    std::unique_ptr<SalesEngine> sales;
    std::unique_ptr<ResponseGenerator> generator;
    DecisionClassifier* classifier = nullptr;   // not owned
    std::unique_ptr<PerceptionEngine> perception;
    std::unique_ptr<ReasoningEngine> reasoning;
    std::unique_ptr<PersonalizationEngine> personalization;
    std::unique_ptr<EvaluationEngine> evaluation;
    std::unique_ptr<FollowUpPlanner> followups;
    std::unique_ptr<LeadStore> leads;
    BookingHandler booking_handler;

private:
    std::function<LocalDate()> now_fn_;
    std::unique_ptr<AutoTokenCounter> token_counter_;
    std::unique_ptr<TokenBudget> token_budget_;
    std::unique_ptr<DecisionClassifier> owned_classifier_;
    json opening_pitches_ = json::object();   // {} when unconfigured
    int opening_cache_hits_ = 0;

    using EventSink = std::function<void(
        const std::string& kind, const std::string& text,
        const AgentReply* reply)>;

    void pipeline(const std::string& session_id_in,
                  const std::string& message_in, AgentReply* out,
                  const EventSink& sink,
                  const std::function<bool()>& cancelled,
                  bool stream_tokens, bool instant_ack);

    std::set<std::string> covered_categories(const SessionState& state);
    std::pair<KnowledgeResponse, bool> retrieve(
        const std::string& message, const SessionState& state,
        const AgentDecision& decision, bool direct);
    KnowledgeResponse retrieve_many(const std::vector<std::string>& queries,
                                    const std::set<std::string>& exclude_ids);

    struct LeadTurn {
        std::string note;
        bool has_lead = false;
        json lead;
        bool has_booking = false;
        std::string booking_answer;
    };
    LeadTurn lead_turn(SessionState& state, const std::string& message,
                       const AgentDecision& decision,
                       const std::string& stage);

    std::string apply_booking_result(SiteVisitState& vs, json& ents,
                                     const Lead& saved);
    static bool is_callback(const SessionState& state,
                            const json* saved_lead);
    static bool has_active_visit(const SessionState& state,
                                 const json* saved_lead);
    std::string visit_fallback(const SessionState& state,
                               const std::string& lang = "english",
                               const json* saved_lead = nullptr);
    std::string callback_fallback(const SessionState& state,
                                  const std::string& lang = "english",
                                  const json* saved_lead = nullptr);
    std::pair<std::string, std::string> turn_fallback(
        SessionState& state, const AgentDecision& decision,
        const json* saved_lead);
    std::string contextual_fallback(const SessionState& state,
                                    const std::string& intent = "");
    std::optional<std::string> template_reply(
        const std::string& message, const AgentDecision& decision,
        SessionState& state);

    std::string pending_goal(const AgentDecision& decision) const;
    static bool question_like_intent(const std::string& intent);
    static std::string turn_signal(const AgentDecision& decision,
                                   const Perception& p);
    static std::string session_lang(const SessionState& state,
                                    const std::string& message = "");
    static std::string slot_phrase(const std::string& date_txt,
                                   const std::string& time_txt);
    std::string booking_reply(const std::string& kind,
                              const std::string& lang,
                              const std::string& slot = "",
                              const std::string& label = "site visit",
                              const std::string& name = "") const;

    AgentReply finish(SessionState& state, const std::string& session_id,
                      const std::string& message,
                      const AgentDecision& decision,
                      const std::string& stage, const std::string& answer,
                      const std::string& topic,
                      const std::optional<std::string>& pending_goal,
                      const std::vector<std::string>& shared_ids = {},
                      const std::vector<std::string>& interests = {},
                      const std::string& engine = "",
                      const json& timings = json::object(),
                      std::chrono::steady_clock::time_point started = {},
                      const std::string& asked_followup = "",
                      const std::string& signal_name = "",
                      const json* lead = nullptr);

    static void remember_questions(SessionState& state,
                                   const std::string& answer);
    static std::vector<std::string> aux_stage_guidance(
        const SessionState& state, const Perception& p,
        const std::string& stage, bool is_qa);

    std::unique_ptr<TokenBudget> build_token_budget();
    json load_opening_pitches(const std::string& path) const;
    static std::string pitch_lang(const std::string& language);
    static std::vector<json> intro_variants(const json& entry);
    LocalDate now() const;
};

// LlmIntentClassifier prompt prefix (ported verbatim).
extern const char* const LLM_CLASSIFIER_PROMPT;

}  // namespace pk
