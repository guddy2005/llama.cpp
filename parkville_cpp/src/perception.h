#pragma once

#include "sales_engine.h"

#include <string>
#include <vector>

namespace pk {
struct SessionState;

// Ported from parkville/agent/perception.py - one structured read of a
// customer message. No LLM calls.

struct Perception {
    std::string text;
    std::string language = "english";   // english | hinglish | hindi
    std::string sentiment = "neutral";  // positive | negative | neutral
    std::unique_ptr<SalesSignal> signal;      // sales-script signal
    std::string question_intent;              // best ask_* intent or ""
    std::vector<std::string> question_intents; // all matches
    std::string small_talk;                   // greeting|thanks|goodbye|""
    json entities = json::object();
    bool is_followup = false;
    std::string followup_kind;   // new_query|clarify|next_step|continue_cue|
                                 // resume|unique|advantages|evaluate|continue|""
    bool has_history = false;
    double confidence = 1.0;
};

class PerceptionEngine {
public:
    explicit PerceptionEngine(const SalesEngine& sales) : sales_(sales) {}

    Perception perceive(const std::string& message,
                        const SessionState& state);

private:
    const SalesEngine& sales_;

    static std::string small_talk(const std::string& text);
    static std::string followup_kind(const std::string& text);
    static std::string sentiment(const std::string& text,
                                 const SalesSignal* signal);
    static std::string resolve_language(const std::string& text,
                                        const SessionState* state);
};

}  // namespace pk
