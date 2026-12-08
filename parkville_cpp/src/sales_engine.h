#pragma once

#include "models.h"
#include "util.h"

#include <map>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/sales/sales_engine.py - approved-script-driven
// conversation guidance. Detection is deterministic regex over the
// script's own signal phrases so it works in Hinglish without an LLM.

struct SalesSignal {
    std::string name;
    std::string guidance;
};

class SalesEngine {
public:
    explicit SalesEngine(const std::string& script_path);

    // Highest-priority script signal in the message, or nullptr.
    std::unique_ptr<SalesSignal> detect_signal(const std::string& text) const;
    // Best matching knowledge-base question category, if any.
    std::string detect_question_intent(const std::string& text) const;
    std::vector<std::string> detect_question_intents(
        const std::string& text) const;
    // Matched intents ordered by position in the text.
    std::vector<std::string> ordered_question_intents(
        const std::string& text) const;
    std::string stage_guidance(const std::string& stage) const;
    std::string guidance_for(const SalesSignal* signal,
                             const std::string& stage = "discovery",
                             bool compact = false) const;
    std::string verified_claims() const;

    const json& script() const { return script_; }

private:
    json script_;
    std::map<std::string, std::vector<Regex>> compiled_;
    std::map<std::string, Regex> question_intents_;
};

}  // namespace pk
