#pragma once

#include "llama_client.h"
#include "token_budget.h"

#include <nlohmann/json.hpp>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/response_generator.py

// Language hints appended as the first user-message section.
std::string detect_reply_language(const std::string& text);

struct GenTimings {
    double prompt_ms = 0.0;
    double ttft_ms = -1.0;   // -1 = not streamed / no ttft
    double gen_ms = 0.0;
    double llm_ms = 0.0;
    int overflow_retries = 0;
    nlohmann::json ctx = nlohmann::json::object();
};

struct GenResult {
    std::string text;
    GenTimings timings;
};

class ResponseGenerator {
public:
    ResponseGenerator(std::unique_ptr<LlamaServerClient> client = nullptr,
                      ParkvilleConfig config = ParkvilleConfig(),
                      std::string prompt_path = "config/agent_prompt.txt",
                      const std::string& unavailable_message = UNAVAILABLE_MESSAGE);

    // history: list of {"role","content"} dicts (json objects).
    std::vector<ChatMessage> build_messages(
        const std::string& message, const std::string& facts = "",
        const std::string& guidance = "", const std::string& memory_summary = "",
        const std::vector<nlohmann::json>& history = {},
        const std::string& language = "", TokenBudget* token_budget = nullptr,
        bool tight = false);

    std::string generate(
        const std::string& message, const std::string& facts = "",
        const std::string& guidance = "", const std::string& memory_summary = "",
        const std::vector<nlohmann::json>& history = {},
        const std::string& language = "", TokenBudget* token_budget = nullptr,
        bool tight = false);

    GenResult generate_tracked(
        const std::string& message, const std::string& facts = "",
        const std::string& guidance = "", const std::string& memory_summary = "",
        const std::vector<nlohmann::json>& history = {},
        const std::string& language = "", TokenBudget* token_budget = nullptr,
        bool tight = false);

    // Streaming: on_chunk invoked per delta; cancelled polled to abort.
    // Returns accumulated text + timings.
    GenResult generate_stream(
        const std::string& message, const std::string& facts = "",
        const std::string& guidance = "", const std::string& memory_summary = "",
        const std::vector<nlohmann::json>& history = {},
        const std::string& language = "", TokenBudget* token_budget = nullptr,
        bool tight = false,
        const std::function<void(const std::string&)>& on_chunk = {},
        const std::function<bool()>& cancelled = {});

    nlohmann::json last_build_stats() const { return last_build_stats_; }

    ParkvilleConfig config;
    std::unique_ptr<LlamaServerClient> client;
    std::string unavailable_message;

private:
    std::string template_;
    nlohmann::json last_build_stats_ = nlohmann::json::object();

    std::vector<ChatMessage> pack_messages(
        const std::string& system, const std::vector<ChatMessage>& hist,
        const std::map<std::string, std::string>& secs) const;
    std::pair<std::vector<ChatMessage>, nlohmann::json> fit_messages(
        const std::string& system, const std::vector<ChatMessage>& hist,
        const std::vector<std::pair<std::string, std::string>>& secs,
        TokenBudget& token_budget, bool tight) const;
    static nlohmann::json ctx_timings(const nlohmann::json& stats);
};

}  // namespace pk
