#pragma once

#include "models.h"
#include "retriever.h"

#include <functional>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/rag/client.py - llama-server OpenAI-compatible
// client plus the legacy ParkvilleAssistant (kept for /api/chat
// compatibility; the agent API is the production path).

struct ContextOverflowError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

class LlamaServerClient {
public:
    LlamaServerClient(std::string server_url, double timeout = 60.0);

    // Exact token count via /tokenize; -1 when unavailable.
    int count_tokens(const std::string& text);
    // GET /props once per client; empty object when unsupported.
    json props();
    int context_size();   // -1 when unknown

    std::string chat(const std::vector<ChatMessage>& messages,
                     double temperature, int max_tokens,
                     double repeat_penalty = 1.0);
    // Streaming variant: invokes on_chunk for each content delta.
    // Returns the full accumulated content.
    std::string chat_stream(const std::vector<ChatMessage>& messages,
                            double temperature, int max_tokens,
                            double repeat_penalty,
                            const std::function<bool(const std::string&)>& on_chunk,
                            const std::function<bool()>& cancelled);

    std::string server_url;
    double timeout;

private:
    json props_cache_;
    bool props_fetched_ = false;
};

// Probe the llama-server (ported from settings.check_llm_health).
// Tries /health then /v1/models; never throws.
// {"ok": bool, "url", "model", "error"}
json check_llm_health(const std::string& base_url = "",
                      double timeout = -1);

struct ParkvilleConfig {
    std::string server_url = "http://127.0.0.1:9931";
    std::string prompt_path;
    std::string faqs_path;
    int top_k = 3;
    double min_score = 0.5;
    double temperature = 0.3;
    int max_tokens = 256;
    double repeat_penalty = 1.1;
    double timeout_seconds = 180.0;
    std::string fallback_message =
        "I want to give you accurate details, so let me share what is "
        "verified - anything more specific, our team confirms it for you.";
    std::string greeting_message =
        "Hi! I'm Parkville Assist, the Parkville consultant from "
        "Hiranandani Parks, Oragadam. Parkville SmartFit 2 BHK homes "
        "are inside the 360-acre township. What brings you here - "
        "a home for your family, or an investment?";
    std::string thanks_message =
        "You're welcome! Let me know if you have any other questions about Parkville.";
};

std::string detect_language(const std::string& text);

class ParkvilleAssistant {
public:
    ParkvilleAssistant(ParkvilleConfig config,
                       std::unique_ptr<FAQRetriever> retriever = nullptr,
                       std::unique_ptr<LlamaServerClient> client = nullptr,
                       std::function<void(const std::string&)> fallback_hook = nullptr);

    std::string answer(const std::string& question,
                       const std::vector<ChatMessage>& history = {});

    ParkvilleConfig config;
    std::unique_ptr<FAQRetriever> retriever;
    std::unique_ptr<LlamaServerClient> client;
    std::function<void(const std::string&)> fallback_hook;

private:
    std::string prompt_template_;
    std::string load_prompt();
    std::vector<ChatMessage> build_messages(
        const std::string& question, const std::vector<ScoredFAQ>& results,
        const std::vector<ChatMessage>& history);
    std::string small_talk_response(const std::string& question) const;
};

extern const char* const UNAVAILABLE_MESSAGE;
extern const char* const FALLBACK_MESSAGE;
extern const char* const GREETING_MESSAGE;
extern const char* const THANKS_MESSAGE;

}  // namespace pk
