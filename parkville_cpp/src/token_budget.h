#pragma once

#include "models.h"

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/token_budget.py - token-aware prompt
// budgeting. Exact counts via llama-server /tokenize when reachable,
// chars-per-token heuristic otherwise.

class TokenCounter {
public:
    virtual ~TokenCounter() = default;
    virtual int count(const std::string& text) = 0;
};

class HeuristicTokenCounter : public TokenCounter {
public:
    explicit HeuristicTokenCounter(double ratio = 3.2) : ratio_(std::max(1.0, ratio)) {}
    int count(const std::string& text) override {
        if (text.empty()) return 0;
        return std::max(1, (int)std::ceil((double)text.size() / ratio_));
    }
private:
    double ratio_;
};

// Wraps an optional LlamaServerClient-like counter function.
class AutoTokenCounter : public TokenCounter {
public:
    // server_counter returns -1 when unavailable.
    AutoTokenCounter(std::function<int(const std::string&)> server_counter = nullptr,
                     double ratio = 3.2, int cache_limit = 1024);
    int count(const std::string& text) override;
    int server_counts = 0, fallback_counts = 0;
private:
    std::function<int(const std::string&)> server_counter_;
    HeuristicTokenCounter fallback_;
    std::map<std::string, int> cache_;
    int cache_limit_;
};

class TokenBudget {
public:
    TokenBudget(TokenCounter* counter, int context_size, int output_reserve,
                int safety_margin = 96, int message_overhead = 4,
                int base_overhead = 8);

    int usable(bool tight = false) const;
    int count_text(const std::string& text);
    int count_messages(const std::vector<json>& messages);

    // Largest substring of text within max_tokens.
    // mode: "head" | "tail" | "headtail"
    std::string fit_text(const std::string& text, int max_tokens,
                         const std::string& mode = "head");

    TokenCounter* counter;
    int context_size, output_reserve, safety_margin;
    int message_overhead, base_overhead;

private:
    std::string fit_prefix(const std::string& text, int max_tokens);
    std::string fit_suffix(const std::string& text, int max_tokens);
};

}  // namespace pk
