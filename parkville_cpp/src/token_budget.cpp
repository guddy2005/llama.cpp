#include "token_budget.h"

namespace pk {

AutoTokenCounter::AutoTokenCounter(
    std::function<int(const std::string&)> server_counter, double ratio,
    int cache_limit)
    : server_counter_(std::move(server_counter)),
      fallback_(ratio), cache_limit_(cache_limit) {}

int AutoTokenCounter::count(const std::string& text) {
    if (text.empty()) return 0;
    auto it = cache_.find(text);
    if (it != cache_.end()) return it->second;
    int n = -1;
    if (server_counter_) {
        try { n = server_counter_(text); } catch (...) { n = -1; }
    }
    if (n < 0) { n = fallback_.count(text); fallback_counts++; }
    else server_counts++;
    if ((int)cache_.size() >= cache_limit_) cache_.clear();
    cache_[text] = n;
    return n;
}

TokenBudget::TokenBudget(TokenCounter* counter_, int context_size_,
                         int output_reserve_, int safety_margin_,
                         int message_overhead_, int base_overhead_)
    : counter(counter_), context_size(context_size_),
      output_reserve(output_reserve_), safety_margin(safety_margin_),
      message_overhead(message_overhead_), base_overhead(base_overhead_) {}

int TokenBudget::usable(bool tight) const {
    int base = context_size - output_reserve - safety_margin;
    if (tight) base = (int)(base * 0.6);
    return std::max(256, base);
}

int TokenBudget::count_text(const std::string& text) {
    return counter->count(text);
}

int TokenBudget::count_messages(const std::vector<json>& messages) {
    int total = base_overhead;
    for (const auto& m : messages) {
        std::string content;
        if (m.is_object() && m.contains("content") && m["content"].is_string())
            content = m["content"].get<std::string>();
        total += count_text(content) + message_overhead;
    }
    return total;
}

std::string TokenBudget::fit_text(const std::string& text, int max_tokens,
                                  const std::string& mode) {
    if (text.empty() || max_tokens <= 0) return "";
    if (count_text(text) <= max_tokens) return text;
    if (mode == "tail") return fit_suffix(text, max_tokens);
    if (mode == "headtail") {
        int head_cap = (int)(max_tokens * 0.6);
        int tail_cap = max_tokens - head_cap - 1;
        std::string head = fit_prefix(text, head_cap);
        std::string tail = fit_suffix(text, tail_cap);
        if (!head.empty() && !tail.empty()) return head + "\n...\n" + tail;
        return !head.empty() ? head : tail;
    }
    return fit_prefix(text, max_tokens);
}

std::string TokenBudget::fit_prefix(const std::string& text, int max_tokens) {
    if (max_tokens <= 1) return "";
    int lo = 0, hi = (int)text.size(), best = 0;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (count_text(text.substr(0, (size_t)mid)) <= max_tokens) {
            best = mid; lo = mid + 1;
        } else hi = mid - 1;
    }
    std::string out = text.substr(0, (size_t)best);
    // rstrip
    while (!out.empty() && isspace((unsigned char)out.back())) out.pop_back();
    while (!out.empty() && count_text(out) > max_tokens) {
        if (out.size() > 8) out.resize(out.size() - 8);
        else out.clear();
        while (!out.empty() && isspace((unsigned char)out.back())) out.pop_back();
    }
    return out;
}

std::string TokenBudget::fit_suffix(const std::string& text, int max_tokens) {
    if (max_tokens <= 1) return "";
    int lo = 0, hi = (int)text.size(), best = 0;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        std::string sub = mid ? text.substr(text.size() - (size_t)mid) : "";
        if (count_text(sub) <= max_tokens) { best = mid; lo = mid + 1; }
        else hi = mid - 1;
    }
    std::string out = best ? text.substr(text.size() - (size_t)best) : "";
    // lstrip
    size_t p = out.find_first_not_of(" \t\r\n");
    out = p == std::string::npos ? "" : out.substr(p);
    while (!out.empty() && count_text(out) > max_tokens) {
        if (out.size() > 8) out = out.substr(8);
        else out.clear();
        size_t q = out.find_first_not_of(" \t\r\n");
        out = q == std::string::npos ? "" : out.substr(q);
    }
    return out;
}

}  // namespace pk
