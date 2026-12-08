#include "response_generator.h"

#include "util.h"

#include <chrono>
#include <cmath>
#include <map>
#include <regex>
#include <set>

namespace pk {
namespace {

const std::map<std::string, std::string> LANGUAGE_HINTS = {
    {"hindi", "Reply only in natural Hindi using Devanagari script, as "
               "a professional female sales executive - use feminine "
               "verb forms (bata sakti hoon, samajh sakti hoon)."},
    {"hinglish", "Reply only in natural Hinglish using Roman script, "
                  "as a professional female sales executive - feminine "
                  "verb endings (kar sakti hoon, note kar leti hoon)."},
    {"english", "Reply only in natural English, as a professional "
                 "female sales executive."},
};

const Regex HINGLISH_RE(
    "\\b(kahan|kidhar|kya|kaise|kyun|kab|kitna|kitni|kitne|batao"
    "|bataiye|bata|hai|hain|nahi|nahin|mein|mai|ka|ki|ke|aur|iska"
    "|iski|uska|uski|mujhe|chahiye|accha|achha|theek|bhai|ji|sahi"
    "|galat|bahut|zyada|kam|thoda|itna|utna|kaunsa|kaunsi|konsa"
    "|konsi|suno|dekho|wala|wali|raha|rahi|gaya|gayi|dena|lena)\\b",
    true);
const Regex DEVANAGARI_RE_LOCAL("[ऀ-ॿ]");

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch())
        .count();
}

std::vector<json> to_json_msgs(const std::vector<ChatMessage>& msgs) {
    std::vector<json> out;
    out.reserve(msgs.size());
    for (const auto& m : msgs)
        out.push_back({{"role", m.role}, {"content", m.content}});
    return out;
}

std::vector<ChatMessage> from_json_msgs(const std::vector<json>& msgs) {
    std::vector<ChatMessage> out;
    for (const auto& j : msgs) {
        ChatMessage m;
        m.role = j.value("role", "");
        if (j.contains("content") && j["content"].is_string())
            m.content = j["content"].get<std::string>();
        else if (j.contains("content") && !j["content"].is_null())
            m.content = j["content"].dump();
        out.push_back(m);
    }
    return out;
}

}  // namespace

std::string detect_reply_language(const std::string& text) {
    if (DEVANAGARI_RE_LOCAL.search(text)) return "hindi";
    if (HINGLISH_RE.search(text)) return "hinglish";
    return "english";
}

// trim plan: (kind, arg)
static const std::vector<std::pair<std::string, double>> TRIM_PLAN = {
    {"history", 6}, {"history", 4}, {"history", 2}, {"history", 0},
    {"facts", 0.5}, {"facts", 0.25}, {"facts", 0.10},
    {"guidance", 0.6}, {"guidance", 0.3}, {"guidance", 0.10},
    {"memory", 0.6}, {"memory", 0.3}, {"memory", 0.10},
};
static const std::map<std::string, std::string> TRIM_MODES = {
    {"facts", "head"}, {"guidance", "headtail"}, {"memory", "headtail"},
};

ResponseGenerator::ResponseGenerator(
    std::unique_ptr<LlamaServerClient> client, ParkvilleConfig config,
    std::string prompt_path, const std::string& unavailable_message)
    : config(std::move(config)),
      client(client ? std::move(client)
                    : std::make_unique<LlamaServerClient>(
                          this->config.server_url,
                          this->config.timeout_seconds)),
      unavailable_message(unavailable_message) {
    template_ = read_file(prompt_path);
}

std::vector<ChatMessage> ResponseGenerator::build_messages(
    const std::string& message, const std::string& facts,
    const std::string& guidance, const std::string& memory_summary,
    const std::vector<json>& history, const std::string& language,
    TokenBudget* token_budget, bool tight)
{
    bool has_placeholders =
        template_.find("{facts}") != std::string::npos ||
        template_.find("{guidance}") != std::string::npos;

    std::string system;
    if (has_placeholders) {
        system = template_;
        replace_all(system, "{facts}", facts.empty() ? "(none)" : facts);
        replace_all(system, "{guidance}", guidance.empty() ? "(none)" : guidance);
    } else {
        system = trim(template_);
    }

    std::vector<ChatMessage> hist;
    size_t hist_limit = std::min<size_t>(history.size(), 40);
    for (size_t i = 0; i < hist_limit; ++i) {
        const auto& turn = history[i];
        if (!turn.is_object()) continue;
        std::string role = turn.value("role", "");
        std::string content;
        if (turn.contains("content") && turn["content"].is_string())
            content = turn["content"].get<std::string>();
        content = trim(content);
        if ((role == "user" || role == "assistant") && !content.empty())
            hist.push_back({role, content});
    }

    std::string lang = language;
    if (!LANGUAGE_HINTS.count(lang)) lang = detect_reply_language(message);
    std::string hint = LANGUAGE_HINTS.at(lang);

    std::vector<std::pair<std::string, std::string>> secs;
    secs.emplace_back("language", "LANGUAGE: " + hint);
    if (!memory_summary.empty())
        secs.emplace_back("memory", "MEMORY: " + memory_summary);
    if (!has_placeholders) {
        secs.emplace_back("facts",
                          "# VERIFIED FACTS\n\n" +
                              (facts.empty() ? std::string("(none)") : facts));
        secs.emplace_back("guidance",
                          "# SALES GUIDANCE\n\n" +
                              (guidance.empty() ? std::string("(none)") : guidance));
    }
    secs.emplace_back("customer", "CUSTOMER: " + message);

    last_build_stats_ = json::object();
    if (!token_budget) {
        std::vector<std::string> lines;
        for (const auto& s : secs) lines.push_back(s.second);
        std::vector<ChatMessage> messages;
        messages.push_back({"system", system});
        size_t start = hist.size() > 8 ? hist.size() - 8 : 0;
        for (size_t i = start; i < hist.size(); ++i) messages.push_back(hist[i]);
        messages.push_back({"user", join(lines, "\n")});
        return messages;
    }
    auto fitted = fit_messages(system, hist, secs, *token_budget, tight);
    last_build_stats_ = fitted.second;
    return fitted.first;
}

std::vector<ChatMessage> ResponseGenerator::pack_messages(
    const std::string& system, const std::vector<ChatMessage>& hist,
    const std::map<std::string, std::string>& secs) const
{
    static const std::vector<std::string> order = {
        "language", "memory", "facts", "guidance", "customer"};
    std::vector<std::string> lines;
    for (const auto& k : order) {
        auto it = secs.find(k);
        if (it != secs.end() && !it->second.empty()) lines.push_back(it->second);
    }
    std::vector<ChatMessage> messages;
    messages.push_back({"system", system});
    for (const auto& h : hist) messages.push_back(h);
    messages.push_back({"user", join(lines, "\n")});
    return messages;
}

std::pair<std::vector<ChatMessage>, json> ResponseGenerator::fit_messages(
    const std::string& system, const std::vector<ChatMessage>& hist,
    const std::vector<std::pair<std::string, std::string>>& secs_list,
    TokenBudget& token_budget, bool tight) const
{
    int usable = token_budget.usable(tight);
    std::map<std::string, std::string> orig;
    for (const auto& s : secs_list)
        if (!s.second.empty()) orig[s.first] = s.second;

    std::vector<ChatMessage> cur_hist = hist;
    std::map<std::string, std::string> cur = orig;
    std::vector<std::string> trimmed;
    size_t plan_i = 0;
    std::vector<ChatMessage> messages;

    while (true) {
        messages = pack_messages(system, cur_hist, cur);
        int n = token_budget.count_messages(to_json_msgs(messages));
        if (n <= usable || plan_i >= TRIM_PLAN.size()) break;
        const auto& step = TRIM_PLAN[plan_i++];
        const std::string& kind = step.first;
        double arg = step.second;
        if (kind == "history") {
            int keep = (int)arg;
            if (keep <= 0) cur_hist.clear();
            else if ((int)hist.size() > keep)
                cur_hist.assign(hist.end() - keep, hist.end());
            else
                cur_hist = hist;
            trimmed.push_back("history->" + std::to_string(keep));
            continue;
        }
        auto it = orig.find(kind);
        if (it == orig.end() || it->second.empty()) continue;
        const std::string& src = it->second;
        int cap = std::max(8, (int)(token_budget.count_text(src) * arg));
        auto mode_it = TRIM_MODES.find(kind);
        std::string mode = mode_it != TRIM_MODES.end() ? mode_it->second : "head";
        cur[kind] = token_budget.fit_text(src, cap, mode);
        trimmed.push_back(kind + "x" + std::to_string(arg));
    }

    if (plan_i >= TRIM_PLAN.size()) {
        messages = pack_messages(system, cur_hist, cur);
        int n = token_budget.count_messages(to_json_msgs(messages));
        if (n > usable) {
            std::map<std::string, std::string> minimal;
            auto li = orig.find("language");
            if (li != orig.end()) minimal["language"] = li->second;
            auto ci = orig.find("customer");
            if (ci != orig.end()) minimal["customer"] = ci->second;
            messages = pack_messages(system, {}, minimal);
            trimmed.push_back("minimal");
        }
    }

    int n = token_budget.count_messages(to_json_msgs(messages));
    int history_turns = 0;
    for (size_t i = 0; i + 1 < messages.size(); ++i)
        if (messages[i].role == "user" || messages[i].role == "assistant")
            history_turns++;

    json stats;
    stats["prompt_tokens"] = n;
    stats["context_usable"] = usable;
    stats["context_size"] = token_budget.context_size;
    stats["output_reserve"] = token_budget.output_reserve;
    stats["safety_margin"] = token_budget.safety_margin;
    stats["history_turns"] = history_turns;
    stats["context_trimmed"] = join(trimmed, ",");
    stats["still_over_budget"] = n > usable;
    return {messages, stats};
}

json ResponseGenerator::ctx_timings(const json& stats) {
    if (stats.empty() || !stats.is_object()) return json::object();
    json out;
    for (const char* k : {"prompt_tokens", "context_usable", "context_size",
                          "history_turns", "context_trimmed",
                          "still_over_budget"})
        if (stats.contains(k)) out[k] = stats[k];
    return out;
}

std::string ResponseGenerator::generate(
    const std::string& message, const std::string& facts,
    const std::string& guidance, const std::string& memory_summary,
    const std::vector<json>& history, const std::string& language,
    TokenBudget* token_budget, bool tight)
{
    return generate_tracked(message, facts, guidance, memory_summary,
                            history, language, token_budget, tight).text;
}

GenResult ResponseGenerator::generate_tracked(
    const std::string& message, const std::string& facts,
    const std::string& guidance, const std::string& memory_summary,
    const std::vector<json>& history, const std::string& language,
    TokenBudget* token_budget, bool tight)
{
    double t0 = now_ms();
    GenTimings timings;
    timings.ctx = ctx_timings(last_build_stats_);

    auto build = [&](bool t) {
        return build_messages(message, facts, guidance, memory_summary,
                              history, language, token_budget, t);
    };
    auto messages = build(tight);
    timings.prompt_ms = std::round((now_ms() - t0) * 10.0) / 10.0;
    timings.ctx = ctx_timings(last_build_stats_);

    int max_attempts = token_budget ? 2 : 1;
    int attempt = 0;
    std::string text;
    while (true) {
        attempt++;
        try {
            text = client->chat(messages, config.temperature, config.max_tokens,
                                config.repeat_penalty);
            break;
        } catch (const ContextOverflowError& e) {
            if (attempt >= max_attempts) { text.clear(); break; }
            timings.overflow_retries = attempt;
            messages = build(true);
            timings.ctx = ctx_timings(last_build_stats_);
            timings.overflow_retries = attempt;
        } catch (...) {
            text.clear();
            break;
        }
    }
    double total_ms = now_ms() - t0;
    timings.gen_ms = std::max(0.0, std::round(
        (total_ms - timings.prompt_ms -
         (timings.ttft_ms >= 0 ? timings.ttft_ms : 0.0)) * 10.0) / 10.0);
    timings.llm_ms = total_ms;

    GenResult r;
    if (text.empty() || trim(text).empty()) {
        r.text = unavailable_message;
        r.timings = timings;
        return r;
    }
    r.text = text;
    r.timings = timings;
    return r;
}

GenResult ResponseGenerator::generate_stream(
    const std::string& message, const std::string& facts,
    const std::string& guidance, const std::string& memory_summary,
    const std::vector<json>& history, const std::string& language,
    TokenBudget* token_budget, bool tight,
    const std::function<void(const std::string&)>& on_chunk,
    const std::function<bool()>& cancelled)
{
    double t0 = now_ms();
    GenTimings timings;

    auto build = [&](bool t) {
        return build_messages(message, facts, guidance, memory_summary,
                              history, language, token_budget, t);
    };
    auto messages = build(tight);
    timings.prompt_ms = std::round((now_ms() - t0) * 10.0) / 10.0;
    timings.ctx = ctx_timings(last_build_stats_);

    int max_attempts = token_budget ? 2 : 1;
    int attempt = 0;
    std::string accumulated;
    double t_req = now_ms();
    bool got_chunk = false;

    while (true) {
        attempt++;
        try {
            accumulated = client->chat_stream(
                messages, config.temperature, config.max_tokens,
                config.repeat_penalty,
                [&](const std::string& chunk) {
                    if (!got_chunk && !chunk.empty()) {
                        timings.ttft_ms = now_ms() - t_req;
                        got_chunk = true;
                    }
                    accumulated += chunk;
                    if (on_chunk) on_chunk(chunk);
                    return !(cancelled && cancelled());
                },
                cancelled ? cancelled : [] { return false; });
            break;
        } catch (const ContextOverflowError&) {
            if (attempt >= max_attempts) break;
            timings.overflow_retries = attempt;
            messages = build(true);
            timings.ctx = ctx_timings(last_build_stats_);
            timings.overflow_retries = attempt;
            accumulated.clear();
            t_req = now_ms();
            got_chunk = false;
        } catch (...) {
            break;
        }
    }

    double total_ms = now_ms() - t0;
    timings.llm_ms = total_ms;
    if (timings.ttft_ms >= 0)
        timings.gen_ms = std::max(0.0, std::round(
            (total_ms - timings.prompt_ms - timings.ttft_ms) * 10.0) / 10.0);
    else
        timings.gen_ms = std::max(0.0, std::round(
            (total_ms - timings.prompt_ms) * 10.0) / 10.0);

    GenResult r;
    if (accumulated.empty() || trim(accumulated).empty()) {
        if (on_chunk) on_chunk(unavailable_message);
        r.text = unavailable_message;
    } else {
        r.text = accumulated;
    }
    r.timings = timings;
    return r;
}

}  // namespace pk
