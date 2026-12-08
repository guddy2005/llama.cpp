#include "llama_client.h"

#include "knowledge_base.h"
#include "util.h"

#include <httplib.h>

#include <regex>
#include <thread>

namespace pk {

const char* const UNAVAILABLE_MESSAGE =
    "I'm sorry, the assistant is temporarily unavailable. "
    "Please try again in a moment.";
const char* const FALLBACK_MESSAGE =
    "I want to give you accurate details, so let me share what is "
    "verified - anything more specific, our team confirms it for you.";
const char* const GREETING_MESSAGE =
    "Hi! I'm Parkville Assist, the Parkville consultant from "
    "Hiranandani Parks, Oragadam. Parkville SmartFit 2 BHK homes "
    "are inside the 360-acre township. What brings you here - "
    "a home for your family, or an investment?";
const char* const THANKS_MESSAGE =
    "You're welcome! Let me know if you have any other questions about Parkville.";

namespace {

const Regex OVERFLOW_RE(
    "exceeds the available context|exceeds? (?:the )?context"
    "(?:\\s+(?:size|window))?|n_ctx", true);

bool is_context_overflow(const std::string& body) {
    return !body.empty() && OVERFLOW_RE.search(body);
}

const Regex DEVANAGARI_RE("[ऀ-ॿ]");
const Regex HINGLISH_RE(
    "\\b(kahan|kidhar|kya|kaise|kyun|kab|kitna|kitni|kitne|kitna|batao"
    "|bataiye|bata|hai|hain|nahi|nahin|mein|mai|ka|ki|ke|aur|iska"
    "|iski|uska|uski|mujhe|chahiye|accha|achha|theek|bhai|ji|sahi"
    "|galat|bahut|zyada|kam|thoda|itna|utna|kaunsa|kaunsi|konsa"
    "|konsi|suno|dekho|wala|wali|raha|rahi|gaya|gayi|dena|lena)\\b",
    true);

const Regex GREETING_RE(
    "^\\s*(hi+|hello+|hey+|namaste|namaskar|pranam|good\\s+(morning|afternoon|evening)"
    "|good\\s*day|shubh\\s+(prabhat|din|sandhya|ratri))[\\s!.,?]*$", true);
const Regex THANKS_RE(
    "^\\s*(thanks|thank\\s*you|thx|ty|bye+|goodbye|alvida|alwida"
    "|dhanyavad|dhanyawad|shukriya|shukriyaa|abhi\\s+ke\\s+liye\\s+itna"
    "|itna\\s+hi)[\\s!.,?]*$", true);

const std::map<std::string, std::string> LANGUAGE_HINTS = {
    {"hindi", "Reply only in natural Hindi using Devanagari script, as "
              "a professional female sales executive - feminine verb "
              "forms."},
    {"hinglish", "Reply only in natural Hinglish using Roman script, "
                 "as a professional female sales executive - feminine "
                 "verb endings."},
    {"english", "Reply only in natural English, as a professional "
                "female sales executive."},
};

// split base url into host/port for httplib
struct ParsedUrl {
    std::string scheme = "http";
    std::string host;
    int port = 80;
};

ParsedUrl parse_url(const std::string& url) {
    ParsedUrl p;
    size_t pos = url.find("://");
    std::string rest = url;
    if (pos != std::string::npos) {
        p.scheme = url.substr(0, pos);
        rest = url.substr(pos + 3);
    }
    size_t slash = rest.find('/');
    std::string authority = slash == std::string::npos ? rest : rest.substr(0, slash);
    size_t colon = authority.rfind(':');
    if (colon != std::string::npos) {
        p.host = authority.substr(0, colon);
        p.port = std::atoi(authority.substr(colon + 1).c_str());
    } else {
        p.host = authority;
        p.port = (p.scheme == "https") ? 443 : 80;
    }
    return p;
}

json chat_payload(const std::vector<ChatMessage>& messages,
                  double temperature, int max_tokens,
                  double repeat_penalty, bool stream) {
    json msgs = json::array();
    for (const auto& m : messages)
        msgs.push_back({{"role", m.role}, {"content", m.content}});
    return {
        {"messages", msgs},
        {"temperature", temperature},
        {"max_tokens", max_tokens},
        {"repeat_penalty", repeat_penalty},
        {"stream", stream},
        {"cache_prompt", true},
        {"chat_template_kwargs", {{"enable_thinking", false}}},
        {"reasoning_effort", "none"},
    };
}

}  // namespace

std::string detect_language(const std::string& text) {
    if (DEVANAGARI_RE.search(text)) return "hindi";
    if (HINGLISH_RE.search(text)) return "hinglish";
    return "english";
}

// ---------------- LlamaServerClient ----------------

LlamaServerClient::LlamaServerClient(std::string server_url_, double timeout_)
    : server_url(std::move(server_url_)), timeout(timeout_) {
    while (!server_url.empty() && server_url.back() == '/')
        server_url.pop_back();
}

int LlamaServerClient::count_tokens(const std::string& text) {
    if (text.empty()) return 0;
    try {
        auto p = parse_url(server_url);
        httplib::Client cli(p.host, p.port);
        cli.set_connection_timeout((time_t)std::min(timeout, 10.0));
        cli.set_read_timeout((time_t)std::min(timeout, 10.0));
        auto res = cli.Post("/tokenize", json{{"content", text}}.dump(),
                            "application/json");
        if (res && res->status == 200) {
            json body = json::parse(res->body);
            if (body.contains("tokens") && body["tokens"].is_array())
                return (int)body["tokens"].size();
        }
    } catch (...) {}
    return -1;
}

json LlamaServerClient::props() {
    if (props_fetched_) return props_cache_;
    props_fetched_ = true;
    try {
        auto p = parse_url(server_url);
        httplib::Client cli(p.host, p.port);
        cli.set_connection_timeout((time_t)std::min(timeout, 10.0));
        cli.set_read_timeout((time_t)std::min(timeout, 10.0));
        auto res = cli.Get("/props");
        if (res && res->status == 200)
            props_cache_ = json::parse(res->body);
        else
            props_cache_ = json::object();
    } catch (...) {
        props_cache_ = json::object();
    }
    return props_cache_;
}

int LlamaServerClient::context_size() {
    json pr = props();
    if (pr.empty()) return -1;
    try {
        if (pr.contains("default_generation_settings") &&
            pr["default_generation_settings"].contains("n_ctx"))
            return pr["default_generation_settings"]["n_ctx"].get<int>();
    } catch (...) {}
    return -1;
}

std::string LlamaServerClient::chat(const std::vector<ChatMessage>& messages,
                                    double temperature, int max_tokens,
                                    double repeat_penalty) {
    auto p = parse_url(server_url);
    httplib::Client cli(p.host, p.port);
    cli.set_connection_timeout((time_t)timeout);
    cli.set_read_timeout((time_t)timeout);
    cli.set_write_timeout((time_t)timeout);

    std::string payload =
        chat_payload(messages, temperature, max_tokens, repeat_penalty,
                     false).dump();
    std::string last_err;
    httplib::Result res;
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            res = cli.Post("/v1/chat/completions", payload,
                           "application/json");
        } catch (const std::exception& e) {
            last_err = e.what();
            if (attempt == 0) { std::this_thread::sleep_for(
                std::chrono::milliseconds(500)); continue; }
            throw std::runtime_error(last_err);
        }
        if (!res) {
            last_err = "no response";
            if (attempt == 0) { std::this_thread::sleep_for(
                std::chrono::milliseconds(500)); continue; }
            throw std::runtime_error(last_err);
        }
        if (res->status >= 400) {
            if (is_context_overflow(res->body))
                throw ContextOverflowError(res->body.substr(0, 300));
            last_err = "HTTP " + std::to_string(res->status);
            if (attempt == 0) { std::this_thread::sleep_for(
                std::chrono::milliseconds(500)); continue; }
            throw std::runtime_error(last_err);
        }
        break;
    }
    try {
        json body = json::parse(res->body);
        return body["choices"][0]["message"]["content"].get<std::string>();
    } catch (...) {
        throw std::runtime_error("unexpected llama-server response: " +
                                 res->body.substr(0, 300));
    }
}

std::string LlamaServerClient::chat_stream(
    const std::vector<ChatMessage>& messages, double temperature,
    int max_tokens, double repeat_penalty,
    const std::function<bool(const std::string&)>& on_chunk,
    const std::function<bool()>& cancelled) {

    auto p = parse_url(server_url);
    httplib::Client cli(p.host, p.port);
    cli.set_connection_timeout((time_t)timeout);
    cli.set_read_timeout((time_t)timeout);
    cli.set_write_timeout((time_t)timeout);

    std::string payload =
        chat_payload(messages, temperature, max_tokens, repeat_penalty,
                     true).dump();

    std::string full;
    httplib::Request req;
    req.method = "POST";
    req.path = "/v1/chat/completions";
    req.headers = {{"Content-Type", "application/json"},
                   {"Content-Length", std::to_string(payload.size())}};
    req.body = payload;
    req.content_receiver =
        [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
            // SSE lines arrive chunked; buffer and split on \n
            static thread_local std::string buf;
            buf.append(data, len);
            size_t pos;
            while ((pos = buf.find('\n')) != std::string::npos) {
                std::string line = trim(buf.substr(0, pos));
                buf.erase(0, pos + 1);
                if (cancelled && cancelled()) return false;
                if (!starts_with(line, "data:")) continue;
                std::string d = trim(line.substr(5));
                if (d == "[DONE]") return false;
                try {
                    json obj = json::parse(d);
                    std::string content;
                    if (obj.contains("choices") && obj["choices"].is_array() &&
                        !obj["choices"].empty()) {
                        const auto& ch = obj["choices"][0];
                        if (ch.contains("delta") && ch["delta"].is_object() &&
                            ch["delta"].contains("content") &&
                            ch["delta"]["content"].is_string())
                            content = ch["delta"]["content"].get<std::string>();
                    }
                    if (!content.empty()) {
                        full += content;
                        if (on_chunk && !on_chunk(content)) return false;
                    }
                } catch (...) {}
            }
            return true;
        };
    httplib::Response res;
    httplib::Error err = httplib::Error::Success;
    bool ok = cli.send(req, res, err);
    (void)ok;
    (void)err;
    return full;
}

// ---------------- ParkvilleAssistant ----------------

ParkvilleAssistant::ParkvilleAssistant(
    ParkvilleConfig config_, std::unique_ptr<FAQRetriever> retriever_,
    std::unique_ptr<LlamaServerClient> client_,
    std::function<void(const std::string&)> fallback_hook_)
    : config(std::move(config_)),
      retriever(std::move(retriever_)),
      client(std::move(client_)),
      fallback_hook(std::move(fallback_hook_)) {
    if (!retriever)
        retriever = std::make_unique<FAQRetriever>(
            load_faqs(config.faqs_path), config.min_score);
    if (!client)
        client = std::make_unique<LlamaServerClient>(
            config.server_url, config.timeout_seconds);
    prompt_template_ = load_prompt();
}

std::string ParkvilleAssistant::load_prompt() {
    return read_file(config.prompt_path);
}

std::string ParkvilleAssistant::small_talk_response(
    const std::string& question) const {
    if (GREETING_RE.search(question)) return config.greeting_message;
    if (THANKS_RE.search(question)) return config.thanks_message;
    return "";
}

std::vector<ChatMessage> ParkvilleAssistant::build_messages(
    const std::string& question, const std::vector<ScoredFAQ>& results,
    const std::vector<ChatMessage>& history) {
    std::vector<std::string> ctx;
    for (const auto& r : results)
        ctx.push_back("Q: " + r.question + "\nA: " + r.answer);
    std::string system = prompt_template_;
    size_t pos = system.find("{context}");
    if (pos != std::string::npos)
        system.replace(pos, 9, join(ctx, "\n\n"));

    std::vector<ChatMessage> messages;
    messages.push_back({"system", system});
    size_t n = history.size();
    size_t start = n > 8 ? n - 8 : 0;
    for (size_t i = start; i < n; ++i) {
        const auto& t = history[i];
        if ((t.role == "user" || t.role == "assistant") &&
            !trim(t.content).empty())
            messages.push_back({t.role, t.content});
    }
    std::string hint = LANGUAGE_HINTS.at(detect_language(question));
    messages.push_back({"user", hint + "\n" + question});
    return messages;
}

std::string ParkvilleAssistant::answer(
    const std::string& question,
    const std::vector<ChatMessage>& history) {
    std::string small = small_talk_response(question);
    if (!small.empty()) return small;

    auto results = retriever->retrieve(question, (int)config.top_k);
    if (results.empty()) {
        if (fallback_hook) fallback_hook(question);
        return config.fallback_message;
    }
    auto messages = build_messages(question, results, history);
    try {
        return client->chat(messages, config.temperature,
                            config.max_tokens, config.repeat_penalty);
    } catch (...) {
        return UNAVAILABLE_MESSAGE;
    }
}

json check_llm_health(const std::string& base_url_in, double timeout_in) {
    std::string base = base_url_in.empty()
        ? getenv("LLM_BASE_URL") ? getenv("LLM_BASE_URL") : "http://127.0.0.1:9931"
        : base_url_in;
    while (!base.empty() && base.back() == '/') base.pop_back();
    double timeout = timeout_in > 0 ? timeout_in : 10.0;
    timeout = std::min(timeout, 10.0);
    json result = {{"ok", false}, {"url", base},
                   {"model", nullptr}, {"error", ""}};
    httplib::Client cli(base);
    cli.set_connection_timeout(timeout);
    cli.set_read_timeout(timeout);
    cli.set_write_timeout(timeout);
    for (const char* path : {"/health", "/v1/models"}) {
        auto res = cli.Get(path);
        if (!res) {
            auto e = res.error();
            const char* msg =
                e == httplib::Error::Connection ? "connection refused"
                : e == httplib::Error::ConnectionTimeout ? "connection timeout"
                : e == httplib::Error::Read ? "read timeout"
                : e == httplib::Error::Write ? "write error"
                : e == httplib::Error::Canceled ? "cancelled"
                : "error";
            result["error"] = std::string(path) + ": " + msg;
            continue;
        }
        if (res->status == 404 || res->status >= 500) {
            result["error"] = "HTTP " + std::to_string(res->status) + " on " + path;
            continue;
        }
        if (res->status >= 400) {
            result["error"] = "HTTP " + std::to_string(res->status) + " on " + path;
            continue;
        }
        result["ok"] = true;
        if (std::string(path) == "/v1/models") {
            try {
                auto data = json::parse(res->body);
                if (data.contains("data") && data["data"].is_array()
                    && !data["data"].empty())
                    result["model"] = data["data"][0].value("id", "");
            } catch (...) {}
        }
        return result;
    }
    return result;
}

}  // namespace pk
