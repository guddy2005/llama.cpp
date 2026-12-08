// HTTP API layer, ported from parkville/api/app.py.
// Thin wrapper over ParkvilleAgent / ParkvilleAssistant: request
// validation, JSON shaping, SSE streaming and generation cancel.
// No retrieval, prompt or generation logic lives here.

#include "api.h"

#include "config.h"
#include "llama_client.h"
#include "leads.h"
#include "memory_engine.h"
#include "models.h"
#include "orchestrator.h"
#include "repository.h"
#include "util.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>

namespace pk {
namespace {

constexpr const char* XLSX_MEDIA =
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

std::string uuid_hex() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* d = "0123456789abcdef";
    std::string s;
    s.reserve(32);
    for (int i = 0; i < 4; ++i) {
        uint64_t v = rng();
        for (int k = 15; k >= 0; --k) s += d[(v >> (k * 4)) & 0xf];
    }
    return s;
}

double round1(double v) { return std::round(v * 10.0) / 10.0; }

bool truthy(const json& j) {
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_string()) {
        std::string v = to_lower(j.get<std::string>());
        return v == "true" || v == "yes" || v == "1";
    }
    if (j.is_number()) return j.get<double>() != 0.0;
    return false;
}

bool call_ended_flag(const SessionState& st) {
    return st.entities.is_object() &&
           st.entities.contains("_call_ended") &&
           truthy(st.entities.at("_call_ended"));
}

std::string first_existing(std::initializer_list<const char*> paths) {
    for (const char* p : paths)
        if (file_exists(p)) return p;
    return "";
}

// word-boundary chunks for the legacy SSE path (parity with _chunk_text)
std::vector<std::string> chunk_text(const std::string& text, size_t size = 160) {
    std::vector<std::string> chunks;
    std::string buf;
    std::istringstream in(text);
    std::string word;
    while (in >> word) {
        if (buf.size() + word.size() + 1 > size && !buf.empty()) {
            chunks.push_back(buf);
            buf = word;
        } else {
            buf = buf.empty() ? word : buf + " " + word;
        }
    }
    if (!buf.empty()) chunks.push_back(buf);
    return chunks;
}

void send_json(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(), "application/json; charset=utf-8");
}

json err_json(const char* msg) {
    return json{{"success", false}, {"error", msg}};
}

struct GenControl {
    std::atomic<bool> cancel{false};
    std::atomic<bool> done{false};
};

struct App {
    explicit App(const Settings& s) : settings(s) {}

    Settings settings;
    std::unique_ptr<ParkvilleAgent> agent;
    std::unique_ptr<ParkvilleAssistant> legacy;
    bool legacy_mode = false;

    std::set<std::string> active_calls;
    std::mutex calls_mu;

    std::map<std::string, std::shared_ptr<GenControl>> gens;
    std::mutex gens_mu;

    // session caches inside MemoryEngine are not thread-safe; serialize
    // agent calls the same way the Python GIL effectively did
    std::mutex agent_mu;

    std::string test_page;
};

std::unique_ptr<ParkvilleAgent> default_agent(const Settings& s) {
    AgentConfig cfg;
    cfg.faqs_path = s.knowledge_base_path;
    cfg.agent_prompt_path = first_existing(
        {"parkville/config/agent_prompt.txt",
         "config/agent_prompt.txt"});
    cfg.sales_script_path = s.sales_script_path;
    cfg.top_k = 3;
    cfg.min_score = 0.5;
    cfg.temperature = 0.3;
    cfg.max_tokens = s.max_response_tokens;
    cfg.repeat_penalty = 1.1;
    cfg.timeout_seconds = s.llm_timeout;
    cfg.server_url = s.llm_base_url;
    cfg.history_limit = s.max_history_turns;
    cfg.history_window = s.history_window;
    cfg.llm_context_size = s.llm_context_size;
    cfg.context_safety_margin = s.context_safety_margin;
    cfg.tokenizer_ratio = s.tokenizer_ratio;
    cfg.summary_threshold = s.summary_threshold;
    cfg.summary_keep = s.summary_keep;

    auto mem = std::make_unique<MemoryEngine>(nullptr, create_repository());
    return std::make_unique<ParkvilleAgent>(
        cfg, nullptr, std::move(mem), nullptr, nullptr, nullptr,
        nullptr, BookingHandler{}, nullptr);
}

std::unique_ptr<ParkvilleAssistant> default_assistant(const Settings& s) {
    ParkvilleConfig pc;
    pc.server_url = s.llm_base_url;
    pc.timeout_seconds = s.llm_timeout;
    pc.max_tokens = s.max_response_tokens;
    pc.faqs_path = first_existing(
        {s.knowledge_base_path.c_str(),
         "parkville/knowledge_base/kb.json",
         "knowledge_base/kb.json"});
    if (pc.faqs_path.empty()) pc.faqs_path = s.knowledge_base_path;
    pc.prompt_path = first_existing(
        {"parkville/config/parkville_prompt.txt",
         "config/parkville_prompt.txt",
         "parkville/rag/prompt.txt"});
    if (pc.prompt_path.empty())
        pc.prompt_path = "parkville/config/parkville_prompt.txt";
    return std::make_unique<ParkvilleAssistant>(pc);
}

std::string read_body_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool parse_json_body(const httplib::Request& req, json* out,
                     httplib::Response& res) {
    try {
        *out = json::parse(req.body.empty() ? "{}" : req.body);
        return true;
    } catch (...) {
        send_json(res, 400, err_json("invalid JSON body"));
        return false;
    }
}

std::string jstr_or(const json& j, const char* k,
                    const std::string& dflt = "") {
    if (!j.is_object() || !j.contains(k) || j[k].is_null()) return dflt;
    if (j[k].is_string()) return j[k].get<std::string>();
    return j[k].dump();
}

// reply -> the exact JSON shape the Python endpoints return
json reply_json(const AgentReply& r, bool with_extras = true) {
    json j{{"success", true},
           {"answer", r.answer},
           {"session_id", r.session_id},
           {"intent", r.intent},
           {"stage", r.stage},
           {"engine", r.engine},
           {"latency_ms", round1(r.latency_ms)}};
    if (with_extras) {
        j["interests"] = r.interests;
        j["lead"] = r.lead;
        j["timings"] = r.timings;
    }
    return j;
}

void register_routes(httplib::Server& svr, App& app) {
    // ---- health -------------------------------------------------------
    svr.Get("/api/health", [&](const httplib::Request&, httplib::Response& res) {
        Settings& s = app.settings;
        std::vector<std::string> missing;
        if (s.effective_db_host().empty()) missing.push_back("DB_HOST");
        if (s.effective_db_name().empty()) missing.push_back("DB_NAME");
        if (s.effective_db_user().empty()) missing.push_back("DB_USER");
        send_json(res, 200, json{
            {"success", true},
            {"app", s.app_name},
            {"env", s.app_env},
            {"config_warnings", missing},
            {"llm", check_llm_health()},
            {"db", check_database()},
        });
    });

    svr.Get("/api/agent/metrics", [&](const httplib::Request&,
                                      httplib::Response& res) {
        if (!app.agent) {
            send_json(res, 501, err_json("metrics require the agent orchestrator"));
            return;
        }
        std::lock_guard<std::mutex> lk(app.agent_mu);
        send_json(res, 200, json{{"success", true},
                                 {"metrics", app.agent->metrics()}});
    });

    // TEMPORARY: test page for the sales agent (parity with Python).
    svr.Get("/agent-test", [&](const httplib::Request&, httplib::Response& res) {
        if (!app.test_page.empty()) {
            std::string body = read_body_file(app.test_page);
            if (!body.empty()) {
                res.set_content(body, "text/html; charset=utf-8");
                return;
            }
        }
        send_json(res, 404, err_json("test page not found"));
    });

    // ---- simulated call lifecycle --------------------------------------
    svr.Post("/api/call/start", [&](const httplib::Request& req,
                                    httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        if (!app.agent) {
            send_json(res, 501, err_json("calls require the agent orchestrator"));
            return;
        }
        std::string sid = jstr_or(body, "session_id");
        std::string lang = jstr_or(body, "language");

        {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            // sweep stale entries so abandoned calls cannot block forever
            for (auto it = app.active_calls.begin();
                 it != app.active_calls.end();) {
                try {
                    SessionState& st = app.agent->memory->load(*it);
                    if (call_ended_flag(st) || st.stage == "closed" ||
                        st.history.empty())
                        it = app.active_calls.erase(it);
                    else ++it;
                } catch (...) {
                    it = app.active_calls.erase(it);
                }
            }

            if (!sid.empty() && app.active_calls.count(sid)) {
                SessionState& st = app.agent->memory->load(sid);
                std::string last;
                for (auto it = st.history.rbegin(); it != st.history.rend(); ++it)
                    if (it->role == "assistant" && !trim(it->content).empty()) {
                        last = it->content;
                        break;
                    }
                send_json(res, 200, json{
                    {"success", true}, {"resumed", true},
                    {"answer", last}, {"session_id", sid},
                    {"intent", "call_resume"}, {"stage", st.stage},
                    {"engine", "resume"}, {"latency_ms", 0.0},
                    {"interests", json::array()}});
                return;
            }
            if (!app.active_calls.empty() && sid.empty()) {
                send_json(res, 409, err_json("a call is already active"));
                return;
            }
            if (!sid.empty()) {
                SessionState& st = app.agent->memory->load(sid);
                if (call_ended_flag(st)) {
                    send_json(res, 409,
                              err_json("this call has ended - start a new call"));
                    return;
                }
                if (!st.history.empty()) {
                    send_json(res, 409,
                              err_json("session already has a conversation"));
                    return;
                }
            }
        }

        AgentReply reply;
        try {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            reply = app.agent->start_call(sid, lang);
        } catch (...) {
            send_json(res, 500, err_json("internal server error"));
            return;
        }
        {
            std::lock_guard<std::mutex> lk(app.calls_mu);
            app.active_calls.insert(reply.session_id);
        }
        send_json(res, 200, reply_json(reply, false));
    });

    svr.Post("/api/call/end", [&](const httplib::Request& req,
                                   httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        if (!app.agent) {
            send_json(res, 501, err_json("calls require the agent orchestrator"));
            return;
        }
        std::string sid = jstr_or(body, "session_id");
        if (sid.empty()) {
            send_json(res, 422, err_json("session_id: Field required"));
            return;
        }
        bool was_active;
        SessionState* st_ptr = nullptr;
        SessionState st_copy;
        try {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            {
                std::lock_guard<std::mutex> clk(app.calls_mu);
                was_active = app.active_calls.erase(sid) > 0;
            }
            SessionState& st = app.agent->memory->load(sid);
            if (!call_ended_flag(st)) {
                st.entities["_call_ended"] = true;
                app.agent->memory->repository()->save(st);
            }
            app.agent->memory->evict(sid);
            st_copy = st;  // snapshot after evict-safe fields
            st_ptr = &st_copy;
        } catch (...) {
            send_json(res, 500, err_json("internal server error"));
            return;
        }
        SessionState& st = *st_ptr;
        json lead = json();
        auto it = st.entities.find("lead_id");
        if (it != st.entities.end() && it->is_string() &&
            !it->get<std::string>().empty()) {
            try {
                Lead l;
                if (app.agent->leads &&
                    app.agent->leads->get(it->get<std::string>(), &l))
                    lead = lead_summary_dict(&l);
            } catch (...) {}
        }
        send_json(res, 200, json{
            {"success", true},
            {"session_id", sid},
            {"was_active", was_active},
            {"call_ended", true},
            {"stage", st.stage},
            {"turns", (int)st.history.size() / 2},
            {"lead", lead},
            {"memory", app.agent->memory->memory_summary(st)},
        });
    });

    // ---- lead management -----------------------------------------------
    auto leads_available = [&]() {
        return app.agent && app.agent->leads;
    };

    svr.Get("/api/leads", [&](const httplib::Request&,
                              httplib::Response& res) {
        if (!leads_available()) {
            send_json(res, 501, err_json("lead store unavailable"));
            return;
        }
        try {
            std::vector<Lead> list;
            {
                std::lock_guard<std::mutex> lk(app.agent_mu);
                list = app.agent->leads->list();
            }
            send_json(res, 200, json{
                {"success", true},
                {"leads", leads_to_jsonable(list)},
                {"count", (int)list.size()}});
        } catch (...) {
            send_json(res, 500, err_json("internal server error"));
        }
    });

    svr.Get("/api/leads/export", [&](const httplib::Request&,
                                     httplib::Response& res) {
        if (!leads_available()) {
            send_json(res, 501, err_json("lead store unavailable"));
            return;
        }
        std::string path;
        try {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            path = app.agent->leads->export_xlsx();
        } catch (...) {
            send_json(res, 500, err_json("could not generate workbook"));
            return;
        }
        std::string data = read_body_file(path);
        if (data.empty()) {
            send_json(res, 500, err_json("could not generate workbook"));
            return;
        }
        res.set_content(data, XLSX_MEDIA);
        res.set_header("Content-Disposition",
                       "attachment; filename=\"parkville_leads.xlsx\"");
    });

    // ---- history --------------------------------------------------------
    auto history_repo = [&]() -> SessionRepository* {
        return app.agent ? app.agent->memory->repository() : nullptr;
    };

    svr.Get("/api/history", [&](const httplib::Request& req,
                                httplib::Response& res) {
        if (!app.agent) {
            send_json(res, 501, err_json("history requires the agent orchestrator"));
            return;
        }
        SessionRepository* repo = history_repo();
        if (!repo) {
            send_json(res, 501,
                      err_json("repository does not keep chat history"));
            return;
        }
        std::string sid = req.has_param("session_id")
            ? req.get_param_value("session_id") : "";
        int limit = 100;
        if (req.has_param("limit"))
            try { limit = std::stoi(req.get_param_value("limit")); }
            catch (...) {}
        limit = std::min(limit, 500);
        bool ended = false;
        if (!sid.empty()) {
            try {
                std::lock_guard<std::mutex> lk(app.agent_mu);
                ended = call_ended_flag(app.agent->memory->load(sid));
            } catch (...) {}
        }
        json msgs = json::array();
        try {
            for (const auto& h : repo->list_history(sid, limit))
                msgs.push_back({{"session_id", h.session_id},
                                {"role", h.role},
                                {"content", h.content},
                                {"created_at", h.created_at}});
        } catch (...) {}
        send_json(res, 200, json{{"success", true},
                                 {"call_ended", ended},
                                 {"messages", msgs}});
    });

    svr.Get("/api/history/sessions", [&](const httplib::Request& req,
                                         httplib::Response& res) {
        if (!app.agent) {
            send_json(res, 501, err_json("history requires the agent orchestrator"));
            return;
        }
        SessionRepository* repo = history_repo();
        if (!repo) {
            send_json(res, 501,
                      err_json("repository does not keep chat history"));
            return;
        }
        int limit = 50;
        if (req.has_param("limit"))
            try { limit = std::stoi(req.get_param_value("limit")); }
            catch (...) {}
        limit = std::min(limit, 200);
        json sessions = json::array();
        try {
            for (const auto& h : repo->list_sessions(limit))
                sessions.push_back({{"session_id", h.session_id},
                                    {"messages", h.messages},
                                    {"started_at", h.started_at},
                                    {"last_at", h.created_at}});
        } catch (...) {}
        send_json(res, 200, json{{"success", true},
                                 {"sessions", sessions}});
    });

    // ---- chat -----------------------------------------------------------
    auto chat_precheck = [&](const json& body, httplib::Response& res,
                             std::string* question) -> bool {
        *question = trim(jstr_or(body, "question"));
        if (question->empty()) {
            send_json(res, 400,
                      err_json("question must not be empty"));
            return false;
        }
        std::string sid = jstr_or(body, "session_id");
        if (!sid.empty() && app.agent) {
            try {
                std::lock_guard<std::mutex> lk(app.agent_mu);
                if (call_ended_flag(app.agent->memory->load(sid))) {
                    send_json(res, 409, err_json("this call has ended"));
                    return false;
                }
            } catch (...) {}
        }
        return true;
    };

    svr.Post("/api/chat", [&](const httplib::Request& req,
                              httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        std::string question;
        if (!chat_precheck(body, res, &question)) return;
        if (app.legacy_mode) {
            try {
                std::string answer = app.legacy->answer(question);
                send_json(res, 200, json{{"success", true},
                                         {"answer", answer}});
            } catch (...) {
                send_json(res, 500, err_json("internal server error"));
            }
            return;
        }
        try {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            AgentReply r = app.agent->respond(
                jstr_or(body, "session_id"), question);
            send_json(res, 200, reply_json(r));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[parkville-agent] /api/chat error: %s\n",
                         e.what());
            send_json(res, 500, err_json("internal server error"));
        } catch (...) {
            send_json(res, 500, err_json("internal server error"));
        }
    });

    svr.Post("/api/chat/open", [&](const httplib::Request& req,
                                   httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        if (app.legacy_mode) {
            send_json(res, 400,
                      err_json("proactive open requires the agent"));
            return;
        }
        try {
            std::lock_guard<std::mutex> lk(app.agent_mu);
            AgentReply r = app.agent->start_conversation(
                jstr_or(body, "session_id"));
            send_json(res, 200, reply_json(r, false));
        } catch (...) {
            send_json(res, 500, err_json("internal server error"));
        }
    });

    // generation registry for SSE cancel
    svr.Post("/api/chat/cancel", [&](const httplib::Request& req,
                                     httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        std::string gid = jstr_or(body, "generation_id");
        if (gid.empty()) {
            send_json(res, 422,
                      err_json("generation_id: Field required"));
            return;
        }
        std::shared_ptr<GenControl> ctl;
        {
            std::lock_guard<std::mutex> lk(app.gens_mu);
            auto it = app.gens.find(gid);
            if (it != app.gens.end()) ctl = it->second;
        }
        if (!ctl) {
            send_json(res, 200, json{{"success", true},
                                     {"cancelled", false}});
            return;
        }
        ctl->cancel = true;
        // wait until the pipeline records the interrupted turn
        for (int i = 0; i < 300 && !ctl->done.load(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        send_json(res, 200, json{{"success", true},
                                 {"cancelled", true}});
    });

    // SSE chat stream. meta/ack/delta events flow as they happen; the
    // final event carries the evaluated reply which may differ from
    // the streamed deltas ("revised" flags that replacement).
    svr.Post("/api/chat/stream", [&](const httplib::Request& req,
                                     httplib::Response& res) {
        json body;
        if (!parse_json_body(req, &body, res)) return;
        std::string question;
        if (!chat_precheck(body, res, &question)) return;
        std::string gid = jstr_or(body, "generation_id");
        if (gid.empty()) gid = uuid_hex();
        std::string sid = jstr_or(body, "session_id");

        if (app.legacy_mode) {
            std::string answer;
            try {
                answer = app.legacy->answer(question);
            } catch (...) {
                send_json(res, 500, err_json("internal server error"));
                return;
            }
            res.set_chunked_content_provider(
                "text/event-stream",
                [&, answer](size_t, httplib::DataSink& sink) -> bool {
                    auto emit = [&](const json& j) {
                        std::string s = "data: " + j.dump() + "\n\n";
                        sink.write(s.data(), s.size());
                    };
                    emit(json{{"type", "meta"},
                              {"generation_id", gid},
                              {"session_id", nullptr},
                              {"intent", ""}, {"stage", ""},
                              {"engine", "legacy"}, {"latency_ms", 0}});
                    for (const auto& c : chunk_text(answer))
                        emit(json{{"type", "delta"}, {"text", c}});
                    emit(json{{"type", "final"}, {"answer", answer},
                              {"engine", "legacy"}});
                    return false;
                },
                [](bool) {});
            return;
        }

        auto ctl = std::make_shared<GenControl>();
        {
            std::lock_guard<std::mutex> lk(app.gens_mu);
            app.gens[gid] = ctl;
        }

        res.set_chunked_content_provider(
            "text/event-stream",
            [&, ctl](size_t, httplib::DataSink& sink) -> bool {
                auto emit = [&](const json& j) -> bool {
                    if (!sink.is_writable()) return false;
                    std::string s = "data: " + j.dump() + "\n\n";
                    sink.write(s.data(), s.size());
                    return true;
                };
                AgentReply reply;
                bool ok = true;
                {
                    std::lock_guard<std::mutex> lk(app.agent_mu);
                    try {
                        app.agent->respond_stream(
                            sid, question, &reply,
                            [&](const std::string& kind,
                                const std::string& text,
                                const AgentReply* r) {
                                if (kind == "meta")
                                    emit(json{{"type", "meta"},
                                              {"generation_id", gid},
                                              {"session_id", text}});
                                else if (kind == "ack")
                                    emit(json{{"type", "ack"},
                                              {"generation_id", gid},
                                              {"text", text}});
                                else if (kind == "delta")
                                    emit(json{{"type", "delta"},
                                              {"text", text}});
                                else if (kind == "final" && r)
                                    emit(json{
                                        {"type", "final"},
                                        {"generation_id", gid},
                                        {"answer", r->answer},
                                        {"session_id", r->session_id},
                                        {"intent", r->intent},
                                        {"stage", r->stage},
                                        {"engine", r->engine},
                                        {"cancelled",
                                         r->engine == "cancelled"},
                                        {"revised",
                                         !r->streamed_text.empty() &&
                                             r->answer != r->streamed_text},
                                        {"latency_ms", round1(r->latency_ms)},
                                        {"interests", r->interests},
                                        {"lead", r->lead},
                                        {"timings", r->timings}});
                            },
                            [&]() { return ctl->cancel.load(); },
                            /*stream_tokens=*/true,
                            /*instant_ack=*/true);
                    } catch (...) {
                        ok = false;
                    }
                }
                if (!ok) {
                    emit(json{{"type", "error"},
                              {"error", "internal server error"}});
                } else if (!reply.session_id.empty() ||
                           !reply.answer.empty()) {
                    // final already emitted by the pipeline sink
                }
                ctl->done = true;
                {
                    std::lock_guard<std::mutex> lk(app.gens_mu);
                    app.gens.erase(gid);
                }
                return false;
            },
            [ctl](bool) { ctl->done = true; });
    });
}

}  // namespace

int run_api_server(const Settings& settings) {
    App app(settings);
    app.test_page = first_existing(
        {"parkville/tests/sales_agent_test.html",
         "tests/sales_agent_test.html",
         "../parkville/tests/sales_agent_test.html"});

    // production path is the agent; legacy assistant only when explicitly
    // requested via PARKVILLE_LEGACY_ASSISTANT=1
    const char* legacy = getenv("PARKVILLE_LEGACY_ASSISTANT");
    if (legacy && (std::string(legacy) == "1" ||
                   to_lower(legacy) == "true")) {
        app.legacy_mode = true;
        app.legacy = default_assistant(settings);
    } else {
        app.agent = default_agent(settings);
    }

    httplib::Server svr;
    svr.set_payload_max_length(8 * 1024 * 1024);
    register_routes(svr, app);

    int port = settings.api_port;
    std::fprintf(stderr, "[parkville-agent] listening on 0.0.0.0:%d "
                         "(%s mode)\n", port,
                 app.legacy_mode ? "legacy" : "agent");
    return svr.listen("0.0.0.0", port) ? 0 : 1;
}

}  // namespace pk
