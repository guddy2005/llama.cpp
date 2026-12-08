#pragma once

#include <string>

namespace pk {

// Central configuration, ported from parkville/config/settings.py.
// Values come from the process environment plus an optional .env file
// (KEY=VALUE lines, '#' comments, no quoting required).
struct Settings {
    std::string app_name = "Parkville AI Agent";
    std::string app_env = "development";
    bool debug = true;

    // database (canonical DB_* names; MYSQL_* accepted as aliases)
    std::string db_host;
    int db_port = 3306;
    std::string db_name;
    std::string db_user;
    std::string db_password;

    // llama.cpp server (OpenAI-compatible endpoint)
    std::string llm_base_url = "http://127.0.0.1:9931";
    std::string llm_model = "qwen3.5-2b";
    double llm_timeout = 120.0;
    int llm_n_ctx = 4096;        // recommended -c for llama-server
    int llm_context_size = 0;    // 0 = auto-detect from server /props

    // agent tuning
    int max_history_turns = 4;
    int max_response_tokens = 112;
    int summary_threshold = 24;
    int summary_keep = 12;
    int history_window = 16;     // candidate turns; token budget trims
    int context_safety_margin = 96;
    double tokenizer_ratio = 3.2;// chars/token fallback estimate

    // asset paths (relative to cwd or absolute)
    std::string knowledge_base_path = "knowledge_base/kb.json";
    std::string sales_script_path = "config/sales_script.json";
    std::string leads_dir = "leads";
    int api_port = 8000;

    // legacy MYSQL_* aliases
    std::string mysql_host;
    int mysql_port = 3306;
    std::string mysql_user;
    std::string mysql_password;
    std::string mysql_database;

    // derived helpers (mirror Python properties)
    std::string effective_db_host() const { return !db_host.empty() ? db_host : mysql_host; }
    int effective_db_port() const { return db_port ? db_port : mysql_port; }
    std::string effective_db_name() const { return !db_name.empty() ? db_name : mysql_database; }
    std::string effective_db_user() const { return !db_user.empty() ? db_user : mysql_user; }
    std::string effective_db_password() const { return !db_password.empty() ? db_password : mysql_password; }
    bool db_configured() const {
        return !effective_db_host().empty() && !effective_db_name().empty()
               && !effective_db_user().empty();
    }
};

// Loads settings from env + .env file (searched at ./.env and ../.env).
Settings load_settings(const std::string& env_file = "");

// Probe the llama-server. Tries /health, falls back to /v1/models.
// Never throws. Returns JSON: {"ok": bool, "url", "model", "error"}.
// Implemented in llama_client.cpp to avoid a circular dependency.
}  // namespace pk
