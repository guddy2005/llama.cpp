#include "config.h"

#include <cstdlib>
#include <fstream>
#include <map>

#if defined(_WIN32)
extern char** environ;
#else
#include <unistd.h>
#endif

namespace pk {
namespace {

std::map<std::string, std::string> g_env;
bool g_loaded = false;

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void load_dotenv(const std::string& path) {
    std::ifstream in(path);
    if (!in) return;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));
        if (val.size() >= 2 && val.front() == '"' && val.back() == '"')
            val = val.substr(1, val.size() - 2);
        if (g_env.find(key) == g_env.end()) g_env[key] = val;
    }
}

void ensure_loaded(const std::string& env_file) {
    if (g_loaded) return;
    g_loaded = true;
    if (!env_file.empty()) load_dotenv(env_file);
    else {
        load_dotenv(".env");
        load_dotenv("../.env");
    }
    // real environment always wins over .env
    for (char** e = environ; e && *e; ++e) {
        std::string s = *e;
        size_t eq = s.find('=');
        if (eq != std::string::npos) g_env[s.substr(0, eq)] = s.substr(eq + 1);
    }
}

std::string env_str(const std::string& key, const std::string& dflt = "") {
    auto it = g_env.find(key);
    if (it != g_env.end() && !it->second.empty()) return it->second;
    // case-insensitive fallback (pydantic-settings case_sensitive=False)
    for (auto& kv : g_env) {
        std::string k = kv.first;
        for (auto& c : k) c = (char)tolower((unsigned char)c);
        if (k == key) {
            std::string lk = key;
            for (auto& c : lk) c = (char)tolower((unsigned char)c);
            if (k == lk && !kv.second.empty()) return kv.second;
        }
    }
    return dflt;
}

int env_int(const std::string& key, int dflt) {
    std::string v = env_str(key);
    if (v.empty()) return dflt;
    try { return std::stoi(v); } catch (...) { return dflt; }
}

double env_double(const std::string& key, double dflt) {
    std::string v = env_str(key);
    if (v.empty()) return dflt;
    try { return std::stod(v); } catch (...) { return dflt; }
}

bool env_bool(const std::string& key, bool dflt) {
    std::string v = env_str(key);
    if (v.empty()) return dflt;
    for (auto& c : v) c = (char)tolower((unsigned char)c);
    return v == "1" || v == "true" || v == "yes" || v == "on";
}

}  // namespace

Settings load_settings(const std::string& env_file) {
    ensure_loaded(env_file);
    Settings s;
    s.app_name = env_str("APP_NAME", s.app_name);
    s.app_env = env_str("APP_ENV", s.app_env);
    s.debug = env_bool("DEBUG", s.debug);

    s.db_host = env_str("DB_HOST");
    s.db_port = env_int("DB_PORT", 3306);
    s.db_name = env_str("DB_NAME");
    s.db_user = env_str("DB_USER");
    s.db_password = env_str("DB_PASSWORD");

    s.llm_base_url = env_str("LLM_BASE_URL", s.llm_base_url);
    while (!s.llm_base_url.empty() && s.llm_base_url.back() == '/')
        s.llm_base_url.pop_back();
    s.llm_model = env_str("LLM_MODEL", s.llm_model);
    s.llm_timeout = env_double("LLM_TIMEOUT", s.llm_timeout);
    s.llm_n_ctx = env_int("LLM_N_CTX", s.llm_n_ctx);
    s.llm_context_size = env_int("LLM_CONTEXT_SIZE", s.llm_context_size);

    s.max_history_turns = env_int("MAX_HISTORY_TURNS", s.max_history_turns);
    s.max_response_tokens = env_int("MAX_RESPONSE_TOKENS", s.max_response_tokens);
    s.summary_threshold = env_int("SUMMARY_THRESHOLD", s.summary_threshold);
    s.summary_keep = env_int("SUMMARY_KEEP", s.summary_keep);
    s.history_window = env_int("HISTORY_WINDOW", s.history_window);
    s.context_safety_margin = env_int("CONTEXT_SAFETY_MARGIN", s.context_safety_margin);
    s.tokenizer_ratio = env_double("TOKENIZER_RATIO", s.tokenizer_ratio);

    s.knowledge_base_path = env_str("KNOWLEDGE_BASE_PATH", s.knowledge_base_path);
    s.sales_script_path = env_str("SALES_SCRIPT_PATH", s.sales_script_path);
    s.leads_dir = env_str("LEADS_DIR", s.leads_dir);
    s.api_port = env_int("API_PORT", s.api_port);

    s.mysql_host = env_str("MYSQL_HOST");
    s.mysql_port = env_int("MYSQL_PORT", 3306);
    s.mysql_user = env_str("MYSQL_USER");
    s.mysql_password = env_str("MYSQL_PASSWORD");
    s.mysql_database = env_str("MYSQL_DATABASE");
    return s;
}

}  // namespace pk
