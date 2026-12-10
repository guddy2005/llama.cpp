#include "repository.h"

#include "config.h"
#include "util.h"

#include <algorithm>
#include <map>
#include <set>

namespace pk {
namespace {

// Reserved keys inside the entities JSON column (no schema migration).
const char* SHARED_KEY = "__shared_topics__";
const char* SUMMARY_KEY = "__summary__";
const char* ASKED_KEY = "__asked_followups__";
const char* CONV_KEY = "__conv_state__";

const char* CONV_FIELDS[] = {
    "call_permission", "customer_goal", "customer_priorities",
    "known_answers", "current_topic", "last_customer_concern",
    "sales_readiness", "next_best_action", "primary_buying_priority",
    "secondary_interests", "buying_purpose", "stated_concerns",
    "benefits_already_explained", "unresolved_concerns",
    "site_visit_interest",
};
const size_t CONV_FIELD_COUNT = sizeof(CONV_FIELDS) / sizeof(CONV_FIELDS[0]);

json loads_or(const std::string& s, const json& dflt) {
    if (s.empty()) return dflt;
    try { return json::parse(s); } catch (...) { return dflt; }
}

std::vector<std::string> jstr_list(const json& j) {
    std::vector<std::string> out;
    if (j.is_array())
        for (const auto& v : j) if (v.is_string()) out.push_back(v.get<std::string>());
    return out;
}

// ---- SessionState <-> row serialization (shared by both repos) ----

json state_to_entities(const SessionState& st) {
    json entities = st.entities.is_object() ? st.entities : json::object();
    entities[SHARED_KEY] = st.shared_topics;
    entities[SUMMARY_KEY] = st.summary;
    entities[ASKED_KEY] = st.asked_followups;
    json conv = json::object();
    for (size_t i = 0; i < CONV_FIELD_COUNT; ++i) {
        const char* f = CONV_FIELDS[i];
        std::string k = f;
        if (k == "call_permission") conv[f] = st.call_permission;
        else if (k == "customer_goal") conv[f] = st.customer_goal;
        else if (k == "customer_priorities") conv[f] = st.customer_priorities;
        else if (k == "known_answers") conv[f] = st.known_answers;
        else if (k == "current_topic") conv[f] = st.current_topic;
        else if (k == "last_customer_concern") conv[f] = st.last_customer_concern;
        else if (k == "sales_readiness") conv[f] = st.sales_readiness;
        else if (k == "next_best_action") conv[f] = st.next_best_action;
        else if (k == "primary_buying_priority") conv[f] = st.primary_buying_priority;
        else if (k == "secondary_interests") conv[f] = st.secondary_interests;
        else if (k == "buying_purpose") conv[f] = st.buying_purpose;
        else if (k == "stated_concerns") conv[f] = st.stated_concerns;
        else if (k == "benefits_already_explained") conv[f] = st.benefits_already_explained;
        else if (k == "unresolved_concerns") conv[f] = st.unresolved_concerns;
        else if (k == "site_visit_interest") conv[f] = st.site_visit_interest;
    }
    entities[CONV_KEY] = conv;
    return entities;
}

void entities_to_state(json entities, SessionState& st) {
    if (!entities.is_object()) entities = json::object();
    if (entities.contains(SHARED_KEY)) {
        st.shared_topics = jstr_list(entities[SHARED_KEY]);
        entities.erase(SHARED_KEY);
    }
    if (entities.contains(SUMMARY_KEY)) {
        auto& v = entities[SUMMARY_KEY];
        st.summary = v.is_string() ? v.get<std::string>() : "";
        entities.erase(SUMMARY_KEY);
    }
    if (entities.contains(ASKED_KEY)) {
        st.asked_followups = jstr_list(entities[ASKED_KEY]);
        entities.erase(ASKED_KEY);
    }
    if (entities.contains(CONV_KEY)) {
        json conv = entities[CONV_KEY];
        entities.erase(CONV_KEY);
        if (conv.is_object()) {
            auto gs = [&](const char* k) -> std::string {
                auto it = conv.find(k);
                return it != conv.end() && it->is_string() ? it->get<std::string>() : "";
            };
            auto gl = [&](const char* k) -> std::vector<std::string> {
                auto it = conv.find(k);
                return it != conv.end() ? jstr_list(*it) : std::vector<std::string>{};
            };
            auto it = conv.find("call_permission");
            if (it != conv.end()) st.call_permission = it->is_string() ? it->get<std::string>() : st.call_permission;
            it = conv.find("customer_goal");
            if (it != conv.end() && it->is_string()) st.customer_goal = it->get<std::string>();
            it = conv.find("customer_priorities");
            if (it != conv.end()) st.customer_priorities = jstr_list(*it);
            it = conv.find("known_answers");
            if (it != conv.end()) st.known_answers = jstr_list(*it);
            it = conv.find("current_topic");
            if (it != conv.end() && it->is_string()) st.current_topic = it->get<std::string>();
            it = conv.find("last_customer_concern");
            if (it != conv.end() && it->is_string()) st.last_customer_concern = it->get<std::string>();
            it = conv.find("sales_readiness");
            if (it != conv.end() && it->is_string()) st.sales_readiness = it->get<std::string>();
            it = conv.find("next_best_action");
            if (it != conv.end() && it->is_string()) st.next_best_action = it->get<std::string>();
            it = conv.find("primary_buying_priority");
            if (it != conv.end() && it->is_string()) st.primary_buying_priority = it->get<std::string>();
            it = conv.find("secondary_interests");
            if (it != conv.end()) st.secondary_interests = jstr_list(*it);
            it = conv.find("buying_purpose");
            if (it != conv.end() && it->is_string()) st.buying_purpose = it->get<std::string>();
            it = conv.find("stated_concerns");
            if (it != conv.end()) st.stated_concerns = jstr_list(*it);
            it = conv.find("benefits_already_explained");
            if (it != conv.end()) st.benefits_already_explained = jstr_list(*it);
            it = conv.find("unresolved_concerns");
            if (it != conv.end()) st.unresolved_concerns = jstr_list(*it);
            it = conv.find("site_visit_interest");
            if (it != conv.end()) st.site_visit_interest = it->is_boolean() ? it->get<bool>() : st.site_visit_interest;
        }
    }
    st.entities = entities;
}

}  // namespace

// ---------------- InMemoryRepository ----------------

bool InMemoryRepository::load(const std::string& session_id,
                              SessionState* out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = states_.find(session_id);
    if (it == states_.end()) return false;
    *out = it->second;
    return true;
}

void InMemoryRepository::save(const SessionState& state) {
    std::lock_guard<std::mutex> lk(mu_);
    states_[state.session_id] = state;
    messages_.emplace(state.session_id, std::vector<ChatTurn>{});
}

void InMemoryRepository::append_message(const std::string& session_id,
                                        const std::string& role,
                                        const std::string& content) {
    std::lock_guard<std::mutex> lk(mu_);
    ChatTurn t{role, content, utcnow_iso()};
    messages_[session_id].push_back(t);
    history.push_back({session_id, role, content, t.created_at});
}

std::vector<ChatTurn> InMemoryRepository::list_messages(
    const std::string& session_id, int limit) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = messages_.find(session_id);
    if (it == messages_.end()) return {};
    const auto& v = it->second;
    size_t n = v.size();
    size_t start = n > (size_t)limit ? n - (size_t)limit : 0;
    return std::vector<ChatTurn>(v.begin() + (ptrdiff_t)start, v.end());
}

void InMemoryRepository::log_conversation(const std::string& session_id,
                                          const std::string& user_message,
                                          const std::string& assistant_response,
                                          const std::string& intent,
                                          const std::string& stage) {
    std::lock_guard<std::mutex> lk(mu_);
    conversations.push_back({session_id, user_message, assistant_response,
                             intent, stage});
}

std::vector<HistoryRow> InMemoryRepository::list_history(
    const std::string& session_id, int limit) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<HistoryRow> rows;
    for (const auto& h : history)
        if (session_id.empty() || h.session_id == session_id)
            rows.push_back(h);
    if ((int)rows.size() > limit)
        rows.erase(rows.begin(), rows.end() - limit);
    return rows;
}

std::vector<HistoryRow> InMemoryRepository::list_sessions(int limit) {
    std::lock_guard<std::mutex> lk(mu_);
    struct Agg { int messages = 0; std::string started_at, last_at; };
    std::map<std::string, Agg> sessions;
    for (const auto& h : history) {
        auto& s = sessions[h.session_id];
        if (s.messages == 0 || h.created_at < s.started_at)
            s.started_at = h.created_at;
        if (h.created_at > s.last_at) s.last_at = h.created_at;
        s.messages++;
    }
    std::vector<std::pair<std::string, Agg>> v(sessions.begin(), sessions.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
        return a.second.last_at > b.second.last_at;
    });
    std::vector<HistoryRow> out;
    for (size_t i = 0; i < v.size() && (int)i < limit; ++i)
        out.push_back({v[i].first, "", "", v[i].second.last_at,
                       v[i].second.messages, v[i].second.started_at});
    return out;
}

// ---------------- env helpers ----------------

static std::string env_first(std::initializer_list<const char*> names,
                             const std::string& dflt = "") {
    for (const char* n : names) {
        const char* v = getenv(n);
        if (v && *v) return v;
    }
    return dflt;
}

DbParams db_params_from_env() {
    DbParams p;
    p.host = env_first({"DB_HOST", "MYSQL_HOST"});
    p.port = std::atoi(env_first({"DB_PORT", "MYSQL_PORT"}, "3306").c_str());
    p.user = env_first({"DB_USER", "MYSQL_USER"});
    p.password = env_first({"DB_PASSWORD", "MYSQL_PASSWORD"});
    p.database = env_first({"DB_NAME", "MYSQL_DATABASE"});
    return p;
}

DbParams db_params_from_settings(const Settings& s) {
    DbParams p;
    p.host = s.effective_db_host();
    p.port = s.effective_db_port();
    p.user = s.effective_db_user();
    p.password = s.effective_db_password();
    p.database = s.effective_db_name();
    return p;
}

bool mysql_configured(const DbParams& p) {
    return !p.host.empty() && !p.database.empty() && !p.user.empty();
}

#ifdef PARKVILLE_HAS_MYSQL
#include <mysql/mysql.h>

struct MySQLRepository::Impl {
    MYSQL* conn = nullptr;
    std::string host, user, password, database;
    int port = 3306;
    std::mutex mu;

    Impl(std::string h, int po, std::string u, std::string pw, std::string db)
        : host(std::move(h)), port(po), user(std::move(u)),
          password(std::move(pw)), database(std::move(db)) {
        mysql_library_init(0, nullptr, nullptr);
        ensure_schema();
    }
    ~Impl() { if (conn) mysql_close(conn); mysql_library_end(); }

    bool connect() {
        if (conn) {
            if (mysql_ping(conn) == 0) return true;
            mysql_close(conn);
            conn = nullptr;
        }
        conn = mysql_init(nullptr);
        if (!conn) return false;
        unsigned int timeout = 2;
        mysql_options(conn, MYSQL_OPT_CONNECT_TIMEOUT, &timeout);
        mysql_options(conn, MYSQL_SET_CHARSET_NAME, "utf8mb4");
        my_bool reconnect = 1;
        mysql_options(conn, MYSQL_OPT_RECONNECT, &reconnect);
        if (!mysql_real_connect(conn, host.c_str(), user.c_str(),
                                password.c_str(), database.c_str(), port,
                                nullptr, 0)) {
            mysql_close(conn);
            conn = nullptr;
            return false;
        }
        mysql_autocommit(conn, 1);
        return true;
    }

    static const char* SCHEMA[4];

    void ensure_schema() {
        if (!connect()) return;
        for (const char* stmt : SCHEMA)
            if (mysql_query(conn, stmt) != 0) { /* table may exist */ }
    }

    // Execute a query; returns rows as vector of column-name -> string.
    std::vector<std::map<std::string, std::string>> query(
        const std::string& sql) {
        std::vector<std::map<std::string, std::string>> rows;
        for (int attempt = 0; attempt < 2; ++attempt) {
            std::lock_guard<std::mutex> lk(mu);
            if (!connect()) {
                if (attempt == 1) return rows;
                continue;
            }
            if (mysql_query(conn, sql.c_str()) != 0) {
                if (attempt == 1) return rows;
                mysql_close(conn); conn = nullptr;
                continue;
            }
            MYSQL_RES* res = mysql_store_result(conn);
            if (!res) { mysql_free_result(nullptr); return rows; }
            unsigned int nf = mysql_num_fields(res);
            MYSQL_FIELD* fields = mysql_fetch_fields(res);
            MYSQL_ROW row;
            while ((row = mysql_fetch_row(res))) {
                unsigned long* lens = mysql_fetch_lengths(res);
                std::map<std::string, std::string> r;
                for (unsigned int i = 0; i < nf; ++i)
                    r[fields[i].name] = row[i] ? std::string(row[i], lens[i]) : "";
                rows.push_back(std::move(r));
            }
            mysql_free_result(res);
            while (mysql_next_result(conn) == 0) {
                MYSQL_RES* extra = mysql_store_result(conn);
                if (extra) mysql_free_result(extra);
            }
            return rows;
        }
        return rows;
    }

    bool exec(const std::string& sql) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            std::lock_guard<std::mutex> lk(mu);
            if (!connect()) { if (attempt == 1) return false; continue; }
            if (mysql_query(conn, sql.c_str()) == 0) return true;
            if (attempt == 1) return false;
            mysql_close(conn); conn = nullptr;
        }
        return false;
    }

    std::string esc(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char c : s) {
            switch (c) {
                case '\0': out += "\\0"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\\': out += "\\\\"; break;
                case '\'': out += "\\'"; break;
                case '"': out += "\\\""; break;
                case 0x1a: out += "\\Z"; break;
                default: out += c;
            }
        }
        return out;
    }
    std::string q(const std::string& s) { return "'" + esc(s) + "'"; }
};

const char* MySQLRepository::Impl::SCHEMA[4] = {
    "CREATE TABLE IF NOT EXISTS agent_sessions ("
    "session_id VARCHAR(64) PRIMARY KEY,"
    "stage VARCHAR(32) NOT NULL DEFAULT 'opening',"
    "last_intent VARCHAR(64) NOT NULL DEFAULT '',"
    "last_topic VARCHAR(128) NOT NULL DEFAULT '',"
    "pending_goal VARCHAR(128) NOT NULL DEFAULT '',"
    "entities JSON NULL,"
    "preferences JSON NULL,"
    "objections JSON NULL,"
    "created_at DATETIME(6) NOT NULL,"
    "updated_at DATETIME(6) NOT NULL"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
    "CREATE TABLE IF NOT EXISTS agent_messages ("
    "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
    "session_id VARCHAR(64) NOT NULL,"
    "role VARCHAR(16) NOT NULL,"
    "content TEXT NOT NULL,"
    "created_at DATETIME(6) NOT NULL,"
    "INDEX idx_session (session_id, id)"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
    "CREATE TABLE IF NOT EXISTS conversations ("
    "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
    "session_id VARCHAR(64) NOT NULL,"
    "user_message TEXT NOT NULL,"
    "assistant_response TEXT NOT NULL,"
    "intent VARCHAR(64) NOT NULL DEFAULT '',"
    "conversation_stage VARCHAR(32) NOT NULL DEFAULT '',"
    "created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),"
    "INDEX idx_session (session_id)"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
    "CREATE TABLE IF NOT EXISTS chat_history ("
    "id BIGINT AUTO_INCREMENT PRIMARY KEY,"
    "session_id VARCHAR(64) NOT NULL,"
    "role VARCHAR(16) NOT NULL,"
    "content TEXT NOT NULL,"
    "created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),"
    "INDEX idx_session (session_id, id),"
    "INDEX idx_created (created_at)"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4",
};

MySQLRepository::MySQLRepository(std::string host, int port, std::string user,
                                 std::string password, std::string database) {
    impl_ = new Impl(std::move(host), port, std::move(user),
                     std::move(password), std::move(database));
    enabled_ = impl_->connect();
}

MySQLRepository::~MySQLRepository() { delete impl_; }

bool MySQLRepository::load(const std::string& session_id,
                           SessionState* out) {
    auto rows = impl_->query(
        "SELECT * FROM agent_sessions WHERE session_id = " + impl_->q(session_id));
    if (rows.empty()) return false;
    const auto& row = rows[0];
    auto get = [&](const char* k) -> std::string {
        auto it = row.find(k); return it != row.end() ? it->second : "";
    };

    std::vector<ChatTurn> history;
    auto msgs = impl_->query(
        "SELECT role, content, created_at FROM agent_messages "
        "WHERE session_id = " + impl_->q(session_id) +
        " ORDER BY id LIMIT 50");
    for (const auto& m : msgs)
        history.push_back({m.at("role"), m.at("content"), m.count("created_at") ? m.at("created_at") : ""});

    json entities = loads_or(get("entities"), json::object());
    SessionState st;
    st.session_id = get("session_id");
    st.stage = get("stage");
    st.last_intent = get("last_intent");
    st.last_topic = get("last_topic");
    st.pending_goal = get("pending_goal");
    st.preferences = jstr_list(loads_or(get("preferences"), json::array()));
    st.objections = jstr_list(loads_or(get("objections"), json::array()));
    entities_to_state(entities, st);
    st.history = history;
    st.created_at = get("created_at");
    st.updated_at = get("updated_at");
    *out = std::move(st);
    return true;
}

void MySQLRepository::save(const SessionState& state) {
    json entities = state_to_entities(state);
    std::string sql =
        "INSERT INTO agent_sessions (session_id, stage, last_intent, "
        "last_topic, pending_goal, entities, preferences, objections, "
        "created_at, updated_at) VALUES (" +
        impl_->q(state.session_id) + ", " + impl_->q(state.stage) + ", " +
        impl_->q(state.last_intent) + ", " + impl_->q(state.last_topic) + ", " +
        impl_->q(state.pending_goal) + ", " + impl_->q(entities.dump()) + ", " +
        impl_->q(json(state.preferences).dump()) + ", " +
        impl_->q(json(state.objections).dump()) + ", " +
        impl_->q(state.created_at) + ", " + impl_->q(state.updated_at) + ") "
        "ON DUPLICATE KEY UPDATE stage = " + impl_->q(state.stage) +
        ", last_intent = " + impl_->q(state.last_intent) +
        ", last_topic = " + impl_->q(state.last_topic) +
        ", pending_goal = " + impl_->q(state.pending_goal) +
        ", entities = " + impl_->q(entities.dump()) +
        ", preferences = " + impl_->q(json(state.preferences).dump()) +
        ", objections = " + impl_->q(json(state.objections).dump()) +
        ", updated_at = " + impl_->q(state.updated_at);
    impl_->exec(sql);
}

void MySQLRepository::append_message(const std::string& session_id,
                                     const std::string& role,
                                     const std::string& content) {
    std::string ins =
        "INSERT INTO %s (session_id, role, content, created_at) VALUES (" +
        impl_->q(session_id) + ", " + impl_->q(role) + ", " +
        impl_->q(content) + ", UTC_TIMESTAMP(6))";
    impl_->exec("INSERT INTO agent_messages (session_id, role, content, "
                "created_at) VALUES (" + impl_->q(session_id) + ", " +
                impl_->q(role) + ", " + impl_->q(content) +
                ", UTC_TIMESTAMP(6))");
    impl_->exec("INSERT INTO chat_history (session_id, role, content, "
                "created_at) VALUES (" + impl_->q(session_id) + ", " +
                impl_->q(role) + ", " + impl_->q(content) +
                ", UTC_TIMESTAMP(6))");
}

std::vector<ChatTurn> MySQLRepository::list_messages(
    const std::string& session_id, int limit) {
    auto rows = impl_->query(
        "SELECT role, content, created_at FROM agent_messages "
        "WHERE session_id = " + impl_->q(session_id) +
        " ORDER BY id DESC LIMIT " + std::to_string(limit));
    std::vector<ChatTurn> out;
    for (auto it = rows.rbegin(); it != rows.rend(); ++it)
        out.push_back({it->at("role"), it->at("content"),
                       it->count("created_at") ? it->at("created_at") : ""});
    return out;
}

void MySQLRepository::log_conversation(const std::string& session_id,
                                       const std::string& user_message,
                                       const std::string& assistant_response,
                                       const std::string& intent,
                                       const std::string& stage) {
    impl_->exec(
        "INSERT INTO conversations (session_id, user_message, "
        "assistant_response, intent, conversation_stage, created_at) "
        "VALUES (" + impl_->q(session_id) + ", " + impl_->q(user_message) +
        ", " + impl_->q(assistant_response) + ", " + impl_->q(intent) +
        ", " + impl_->q(stage) + ", UTC_TIMESTAMP(6))");
}

std::vector<HistoryRow> MySQLRepository::list_history(
    const std::string& session_id, int limit) {
    std::string sql =
        "SELECT session_id, role, content, created_at FROM chat_history ";
    if (!session_id.empty())
        sql += "WHERE session_id = " + impl_->q(session_id) + " ";
    sql += "ORDER BY id DESC LIMIT " + std::to_string(limit);
    auto rows = impl_->query(sql);
    std::vector<HistoryRow> out;
    for (auto it = rows.rbegin(); it != rows.rend(); ++it)
        out.push_back({it->at("session_id"), it->at("role"), it->at("content"),
                       it->count("created_at") ? it->at("created_at") : ""});
    return out;
}

std::vector<HistoryRow> MySQLRepository::list_sessions(int limit) {
    auto rows = impl_->query(
        "SELECT session_id, COUNT(*) AS messages, "
        "MIN(created_at) AS started_at, MAX(created_at) AS last_at "
        "FROM chat_history GROUP BY session_id "
        "ORDER BY last_at DESC LIMIT " + std::to_string(limit));
    std::vector<HistoryRow> out;
    for (const auto& r : rows) {
        HistoryRow h;
        h.session_id = r.count("session_id") ? r.at("session_id") : "";
        h.created_at = r.count("last_at") ? r.at("last_at") : "";
        h.started_at = r.count("started_at") ? r.at("started_at") : "";
        if (r.count("messages"))
            try { h.messages = std::stoll(r.at("messages")); }
            catch (...) { h.messages = 0; }
        out.push_back(h);
    }
    return out;
}

json MySQLRepository::check_health() {
    json result;
    result["ok"] = false;
    result["database"] = impl_->database;
    result["tables"] = json::object();
    result["error"] = "";
    try {
        auto rows = impl_->query("SELECT 1 AS ok");
        result["ok"] = !rows.empty();
        auto tables = impl_->query("SHOW TABLES");
        std::set<std::string> names;
        for (const auto& r : tables)
            if (!r.empty()) names.insert(r.begin()->second);
        const char* required[] = {"agent_sessions", "agent_messages",
                                  "conversations", "chat_history"};
        bool all = true;
        for (const char* t : required) {
            bool has = names.count(t) > 0;
            result["tables"][t] = has;
            all = all && has;
        }
        result["ok"] = result["ok"].get<bool>() && all;
    } catch (const std::exception& e) {
        result["error"] = std::string(e.what()).substr(0, 300);
    }
    return result;
}
#endif  // PARKVILLE_HAS_MYSQL

// ---------------- factory ----------------

std::unique_ptr<SessionRepository> create_repository() {
    DbParams p = db_params_from_env();
    return create_repository(p);
}

std::unique_ptr<SessionRepository> create_repository(const DbParams& p) {
    if (mysql_configured(p)) {
#ifdef PARKVILLE_HAS_MYSQL
        try {
            auto repo = std::make_unique<MySQLRepository>(
                p.host, p.port, p.user, p.password, p.database);
            if (repo->enabled()) return repo;
        } catch (...) {
        }
#endif
    }
    return std::make_unique<InMemoryRepository>();
}

json check_database() {
    DbParams p = db_params_from_env();
    if (!mysql_configured(p))
        return json{{"ok", false}, {"configured", false},
                    {"error", "DB_HOST/DB_NAME not configured"}};
#ifdef PARKVILLE_HAS_MYSQL
    try {
        MySQLRepository repo(p.host, p.port, p.user, p.password, p.database);
        if (!repo.enabled())
            return json{{"ok", false}, {"configured", false},
                        {"error", "incomplete DB credentials"}};
        json h = repo.check_health();
        h["configured"] = true;
        return h;
    } catch (const std::exception& e) {
        return json{{"ok", false}, {"configured", true},
                    {"error", std::string(e.what()).substr(0, 300)}};
    }
#else
    return json{{"ok", false}, {"configured", true},
                {"error", "built without MySQL support"}};
#endif
}

}  // namespace pk
