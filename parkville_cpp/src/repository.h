#pragma once

#include "models.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace pk {

using json = nlohmann::json;

// Ported from parkville/memory/repository.py.

struct HistoryRow {
    std::string session_id;
    std::string role;
    std::string content;
    std::string created_at;
    // list_sessions() aggregates only:
    int64_t messages = 0;
    std::string started_at;
};

struct ConversationRow {
    std::string session_id;
    std::string user_message;
    std::string assistant_response;
    std::string intent;
    std::string conversation_stage;
};

class SessionRepository {
public:
    virtual ~SessionRepository() = default;
    virtual bool load(const std::string& session_id,
                      SessionState* out) = 0;   // false if not found
    virtual void save(const SessionState& state) = 0;
    virtual void append_message(const std::string& session_id,
                                const std::string& role,
                                const std::string& content) = 0;
    virtual std::vector<ChatTurn> list_messages(const std::string& session_id,
                                                int limit = 50) = 0;
    virtual void log_conversation(const std::string& session_id,
                                  const std::string& user_message,
                                  const std::string& assistant_response,
                                  const std::string& intent = "",
                                  const std::string& stage = "") = 0;
    virtual std::vector<HistoryRow> list_history(
        const std::string& session_id = "", int limit = 100) = 0;
    virtual std::vector<HistoryRow> list_sessions(int limit = 50) = 0;
    virtual json check_health() { return json{}; }
};

class InMemoryRepository : public SessionRepository {
public:
    bool load(const std::string& session_id, SessionState* out) override;
    void save(const SessionState& state) override;
    void append_message(const std::string& session_id, const std::string& role,
                        const std::string& content) override;
    std::vector<ChatTurn> list_messages(const std::string& session_id,
                                        int limit = 50) override;
    void log_conversation(const std::string& session_id,
                          const std::string& user_message,
                          const std::string& assistant_response,
                          const std::string& intent = "",
                          const std::string& stage = "") override;
    std::vector<HistoryRow> list_history(const std::string& session_id = "",
                                         int limit = 100) override;
    std::vector<HistoryRow> list_sessions(int limit = 50) override;

    std::vector<ConversationRow> conversations;
    std::vector<HistoryRow> history;

private:
    std::map<std::string, SessionState> states_;
    std::map<std::string, std::vector<ChatTurn>> messages_;
    std::mutex mu_;
};

#ifdef PARKVILLE_HAS_MYSQL
// MySQL-backed store using the MySQL C client (libmysqlclient /
// MariaDB Connector/C). Tables are created lazily with
// CREATE TABLE IF NOT EXISTS; all list/dict fields are JSON text.
// Schema and behaviour mirror MySQLRepository in repository.py.
class MySQLRepository : public SessionRepository {
public:
    MySQLRepository(std::string host, int port, std::string user,
                    std::string password, std::string database);
    ~MySQLRepository() override;

    bool enabled() const { return enabled_; }

    bool load(const std::string& session_id, SessionState* out) override;
    void save(const SessionState& state) override;
    void append_message(const std::string& session_id, const std::string& role,
                        const std::string& content) override;
    std::vector<ChatTurn> list_messages(const std::string& session_id,
                                        int limit = 50) override;
    void log_conversation(const std::string& session_id,
                          const std::string& user_message,
                          const std::string& assistant_response,
                          const std::string& intent = "",
                          const std::string& stage = "") override;
    std::vector<HistoryRow> list_history(const std::string& session_id = "",
                                         int limit = 100) override;
    std::vector<HistoryRow> list_sessions(int limit = 50) override;
    json check_health() override;

private:
    struct Impl;
    Impl* impl_;
    bool enabled_ = false;
};
#endif

// Returns DB params (host, port, user, password, database) honoring
// DB_* canonical names, MYSQL_* aliases, and the Settings object.
struct DbParams {
    std::string host;
    int port = 3306;
    std::string user;
    std::string password;
    std::string database;
};
bool mysql_configured(const DbParams& p);
DbParams db_params_from_env();
DbParams db_params_from_settings(const struct Settings& s);

// Pick the persistent store when MySQL is configured, else memory.
// Falls back to in-memory if MySQL is configured but unreachable.
std::unique_ptr<SessionRepository> create_repository();
std::unique_ptr<SessionRepository> create_repository(const DbParams& p);

// Health probe for the configured database. Never throws.
json check_database();

}  // namespace pk
