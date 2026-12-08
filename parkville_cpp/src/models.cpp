#include "models.h"

#include <chrono>
#include <cstdio>
#include <random>

namespace pk {

const char* const STAGES[] = {
    "opening", "permission_handling", "discovery", "qualification",
    "value_build", "presentation", "engagement", "objection", "visit_cta",
    "conversion", "callback", "follow_up", "closed",
};
const size_t STAGE_COUNT = sizeof(STAGES) / sizeof(STAGES[0]);

std::string utcnow_iso() {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  now.time_since_epoch()) % 1000;
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, (int)ms.count());
    return buf;
}

std::string new_session_id() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* hex = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        uint64_t r = rng();
        out[2 * i] = hex[(r >> 60) & 0xF];
        out[2 * i + 1] = hex[(r >> 56) & 0xF];
    }
    return out;
}

std::string entities_get_str(const json& entities, const std::string& key,
                             const std::string& dflt) {
    if (!entities.is_object()) return dflt;
    auto it = entities.find(key);
    if (it == entities.end()) return dflt;
    if (it->is_string()) return it->get<std::string>();
    if (it->is_number()) return std::to_string(it->get<double>());
    return dflt;
}

int entities_get_int(const json& entities, const std::string& key, int dflt) {
    if (!entities.is_object()) return dflt;
    auto it = entities.find(key);
    if (it == entities.end()) return dflt;
    if (it->is_number_integer()) return it->get<int>();
    if (it->is_number()) return (int)it->get<double>();
    if (it->is_string()) {
        try { return std::stoi(it->get<std::string>()); } catch (...) {}
    }
    return dflt;
}

double entities_get_double(const json& entities, const std::string& key,
                           double dflt) {
    if (!entities.is_object()) return dflt;
    auto it = entities.find(key);
    if (it == entities.end()) return dflt;
    if (it->is_number()) return it->get<double>();
    if (it->is_string()) {
        try { return std::stod(it->get<std::string>()); } catch (...) {}
    }
    return dflt;
}

std::vector<std::string> entities_get_str_list(const json& entities,
                                                const std::string& key) {
    std::vector<std::string> out;
    if (!entities.is_object()) return out;
    auto it = entities.find(key);
    if (it == entities.end() || !it->is_array()) return out;
    for (const auto& v : *it)
        if (v.is_string()) out.push_back(v.get<std::string>());
    return out;
}

void entities_set(json& entities, const std::string& key, const json& value) {
    if (!entities.is_object()) entities = json::object();
    entities[key] = value;
}

}  // namespace pk
