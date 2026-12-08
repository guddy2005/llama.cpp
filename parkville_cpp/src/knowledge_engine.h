#pragma once

#include "retriever.h"

#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/knowledge/knowledge_engine.py

struct KnowledgeResult {
    std::string question;
    std::string answer;
    double score = 0.0;
    std::string entry_id;
    std::string category;
    std::string source;
    bool conflict = false;
};

struct KnowledgeResponse {
    std::vector<KnowledgeResult> results;
    std::vector<std::string> conflicts;
    bool low_confidence = false;

    bool has_answer() const { return !results.empty(); }
    std::string format_facts() const;
    std::string sources() const;
};

// Extract normalized lakh-values from free text (public alias
// price_values in Python).
std::set<double> price_values(const std::string& text);

class KnowledgeEngine {
public:
    KnowledgeEngine(const std::string& faqs_path, int top_k = 3,
                    double min_score = 0.5,
                    double cache_ttl = 600.0, bool cache_enabled = true);
    // Test/injection constructor with a prebuilt retriever.
    explicit KnowledgeEngine(std::unique_ptr<FAQRetriever> retriever,
                             int top_k = 3, double cache_ttl = 600.0,
                             bool cache_enabled = true);

    KnowledgeResponse retrieve(const std::string& query,
                               const std::string& context_terms = "",
                               int top_k = -1,
                               const std::set<std::string>& exclude_ids = {});
    void reload(const std::string& faqs_path = "");
    void invalidate();
    std::string category_of(const std::string& entry_id) const;

    json cache_stats() const;
    double last_lookup_ms = -1;
    // -1 unknown, 0 miss, 1 hit (mirrors last_cache_hit tri-state)
    int cache_hits = 0, cache_misses = 0, cache_lookups = 0;
    double cache_lookup_ms = 0.0;
    int cache_invalidations = 0;
    int last_cache_hit = -1;
    double top_k = 3;

private:
    std::string compute_version() const;
    std::vector<std::string> detect_conflicts(
        const std::vector<KnowledgeResult>& results) const;

    std::unique_ptr<FAQRetriever> retriever_;
    std::string faqs_path_;
    std::string version_;
    double cache_ttl_;
    bool cache_enabled_;
    std::map<std::string, FAQ> by_question_;
    std::map<std::string, FAQ> by_id_;
    // key -> (expiry_epoch, response)
    std::map<std::string, std::pair<double, KnowledgeResponse>> cache_;
    mutable std::mutex mu_;
};

std::string cache_key_text(const std::string& text);

}  // namespace pk
