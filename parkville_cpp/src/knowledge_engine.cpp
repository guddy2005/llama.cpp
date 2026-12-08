#include "knowledge_engine.h"

#include "util.h"

#include <chrono>
#include <cmath>
#include <set>

namespace pk {
namespace {

// (?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)\s*(lakh|lakhs|lac|lacs|crore|cr)\b
const Regex AMOUNT_RE(
    "(?:₹|rs\\.?|inr)?\\s*([\\d,]+(?:\\.\\d+)?)\\s*"
    "(lakh|lakhs|lac|lacs|crore|cr)\\b", true);

const std::set<std::string> CONFLICT_CATEGORIES = {"pricing"};

// [^a-z0-9Devanagari]+
const Regex CACHE_KEY_RE("[^a-z0-9ऀ-ॿ]+");

// FNV-1a 64 over question/answer/aliases -> 16 hex chars.
// (Python uses sha1; the version is opaque - only stability matters.)
std::string content_version(const std::vector<FAQ>& faqs) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const std::string& s, char sep) {
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
        h ^= (unsigned char)sep; h *= 1099511628211ull;
    };
    for (const auto& f : faqs) {
        mix(f.question, '\0');
        mix(f.answer, '\0');
        for (const auto& a : f.aliases) mix(a, '\1');
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h);
    return std::string(buf).substr(0, 16);
}

double now_sec() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

std::string KnowledgeResponse::format_facts() const {
    if (results.empty()) return "(no verified facts retrieved)";
    std::vector<std::string> lines;
    for (const auto& r : results)
        lines.push_back("Q: " + r.question + "\nA: " + r.answer);
    if (!conflicts.empty()) {
        lines.push_back("CONFLICT WARNING: " + join(conflicts, "; ") +
                        ". Do not state any single figure as confirmed; "
                        "say the team will confirm the exact detail.");
    }
    return join(lines, "\n\n");
}

std::string KnowledgeResponse::sources() const {
    std::set<std::string> s;
    for (const auto& r : results)
        if (!r.source.empty()) s.insert(r.source);
    return join(std::vector<std::string>(s.begin(), s.end()), ", ");
}

std::set<double> price_values(const std::string& text) {
    std::set<double> values;
    std::string::const_iterator it = text.cbegin();
    std::smatch m;
    static const std::regex re(AMOUNT_RE.pattern,
                               std::regex::ECMAScript |
                                   std::regex::icase);
    while (std::regex_search(it, text.cend(), m, re)) {
        try {
            std::string numstr = m[1].str();
            numstr.erase(std::remove(numstr.begin(), numstr.end(), ','),
                         numstr.end());
            double num = std::stod(numstr);
            std::string unit = to_lower(m[2].str());
            double lakh = starts_with(unit, "cr") ? num * 100.0 : num;
            // round to 2 decimals
            lakh = std::round(lakh * 100.0) / 100.0;
            values.insert(lakh);
        } catch (...) {}
        it = m.suffix().first;
    }
    return values;
}

std::string cache_key_text(const std::string& text) {
    std::string low = to_lower(text);
    // replace [^a-z0-9Devanagari]+ with single space
    std::string out;
    bool pending_space = false;
    for (size_t i = 0; i < low.size();) {
        unsigned char c = (unsigned char)low[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                  (c >= 0xE0);  // Devanagari UTF-8 lead bytes are >= 0xE0
        if (ok) {
            if (pending_space && !out.empty()) { out += ' '; pending_space = false; }
            // copy full UTF-8 sequence
            size_t len = 1;
            if (c >= 0xF0) len = 4;
            else if (c >= 0xE0) len = 3;
            else if (c >= 0xC0) len = 2;
            if (i + len <= low.size()) {
                out.append(low, i, len);
                i += len;
            } else { ++i; }
        } else {
            pending_space = true;
            ++i;
        }
    }
    return trim(out);
}

KnowledgeEngine::KnowledgeEngine(const std::string& faqs_path, int top_k_,
                                 double min_score, double cache_ttl,
                                 bool cache_enabled)
    : top_k(top_k_), cache_ttl_(cache_ttl), cache_enabled_(cache_enabled) {
    faqs_path_ = faqs_path;
    auto faqs = load_faqs(faqs_path);
    retriever_ = std::make_unique<FAQRetriever>(std::move(faqs), min_score);
    version_ = compute_version();
    for (const auto& f : retriever_->faqs()) {
        by_question_[f.question] = f;
        if (!f.entry_id.empty()) by_id_[f.entry_id] = f;
    }
}

KnowledgeEngine::KnowledgeEngine(std::unique_ptr<FAQRetriever> retriever,
                                 int top_k_, double cache_ttl,
                                 bool cache_enabled)
    : retriever_(std::move(retriever)), top_k(top_k_),
      cache_ttl_(cache_ttl), cache_enabled_(cache_enabled) {
    version_ = compute_version();
    for (const auto& f : retriever_->faqs()) {
        by_question_[f.question] = f;
        if (!f.entry_id.empty()) by_id_[f.entry_id] = f;
    }
}

std::string KnowledgeEngine::compute_version() const {
    return content_version(retriever_->faqs());
}

void KnowledgeEngine::reload(const std::string& faqs_path) {
    std::string path = !faqs_path.empty() ? faqs_path : faqs_path_;
    if (path.empty()) return;
    auto faqs = load_faqs(path);
    double ms = retriever_->min_score;
    retriever_ = std::make_unique<FAQRetriever>(std::move(faqs), ms);
    faqs_path_ = path;
    by_question_.clear();
    by_id_.clear();
    for (const auto& f : retriever_->faqs()) {
        by_question_[f.question] = f;
        if (!f.entry_id.empty()) by_id_[f.entry_id] = f;
    }
    version_ = compute_version();
    invalidate();
}

void KnowledgeEngine::invalidate() {
    cache_.clear();
    cache_invalidations++;
}

json KnowledgeEngine::cache_stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return json{
        {"enabled", cache_enabled_},
        {"ttl_seconds", cache_ttl_},
        {"kb_version", version_},
        {"entries", (int)cache_.size()},
        {"hits", cache_hits},
        {"misses", cache_misses},
        {"lookups", cache_lookups},
        {"avg_lookup_ms",
         cache_lookups ? std::round(cache_lookup_ms / cache_lookups * 1000.0) / 1000.0 : 0.0},
        {"invalidations", cache_invalidations},
    };
}

std::string KnowledgeEngine::category_of(const std::string& entry_id) const {
    auto it = by_id_.find(entry_id);
    return it != by_id_.end() ? it->second.category : "";
}

KnowledgeResponse KnowledgeEngine::retrieve(
    const std::string& query, const std::string& context_terms,
    int top_k_, const std::set<std::string>& exclude_ids) {
    double t0 = now_sec();
    last_lookup_ms = -1;
    last_cache_hit = -1;

    // build cache key
    std::string key;
    int eff_top_k = top_k_ >= 0 ? top_k_ : (int)top_k;
    if (cache_enabled_) {
        std::vector<std::string> excl(exclude_ids.begin(), exclude_ids.end());
        std::sort(excl.begin(), excl.end());
        key = version_ + "|" + cache_key_text(query) + "|" +
              cache_key_text(context_terms) + "|" +
              std::to_string(eff_top_k) + "|" + join(excl, ",");
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cache_.find(key);
            if (it != cache_.end() && it->second.first > t0) {
                cache_hits++;
                last_cache_hit = 1;
                return it->second.second;
            }
            if (it != cache_.end()) cache_.erase(it);
        }
        cache_misses++;
        last_cache_hit = 0;
    }

    std::string effective = context_terms.empty()
        ? query : query + " " + context_terms;
    int fetch_k = eff_top_k + (int)exclude_ids.size();
    auto scored = retriever_->retrieve(effective, fetch_k);

    std::vector<KnowledgeResult> results;
    for (const auto& s : scored) {
        auto it = by_question_.find(s.question);
        std::string entry_id = it != by_question_.end() ? it->second.entry_id : "";
        if (!entry_id.empty() && exclude_ids.count(entry_id)) continue;
        KnowledgeResult r;
        r.question = s.question;
        r.answer = s.answer;
        r.score = s.score;
        r.entry_id = entry_id;
        if (it != by_question_.end()) {
            r.category = it->second.category;
            r.source = it->second.source;
        }
        results.push_back(r);
    }
    if ((int)results.size() > eff_top_k)
        results.resize(eff_top_k);

    auto conflicts = detect_conflicts(results);
    if (!conflicts.empty()) {
        for (auto& r : results)
            if (CONFLICT_CATEGORIES.count(r.category)) r.conflict = true;
    }

    KnowledgeResponse resp;
    resp.results = results;
    resp.conflicts = conflicts;
    resp.low_confidence = results.empty();

    if (cache_enabled_ && !key.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        cache_[key] = {t0 + cache_ttl_, resp};
    }
    double elapsed = (now_sec() - t0) * 1000.0;
    cache_lookups++;
    cache_lookup_ms += elapsed;
    last_lookup_ms = std::round(elapsed * 1000.0) / 1000.0;
    return resp;
}

std::vector<std::string> KnowledgeEngine::detect_conflicts(
    const std::vector<KnowledgeResult>& results) const {
    std::vector<std::string> warnings;
    std::set<std::string> hit_cats;
    for (const auto& r : results) hit_cats.insert(r.category);
    for (const auto& cat : CONFLICT_CATEGORIES) {
        if (!hit_cats.count(cat)) continue;
        std::set<double> values;
        for (const auto& faq : retriever_->faqs())
            if (faq.category == cat) {
                auto v = price_values(faq.answer);
                values.insert(v.begin(), v.end());
            }
        if (values.size() > 1) {
            std::vector<std::string> parts;
            for (double v : values) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "Rs %.6g lakh", v);
                parts.push_back(buf);
            }
            warnings.push_back(cat + " sources disagree on value(s): " +
                                join(parts, ", "));
        }
    }
    return warnings;
}

}  // namespace pk
