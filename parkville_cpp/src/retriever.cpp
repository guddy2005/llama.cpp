#include "retriever.h"

#include "util.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace pk {
namespace {

const Regex TOKEN_RE("[a-z0-9ऀ-ॿ]+");

const std::set<std::string> STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "do","does","did","have","has","had","i","you","we","they",
    "me","my","your","our","their","it","its","this","that","these",
    "those","there","here","what","which","who","whom","whose","when",
    "where","why","how","can","could","will","would","shall","should",
    "may","might","must","of","in","on","at","to","for","with",
    "about","as","by","from","or","and","but","if","then","so",
    "than","too","very","just","not","no","yes",
    "tell","exactly","really","actually","please","hi","hello","hey",
    "hai","hain","ha","ka","ki","ke","ko","se","par","per","aur",
    "kya","nahi","nahin","mein","mai","ne","ye","wo","yeh",
    "woh","tha","thi","the","ho","hun","hoon","tera","mera","apna",
    "koi","sab","bahut","zyada","kam","thoda","itna","utna","saare",
    "wala","wali","waale","raha","rahi","gaya","gayi","dena","lena",
    "batao","bataye","batana","chahiye","accha","achha","theek",
    "sahi","galat","bhai","ji","suno","dekho","na","han","hanji",
    "है","हैं","क्या","में","से","और","को","पर","करें","करना","मिलेगा",
    "दीजिए","बताइए","बताओ","होगा","था","थे","thi","यह","वह","ये",
    "वो","नहीं","ना","जी","भी","तो","ही","या","अपना","मेरा","तेरा",
    "किया","लिए","तक","द्वारा","बारे","साथ","बिना","बहुत","कुछ",
    "isme","usme","ismein","usmein","ispe","uspe","iska","uska",
    "iski","uski","inka","inki","unke","unki","something","anything",
    "else","more","about",
};

const std::map<std::string, std::string> SYNONYMS = {
    {"flat", "apartment"}, {"flats", "apartment"},
    {"apartments", "apartment"}, {"apartment", "apartment"},
    {"home", "apartment"}, {"homes", "apartment"},
    {"residence", "apartment"}, {"residences", "apartment"},
    {"smart", "smartfit"},
    {"cost", "price"}, {"costs", "price"}, {"pricing", "price"},
    {"rate", "price"}, {"rates", "price"},
    {"charge", "price"}, {"charges", "price"},
    {"sqft", "sq ft"},
    {"college", "school"},
    {"clinic", "hospital"}, {"doctor", "hospital"},
    {"booking", "book"}, {"reserve", "book"}, {"reservation", "book"},
    {"facility", "amenities"}, {"facilities", "amenities"},
    {"pool", "swimming pool"},
    {"gym", "gymnasium"},
    {"invest", "investment"}, {"investor", "investment"},
    {"address", "location"}, {"area", "location"},
    {"project", "location"}, {"located", "location"},
    {"connectivity", "location corridor"}, {"commute", "location corridor"},
    {"commuting", "location corridor"}, {"transport", "location corridor"},
    {"unique", "unique smartfit"}, {"special", "special smartfit"},
    {"family", "family school hospital"},
};

const Regex DEFINITIONAL_RE(
    "^\\s*(tell me about|what is|what's|whats|describe|overview of)\\b", true);

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string low = to_lower(text);
    // findall [a-z0-9Devanagari]+
    std::smatch m;
    std::string::const_iterator it = low.cbegin();
    static const std::regex tre(TOKEN_RE.pattern);
    while (std::regex_search(it, low.cend(), m, tre)) {
        std::string tok = m.str();
        if (!STOPWORDS.count(tok)) {
            auto syn = SYNONYMS.find(tok);
            std::string repl = syn != SYNONYMS.end() ? syn->second : tok;
            for (const auto& p : split(repl, ' '))
                if (!p.empty()) out.push_back(p);
        }
        it = m.suffix().first;
    }
    return out;
}

std::string normalize_text(const std::string& text) {
    std::string low = to_lower(text);
    static const std::regex tre(TOKEN_RE.pattern);
    std::string out;
    std::smatch m;
    std::string::const_iterator it = low.cbegin();
    bool first = true;
    while (std::regex_search(it, low.cend(), m, tre)) {
        if (!first) out += " ";
        out += m.str();
        first = false;
        it = m.suffix().first;
    }
    return out;
}

}  // namespace

// ---------------- BM25Backend ----------------

BM25Backend::BM25Backend(const std::vector<FAQ>& faqs) : faqs_(faqs) {
    std::vector<std::vector<std::string>> qdocs, adocs;
    for (const auto& f : faqs) {
        qdocs.push_back(tokenize(f.match_text()));
        adocs.push_back(tokenize(f.answer));
        norm_questions_.push_back(normalize_text(f.match_text()));
    }
    auto build = [](std::vector<std::vector<std::string>>& docs, double k1, double b) {
        BM25Backend::Index idx;
        idx.docs = docs;
        idx.k1 = k1; idx.b = b;
        idx.n_docs = docs.size();
        size_t total = 0;
        for (const auto& d : docs) {
            idx.doc_lens.push_back(d.size());
            total += d.size();
            std::map<std::string, int> tf;
            for (const auto& t : d) tf[t]++;
            idx.term_freqs.push_back(tf);
            for (const auto& kv : tf) idx.doc_freq[kv.first]++;
        }
        idx.avgdl = idx.n_docs ? (double)total / idx.n_docs : 0.0;
        return idx;
    };
    q_index_ = build(qdocs, 1.5, 0.75);
    a_index_ = build(adocs, 1.5, 0.75);
}

std::vector<double> BM25Backend::Index::score_all_tokens(
    const std::vector<std::string>& query_tokens) const {
    std::vector<double> scores(n_docs, 0.0);
    for (size_t i = 0; i < n_docs; ++i) {
        const auto& tf = term_freqs[i];
        double dl = (double)doc_lens[i];
        double denom_norm = avgdl ? (1.0 - b + b * dl / avgdl) : 1.0;
        double score = 0.0;
        for (const auto& term : query_tokens) {
            auto it = tf.find(term);
            if (it == tf.end() || it->second == 0) continue;
            int df = 0;
            auto df_it = doc_freq.find(term);
            if (df_it != doc_freq.end()) df = df_it->second;
            double idf = std::log(1.0 + ((double)n_docs - df + 0.5) / (df + 0.5));
            double f = it->second;
            score += idf * (f * (k1 + 1)) / (f + k1 * denom_norm);
        }
        scores[i] = score;
    }
    return scores;
}

std::vector<double> BM25Backend::score_all(
    const std::string& query, const std::vector<FAQ>& faqs) const {
    // BM25Backend is bound to the FAQ list it was built with; the
    // retriever always passes that same list.
    std::vector<std::string> qt = tokenize(query);
    auto q_scores = q_index_.score_all_tokens(qt);
    auto a_scores = a_index_.score_all_tokens(qt);
    std::string norm_query = normalize_text(query);
    bool definitional = DEFINITIONAL_RE.search(query);

    std::vector<double> combined(faqs.size(), 0.0);
    for (size_t i = 0; i < faqs.size() && i < q_scores.size(); ++i) {
        double score = q_scores[i] + ANSWER_WEIGHT * a_scores[i];
        if (score <= 0) { combined[i] = 0.0; continue; }
        if (!norm_query.empty() &&
            norm_questions_[i].find(norm_query) != std::string::npos)
            score += QUESTION_MATCH_BONUS;
        if (definitional && starts_with(norm_questions_[i], "what is"))
            score += DEFINITIONAL_BONUS;
        combined[i] = score;
    }
    return combined;
}

// ---------------- FAQRetriever ----------------

FAQRetriever::FAQRetriever(std::vector<FAQ> faqs, double min_score_)
    : faqs_(std::move(faqs)), backend_(faqs_), min_score(min_score_) {}

std::vector<ScoredFAQ> FAQRetriever::retrieve(
    const std::string& question, int top_k, double min_score_) const {
    double threshold = min_score_ >= 0 ? min_score_ : min_score;
    auto scores = backend_.score_all(question, faqs_);
    std::vector<size_t> ranked(faqs_.size());
    for (size_t i = 0; i < faqs_.size(); ++i) ranked[i] = i;
    std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    std::vector<ScoredFAQ> results;
    for (size_t i = 0; i < ranked.size() && (int)i < top_k; ++i) {
        size_t idx = ranked[i];
        if (scores[idx] < threshold) break;
        results.push_back({faqs_[idx].question, faqs_[idx].answer,
                           scores[idx]});
    }
    return results;
}

}  // namespace pk
