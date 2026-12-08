#pragma once

#include "knowledge_base.h"

#include <map>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/rag/retriever.py - BM25 ranker with
// stopword removal, domain synonyms, question/answer field weighting.

struct ScoredFAQ {
    std::string question;
    std::string answer;
    double score = 0.0;
};

class RetrievalBackend {
public:
    virtual ~RetrievalBackend() = default;
    virtual std::vector<double> score_all(
        const std::string& query, const std::vector<FAQ>& faqs) const = 0;
};

class BM25Backend : public RetrievalBackend {
public:
    explicit BM25Backend(const std::vector<FAQ>& faqs);
    std::vector<double> score_all(
        const std::string& query, const std::vector<FAQ>& faqs) const override;

    static constexpr double ANSWER_WEIGHT = 0.25;
    static constexpr double QUESTION_MATCH_BONUS = 3.0;
    static constexpr double DEFINITIONAL_BONUS = 1.5;

private:
    struct Index {
        std::vector<std::vector<std::string>> docs;
        std::vector<size_t> doc_lens;
        double avgdl = 0.0;
        std::map<std::string, int> doc_freq;
        std::vector<std::map<std::string, int>> term_freqs;
        size_t n_docs = 0;
        double k1 = 1.5, b = 0.75;
        std::vector<double> score_all_tokens(const std::vector<std::string>& q) const;
    };
    const std::vector<FAQ>* bound_ = nullptr;
    Index q_index_, a_index_;
    std::vector<std::string> norm_questions_;
    const std::vector<FAQ>& faqs_;
};

class FAQRetriever {
public:
    FAQRetriever(std::vector<FAQ> faqs, double min_score = 0.5);
    std::vector<ScoredFAQ> retrieve(const std::string& question,
                                    int top_k = 3,
                                    double min_score = -1.0) const;
    const std::vector<FAQ>& faqs() const { return faqs_; }
    double min_score = 0.5;

private:
    std::vector<FAQ> faqs_;
    BM25Backend backend_;
};

}  // namespace pk
