#pragma once

#include "models.h"

#include <set>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/evaluation.py

struct EvalReport {
    std::vector<std::string> critical_issues;
    std::vector<std::string> major_issues;
    std::vector<std::string> warnings;

    bool critical() const { return !critical_issues.empty(); }
    bool major() const { return !major_issues.empty(); }
    bool regen_worthy() const {
        return critical() || major();
    }
    std::vector<std::string> all_issues() const {
        std::vector<std::string> out = critical_issues;
        out.insert(out.end(), major_issues.begin(), major_issues.end());
        out.insert(out.end(), warnings.begin(), warnings.end());
        return out;
    }
};

class EvaluationEngine {
public:
    explicit EvaluationEngine(std::string faqs_path = "knowledge_base/kb.json");

    EvalReport evaluate(
        const std::string& answer, const std::string& facts = "",
        const std::string& allowed_text = "",
        const std::string& expected_lang = "english",
        const std::vector<ChatTurn>& history = {},
        bool allow_similar = false, const std::string& intent = "",
        bool same_intent = true, const std::string& customer_text = "",
        bool allow_trailing_question = true) const;

    static bool is_complete(const std::string& text);

    EvalReport validate_fragment(
        const std::string& text, const std::string& facts = "",
        const std::string& allowed_text = "",
        const std::string& customer_text = "") const;

    // Returns cleaned text; removed topics appended to `removed`.
    std::string redact_unsupported_personalization(
        const std::string& answer, const std::string& evidence,
        std::vector<std::string>& removed) const;

private:
    std::string faqs_path_;
    mutable bool kb_nums_loaded_ = false;
    mutable std::set<std::string> kb_nums_;

    const std::set<std::string>& kb_numbers() const;

    void check_repetition(const std::string& answer,
                          const std::vector<ChatTurn>& history,
                          EvalReport& report) const;
    void check_claims(const std::string& answer, const std::string& facts,
                      const std::string& allowed_text, EvalReport& report,
                      const std::string& customer_text = "") const;
    void check_objection_conduct(const std::string& answer,
                                 const std::vector<ChatTurn>& history,
                                 const std::string& intent,
                                 EvalReport& report) const;
    void check_language(const std::string& answer,
                        const std::string& expected_lang,
                        const std::vector<ChatTurn>& history,
                        EvalReport& report) const;
};

}  // namespace pk
