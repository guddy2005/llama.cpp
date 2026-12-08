#pragma once

#include "models.h"

#include <string>
#include <vector>

namespace pk {

// Ported from parkville/rag/knowledge_base.py
struct FAQ {
    std::string question;
    std::string answer;
    std::string entry_id;
    std::string category;
    std::vector<std::string> aliases;
    std::string source;

    std::string text() const { return question + "\n" + answer; }
    std::string match_text() const {
        std::string out = question;
        for (const auto& a : aliases) { out += " "; out += a; }
        return out;
    }
};

// Accepts flat list, structured entries, or {"entries": [...]} wrapper.
std::vector<FAQ> load_faqs(const std::string& path);

}  // namespace pk
