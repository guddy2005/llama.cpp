#include "knowledge_base.h"

#include "util.h"

namespace pk {

namespace {
FAQ entry_to_faq(const json& e) {
    if (!e.contains("question") || !e.contains("answer"))
        throw std::runtime_error("knowledge base entry missing question/answer");
    FAQ f;
    f.question = e["question"].get<std::string>();
    f.answer = e["answer"].get<std::string>();
    f.entry_id = e.value("id", "");
    f.category = e.value("category", "");
    f.source = e.value("source", "");
    if (e.contains("aliases") && e["aliases"].is_array())
        for (const auto& a : e["aliases"])
            if (a.is_string()) f.aliases.push_back(a.get<std::string>());
    return f;
}
}  // namespace

std::vector<FAQ> load_faqs(const std::string& path) {
    json data = json::parse(read_file(path));
    if (data.is_object()) {
        if (data.contains("entries")) data = data["entries"];
        else data = json::array();
    }
    std::vector<FAQ> out;
    for (const auto& e : data) out.push_back(entry_to_faq(e));
    return out;
}

}  // namespace pk
