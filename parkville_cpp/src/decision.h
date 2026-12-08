#pragma once

#include "models.h"

#include <string>

namespace pk {

// Ported from parkville/agent/decision_schema.py

extern const char* const INTENTS[];
extern const char* const GOALS[];
extern const char* const RESPONSE_STRATEGIES[];

struct AgentDecision {
    std::string intent = "unknown";
    std::string goal = "answer_customer_question";
    std::string conversation_stage = "opening";
    json entities = json::object();
    bool knowledge_required = false;
    bool sales_guidance_required = false;
    std::string response_strategy = "answer_question";
    bool resume_sales_flow = false;
    double confidence = 1.0;
    std::string source = "rules";  // "rules" | "llm" | "fallback"

    json to_dict() const {
        return json{
            {"intent", intent}, {"goal", goal},
            {"conversation_stage", conversation_stage},
            {"entities", entities},
            {"knowledge_required", knowledge_required},
            {"sales_guidance_required", sales_guidance_required},
            {"response_strategy", response_strategy},
            {"resume_sales_flow", resume_sales_flow},
            {"confidence", confidence}, {"source", source},
        };
    }
};

// Build a validated AgentDecision from untrusted data (LLM JSON).
AgentDecision decision_from_mapping(const json& data);
AgentDecision decision_from_json_string(const std::string& s);

}  // namespace pk
