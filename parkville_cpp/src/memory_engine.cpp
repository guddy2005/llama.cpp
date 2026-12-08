#include "memory_engine.h"

#include "util.h"

#include <cstdlib>
#include <map>
#include <set>
#include <sstream>

namespace pk {
namespace {

// ---- entity extraction regexes (ported verbatim) ----
const Regex AMOUNT_RE(
    "(?:₹|rs\\.?|inr)\\s*([\\d,]+(?:\\.\\d+)?)\\s*(lakh|lac|lacs|crore|cr)?",
    true);
const Regex NUM_LAKH_RE("([\\d,]+(?:\\.\\d+)?)\\s*(?:lakh|lac|lacs)\\b", true);
const Regex BHK_RE("\\b([1-4])\\s*(?:bhk|bed|bedroom|bhk ka|ka flat)\\b", true);
const Regex TIMELINE_RE(
    "\\b(asap|immediately|urgent|jaldi|right away|no rush|next (?:year|month)"
    "|in\\s+\\d+\\s*(?:months?|years?)|kab tak|kabhi nahi|time hai"
    "|timeline nahi(?: hai)?|no (?:fixed )?timeline|not decided"
    "|few months|6 months|one year)\\b", true);
const Regex LOCATION_PREF_RE(
    "\\b(?:(near|close to|ke paas|pass)\\s+(?:a\\s+)?(school|hospital|clinic"
    "|office|it park|metro|market|mall|park)"
    "|(school|hospital|clinic|office|it park|metro|market|mall|park)"
    "\\s+ke\\s+paas)\\b", true);
const Regex PURPOSE_RE(
    "\\b(?:for|ke liye|liye)\\s+(?:my\\s+|hamare\\s+)?(family|families"
    "|investment|rental|bachche|bacche|self[- ]?use|end[- ]?use)\\b"
    "|\\b(family|investment|rental|bachche|bacche|self[- ]?use"
    "|end[- ]?use)\\s+ke\\s+liye\\b"
    "|\\b(investment)\\s+(?:hai|karna|karne)\\b"
    "|\\bself[- ]?use\\b|\\bend[- ]?use\\b"
    "|\\b(?:apne|apni|apna)\\s+liye\\b"
    "|\\bmy own (?:family|home|house|place|flat|apartment)\\b"
    "|\\bwant to live\\b|\\blive there\\b|\\brehne ke liye\\b"
    "|\\b(family home|investment purpose|rental purpose)\\b", true);
const Regex VISIT_SLOT_RE(
    "\\b(\\d{1,2}(?:st|nd|rd|th)?\\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
    "|january|february|march|april|june|july|august|september"
    "|october|november|december)\\b"
    "|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
    "|january|february|march|april|june|july|august|september"
    "|october|november|december)\\s+\\d{1,2}(?:st|nd|rd|th)?\\b"
    "|tomorrow|kal|day after(?: tomorrow)?|parso|this weekend|next weekend"
    "|(?:(?:this|next|agle|agla)\\s+)?(?:mon|tues|wednes|thurs|fri|satur|sun)day)"
    "(?:\\s+(?:at|on|@|around)\\s*)?"
    "((?:morning|afternoon|evening|night|shaam|sham|subah|dopahar)?\\s*"
    "\\d{1,2}(?::\\d{2})?\\s*(?:am|pm|baje)|morning|afternoon|evening|night"
    "|shaam|sham|subah|dopahar)?", true);
const Regex FAMILY_SIZE_RE(
    "\\b(\\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    "\\s*(?:people|persons|members|log| bande| bande hai|adult|bachche"
    "|bachcha|kids?|family)\\b"
    "|\\bfamily of\\s+(\\d+|one|two|three|four|five|six|seven|eight|nine|ten)\\b"
    "|\\b(\\d+|one|two|three|four|five|six|seven|eight|nine|ten)\\s+BHK\\s+"
    "(?:for\\s+)?(?:my\\s+)?family\\b", true);
const Regex STRETCH_RE(
    "\\b(stretch|flexib\\w*|extend\\w*|thoda\\s+(?:zyada|aur|up)"
    "|badha\\s+sak|little\\s+more|bit\\s+more)\\b", true);
const Regex ANAPHORA_RE(
    "\\b(wahan|waha|yahan|vahan|uska|uski|iska|iski|usse|usko|isko"
    "|usme|isme|inn|uss|yeh|ye|woh|wo)\\b", true);

// ---- interest / objection signals ----
const std::map<std::string, std::vector<std::string>> INTEREST_SIGNALS = {
    {"site_visit", {"site visit", "visit karna", "dekhna chahta", "tour",
                    "vishit darshan"}},
    {"callback", {"call kar", "call back", "callback", "manager se baat"}},
    {"details", {"details bhejo", "details share", "jankari", "brochure",
                 "whatsapp", "send me the details", "send details",
                 "details please", "share the details"}},
    {"first_time_buyer", {"first time", "pehli baar", "first home",
                          "naya buyer", "new buyer", "apna pehla"}},
    {"family", {"family", "families", "bachche", "bachcha", "bacche",
                "baccha", "children", "kids"}},
    {"investment", {"invest", "investment", "roi", "rental", "yield",
                    "appreciation", "nivesh", "nibesh"}},
    {"space", {"space", "spacious", "layout", "room size", "balcony"}},
    {"location", {"location", "connectivity", "commute", "oragadam",
                  "chennai", "workplace", "distance"}},
};

const std::map<std::string, std::vector<std::string>> OBJECTION_SIGNALS = {
    {"price", {"mehnga", "mahanga", "zyada hai", "bahut price", "expensive",
               "afford", "costly", "kitna lagega", "paisa",
               "over budget", "budget tight", "budget nahi",
               "budget se zyada", "budget ke bahar", "budget issue",
               "budget problem", "too expensive", "seems high",
               "price high", "price zyada", "than my budget",
               "than the budget", "above budget", "beyond budget",
               "cannot afford"}},
    {"location", {"door", "far", "location", "wahan kahan", "area acha"}},
    {"timing", {"late", "time", "kab tak", "possession", "when ready"}},
};

// ---- conversational-state derivation tables ----
const std::map<std::string, std::string> PRIORITY_BY_ENTITY = {
    {"budget_lakh", "budget"},
    {"bhk", "configuration"},
    {"family_size", "family_size"},
    {"timeline", "timeline"},
    {"location_pref", "location"},
};
const std::map<std::string, std::string> PRIORITY_BY_PREF = {
    {"family", "family_home"},
    {"investment", "investment"},
    {"first_time_buyer", "first_time_buyer"},
    {"site_visit", "open_to_visit"},
    {"education", "schools"},
    {"healthcare", "healthcare"},
    {"amenities", "amenities"},
    {"location", "location"},
};
const std::map<std::string, std::string> CONCERN_BY_SIGNAL = {
    {"price_objection", "price"},
    {"hesitation", "hesitation"},
    {"comparing", "comparing_options"},
    {"family_discussion", "family_discussion"},
    {"wants_human", "prefers_human"},
    {"wants_callback", "callback_request"},
    {"send_details", "wants_details"},
    {"visit_interest", "visit_interest"},
    {"location_objection", "location_concern"},
    {"value_objection", "value_concern"},
    {"team_confirm", "team_confirmation"},
    {"not_interested", "not_interested"},
    {"soft_rejection", "soft_rejection"},
    {"trust_objection", "trust_concern"},
    {"investment_objection", "investment_returns"},
};

const Regex PRIORITY_SPACE_RE(
    "\\b(space|layout|spacious|room size|balcon\\w*|1070)\\b"
    "|(स्पेस|लेआउट|कमरे|बालकनी)", true);
const Regex PRIORITY_LOCATION_RE(
    "\\b(location|connectivity|commute|oragadam|workplace|distance)\\b"
    "|(लोकेशन|कनेक्टिविटी)", true);
const Regex PRIORITY_INVEST_RE(
    "\\b(invest\\w*|roi|returns?|appreciation|rental|yield|nivesh|nibesh)\\b"
    "|(निवेश|रिटर्न|किराया)", true);
const Regex PRIORITY_CUE_RE(
    "\\b(actually|instead|priority|matters?\\s+(?:most|more)"
    "|more\\s+important|zyada\\s+important|focus\\s+on|main\\s+(?:thing|factor|concern|priority)"
    "|top\\s+priority|prefer|rather|change|sabse\\s+(?:zaroori|important|pehle)"
    "|se\\s+zyada|over\\b)\\b"
    "|(दरअसल|प्राथमिकता|सबसे जरूरी|ज्यादा जरूरी|बजाय)",
    true);
const Regex PRIORITY_PROMPT_RE(
    "space.{0,20}location.{0,20}invest|matters?\\s+most|sabse\\s+important\\s+kya",
    true);

const std::vector<std::pair<std::string, std::vector<std::string>>> BENEFIT_MARKERS = {
    {"smartfit_1070_layout", {"1070", "smartfit", "smart fit", "ergonomic",
                              "cross-ventilat", "cross ventilat", "balcon"}},
    {"vastu_compliant", {"vastu", "vaastu", "वास्तु"}},
    {"township_360_acres", {"360-acre", "360 acre", "hiranandani parks", "360-एकड़"}},
    {"oragadam_hub", {"oragadam", "100+ mnc", "100+ companies", "fortune 500",
                      "auto hub", "automobile hub", "industrial hub", "ओरागडम"}},
    {"schools_hospital_retail", {"school", "cbse", "parvathy", "hospital",
                                 "retail", "स्कूल", "अस्पताल"}},
    {"clubhouse_amenities", {"clubhouse", "25,000", "themed garden",
                             "11 acres", "swimming pool", "gym"}},
    {"pricing_65l", {"65 lakh", "65l", "65 लाख"}},
};

std::map<std::string, int> NUM_WORD_MAP = {
    {"one", 1}, {"two", 2}, {"three", 3}, {"four", 4}, {"five", 5},
    {"six", 6}, {"seven", 7}, {"eight", 8}, {"nine", 9}, {"ten", 10},
};

int readiness_rank(const std::string& r) {
    if (r == "interested") return 1;
    if (r == "considering_visit") return 2;
    return 0;  // exploring / unknown
}

std::string prev_assistant_text(const SessionState& state) {
    if (state.history.size() >= 3 &&
        state.history[state.history.size() - 3].role == "assistant")
        return state.history[state.history.size() - 3].content;
    return "";
}

std::vector<std::string> detect_priority_topics(const std::string& text,
                                                const std::string& intent) {
    std::vector<std::string> hits;
    if (PRIORITY_SPACE_RE.search(text)) hits.push_back("space");
    if (PRIORITY_LOCATION_RE.search(text)) hits.push_back("location");
    if (PRIORITY_INVEST_RE.search(text)) hits.push_back("investment");
    auto has = [&](const char* h) {
        return std::find(hits.begin(), hits.end(), h) != hits.end();
    };
    if (intent == "ask_size" && !has("space")) hits.push_back("space");
    else if ((intent == "ask_location" || intent == "location_objection") &&
             !has("location")) hits.push_back("location");
    else if (intent == "ask_investment" && !has("investment"))
        hits.push_back("investment");
    return hits;
}

// Python re module exposes match positions; we approximate by searching
// each topic pattern and taking the earliest match start.
std::string pick_chosen_priority(const std::string& text,
                                 const std::vector<std::string>& hits) {
    if (hits.empty()) return "";
    if (hits.size() == 1) return hits[0];
    std::string best;
    long best_pos = -1;
    struct TP { const char* name; const Regex* re; };
    const TP tps[] = {
        {"space", &PRIORITY_SPACE_RE},
        {"location", &PRIORITY_LOCATION_RE},
        {"investment", &PRIORITY_INVEST_RE},
    };
    for (const auto& tp : tps) {
        if (std::find(hits.begin(), hits.end(), tp.name) == hits.end())
            continue;
        // find earliest match position
        std::smatch m;
        if (!tp.re->search(text, &m)) continue;
        long pos = (long)m.position(0);
        if (pos <= best_pos) continue;
        // negation checks approximated: look at 18 chars before
        std::string prefix = text.substr(pos > 18 ? pos - 18 : 0,
                                         pos > 18 ? 18 : pos);
        std::string suffix = text.substr(pos + (long)m.length(0), 14);
        if (Regex("\\b(than|over|instead of|not)\\s*$", false).search(prefix))
            continue;
        if (Regex("^\\s*se\\s+(zyada|jyada)\\b", false).search(suffix))
            continue;
        best_pos = pos;
        best = tp.name;
    }
    return best.empty() ? hits.back() : best;
}

}  // namespace

json extract_entities(const std::string& text) {
    json entities = json::object();
    std::smatch m;
    if (AMOUNT_RE.search(text, &m) || NUM_LAKH_RE.search(text, &m)) {
        // re-search again to get groups deterministically
        std::smatch m2;
        if (AMOUNT_RE.search(text, &m2)) m = m2;
        else NUM_LAKH_RE.search(text, &m2), m = m2;
        try {
            std::string numstr = m[1].str();
            numstr.erase(std::remove(numstr.begin(), numstr.end(), ','),
                         numstr.end());
            double num = std::stod(numstr);
            std::string unit = m.size() > 2 && m[2].matched
                                   ? to_lower(m[2].str()) : "";
            entities["budget_lakh"] = num * (starts_with(unit, "cr") ? 100.0 : 1.0);
            if (STRETCH_RE.search(text)) entities["budget_flexible"] = true;
        } catch (...) {}
    }
    if (BHK_RE.search(text, &m))
        entities["bhk"] = std::stoi(m[1].str());
    if (TIMELINE_RE.search(text))
        entities["timeline"] = to_lower(m.str());
    if (LOCATION_PREF_RE.search(text))
        entities["location_pref"] = to_lower(m.str());
    if (PURPOSE_RE.search(text, &m)) {
        std::string seg = to_lower(m.str());
        if (contains(seg, "invest") || contains(seg, "rental"))
            entities["purpose"] = "investment";
        else if (contains(seg, "self") || contains(seg, "end use") ||
                 contains(seg, "end-use") || contains(seg, "apne liye") ||
                 contains(seg, "apni liye") || contains(seg, "want to live") ||
                 contains(seg, "live there") || contains(seg, "rehne ke liye"))
            entities["purpose"] = "self_use";
        else
            entities["purpose"] = "family";
    }
    if (VISIT_SLOT_RE.search(text, &m)) {
        std::vector<std::string> parts;
        for (size_t i = 1; i < m.size(); ++i)
            if (m[i].matched) parts.push_back(m[i].str());
        std::string slot = join(parts, " ");
        slot = trim(slot);
        if (!slot.empty()) entities["visit_when"] = to_lower(slot);
    }
    if (FAMILY_SIZE_RE.search(text, &m)) {
        std::string size;
        for (size_t i = 1; i < m.size(); ++i)
            if (m[i].matched && !m[i].str().empty()) { size = m[i].str(); break; }
        if (!size.empty()) {
            auto it = NUM_WORD_MAP.find(to_lower(size));
            if (it != NUM_WORD_MAP.end()) entities["family_size"] = it->second;
            else {
                try { entities["family_size"] = std::stoi(size); }
                catch (...) {}
            }
        }
    }
    return entities;
}

// ---------------- MemoryEngine ----------------

MemoryEngine::MemoryEngine(SessionRepository* repo,
                           std::unique_ptr<SessionRepository> owned)
    : owned_(std::move(owned)) {
    if (owned_) repo_ = owned_.get();
    else if (repo) repo_ = repo;
    else {
        owned_ = create_repository();
        repo_ = owned_.get();
    }
}

SessionState& MemoryEngine::load(const std::string& session_id) {
    auto it = session_cache_.find(session_id);
    if (it != session_cache_.end()) {
        session_cache_hits_++;
        return it->second;
    }
    session_repo_loads_++;
    SessionState state;
    if (!repo_->load(session_id, &state)) {
        state = SessionState{};
        state.session_id = session_id;
        state.created_at = utcnow_iso();
        state.updated_at = state.created_at;
        repo_->save(state);
    }
    auto res = session_cache_.emplace(session_id, std::move(state));
    return res.first->second;
}

void MemoryEngine::evict(const std::string& session_id) {
    session_cache_.erase(session_id);
}

json MemoryEngine::session_cache_stats() const {
    return json{{"size", (int)session_cache_.size()},
                {"hits", session_cache_hits_},
                {"repo_loads", session_repo_loads_}};
}

SessionState& MemoryEngine::new_session() {
    return load(new_session_id());
}

SessionState& MemoryEngine::record_turn(
    SessionState& state, const std::string& user_text,
    const std::string& reply_text, const std::string& intent,
    const std::string& topic, const std::string* pending_goal,
    const std::string* stage, const std::vector<std::string>* shared_ids,
    const std::vector<std::string>* interests,
    const std::string& asked_followup, const std::string& signal,
    int summary_threshold, int summary_keep) {

    state.history.push_back({"user", user_text, ""});
    state.history.push_back({"assistant", reply_text, ""});
    if (!intent.empty()) state.last_intent = intent;
    if (!topic.empty()) state.last_topic = topic;
    if (shared_ids) {
        for (const auto& id : *shared_ids) {
            if (!id.empty() &&
                std::find(state.shared_topics.begin(), state.shared_topics.end(), id)
                    == state.shared_topics.end())
                state.shared_topics.push_back(id);
        }
        if (state.shared_topics.size() > 30)
            state.shared_topics.erase(state.shared_topics.begin(),
                                      state.shared_topics.end() - 30);
    }
    if (pending_goal) state.pending_goal = *pending_goal;
    if (stage) state.stage = *stage;

    json new_entities = extract_entities(user_text);
    if (new_entities.is_object())
        for (auto it = new_entities.begin(); it != new_entities.end(); ++it)
            state.entities[it.key()] = it.value();

    if (!asked_followup.empty()) {
        std::string q = trim(asked_followup);
        std::string ql = to_lower(q);
        bool seen = false;
        for (const auto& a : state.asked_followups)
            if (to_lower(a) == ql) { seen = true; break; }
        if (!seen && !q.empty()) {
            state.asked_followups.push_back(q);
            if (state.asked_followups.size() > 15)
                state.asked_followups.erase(state.asked_followups.begin(),
                                            state.asked_followups.end() - 15);
        }
        int user_turns = 0;
        for (const auto& t : state.history)
            if (t.role == "user" && !trim(t.content).empty()) user_turns++;
        entities_set(state.entities, "_fu_turn", user_turns);
    }

    std::string ulow = to_lower(user_text);
    for (const auto& kv : INTEREST_SIGNALS) {
        for (const auto& s : kv.second)
            if (contains(ulow, s)) {
                if (std::find(state.preferences.begin(), state.preferences.end(),
                              kv.first) == state.preferences.end())
                    state.preferences.push_back(kv.first);
                break;
            }
    }
    if (interests) {
        for (const auto& interest : *interests)
            if (!interest.empty() &&
                std::find(state.preferences.begin(), state.preferences.end(),
                          interest) == state.preferences.end())
                state.preferences.push_back(interest);
    }
    if (state.preferences.size() > 25)
        state.preferences.erase(state.preferences.begin(),
                                state.preferences.end() - 25);

    for (const auto& kv : OBJECTION_SIGNALS) {
        for (const auto& s : kv.second)
            if (contains(ulow, s)) {
                if (std::find(state.objections.begin(), state.objections.end(),
                              kv.first) == state.objections.end())
                    state.objections.push_back(kv.first);
                break;
            }
    }

    std::string st = stage ? *stage : "";
    update_conversation_state(state, user_text, intent, signal, st, topic,
                              interests ? *interests
                                        : std::vector<std::string>{},
                              reply_text);

    if (summary_threshold && (int)state.history.size() > summary_threshold) {
        try { state.summary = build_summary(state); } catch (...) {}
        int keep = summary_keep ? summary_keep : 12;
        if ((int)state.history.size() > keep) {
            size_t covered = state.history.size() - keep;
            state.history.erase(state.history.begin(),
                                state.history.begin() + (ptrdiff_t)covered);
            json meta = {{"covered_turns", (int)covered},
                         {"summary_len", (int)state.summary.size()},
                         {"updated_at", utcnow_iso()}};
            entities_set(state.entities, "_summary_meta", meta);
        }
    }

    state.updated_at = utcnow_iso();
    repo_->save(state);
    repo_->append_message(state.session_id, "user", user_text);
    repo_->append_message(state.session_id, "assistant", reply_text);
    repo_->log_conversation(state.session_id, user_text, reply_text,
                            intent, st);
    return state;
}

SessionState& MemoryEngine::record_agent_turn(
    SessionState& state, const std::string& reply_text,
    const std::string& intent, const std::string* stage,
    const std::string* pending_goal) {
    state.history.push_back({"assistant", reply_text, ""});
    if (!intent.empty()) state.last_intent = intent;
    if (stage) state.stage = *stage;
    if (pending_goal) state.pending_goal = *pending_goal;
    std::string st = stage ? *stage : "";
    update_conversation_state(state, "", intent, "", st, "", {}, "");
    state.updated_at = utcnow_iso();
    repo_->save(state);
    repo_->append_message(state.session_id, "assistant", reply_text);
    repo_->log_conversation(state.session_id, "", reply_text, intent, st);
    return state;
}

std::vector<json> MemoryEngine::prompt_history(const SessionState& state,
                                               int limit) const {
    std::vector<json> out;
    size_t n = state.history.size();
    size_t start = n > (size_t)limit ? n - (size_t)limit : 0;
    for (size_t i = start; i < n; ++i)
        out.push_back(json{{"role", state.history[i].role},
                           {"content", state.history[i].content}});
    return out;
}

std::string MemoryEngine::memory_summary(const SessionState& state) const {
    std::vector<std::string> parts;
    std::string name = entities_get_str(state.entities, "lead_name");
    if (!name.empty()) parts.push_back("customer name: " + name);
    std::string lang = entities_get_str(state.entities, "reply_lang");
    if (lang == "hindi" || lang == "hinglish" || lang == "english")
        parts.push_back("preferred language: " + lang);
    if (entities_get_int(state.entities, "bhk"))
        parts.push_back("interested in " +
                        std::to_string(entities_get_int(state.entities, "bhk")) +
                        " BHK");
    if (entities_get_double(state.entities, "budget_lakh")) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "budget around Rs %.6g lakh",
                      entities_get_double(state.entities, "budget_lakh"));
        // trim trailing zeros like Python :g
        parts.push_back(buf);
    }
    if (entities_get_int(state.entities, "family_size"))
        parts.push_back("family size: " +
                        std::to_string(entities_get_int(state.entities, "family_size")));
    if (!entities_get_str(state.entities, "timeline").empty())
        parts.push_back("timeline: " + entities_get_str(state.entities, "timeline"));
    if (!entities_get_str(state.entities, "location_pref").empty())
        parts.push_back("location preference: " +
                        entities_get_str(state.entities, "location_pref"));
    if (!entities_get_str(state.entities, "purpose").empty())
        parts.push_back("purpose: " + entities_get_str(state.entities, "purpose"));
    if (!state.preferences.empty())
        parts.push_back("interests: " + join(state.preferences, ", "));
    auto stated = entities_get_str_list(state.entities, "stated_interests");
    if (!stated.empty()) parts.push_back("stated interests: " + join(stated, ", "));
    if (!state.objections.empty())
        parts.push_back("objections: " + join(state.objections, ", "));
    if (!state.last_topic.empty())
        parts.push_back("last topic: " + state.last_topic);
    if (!state.pending_goal.empty())
        parts.push_back("pending: " + state.pending_goal);
    if (entities_get_str(state.entities, "_call_session") == "1" ||
        entities_get_str(state.entities, "_call_session") == "true") {
        if (state.call_permission != "granted")
            parts.push_back("call permission: " + state.call_permission);
    }
    if (!state.primary_buying_priority.empty())
        parts.push_back("primary priority: " + state.primary_buying_priority);
    if (!state.secondary_interests.empty())
        parts.push_back("secondary interests: " +
                        join(state.secondary_interests, ", "));
    if (!state.buying_purpose.empty())
        parts.push_back("buying purpose: " + state.buying_purpose);
    if (!state.unresolved_concerns.empty())
        parts.push_back("unresolved concerns: " +
                        join(state.unresolved_concerns, ", "));
    if (state.site_visit_interest) parts.push_back("site visit interest: yes");
    if (!state.customer_goal.empty() && state.customer_goal != "exploring")
        parts.push_back("customer goal: " + state.customer_goal);
    if (!state.customer_priorities.empty())
        parts.push_back("priorities: " + join(state.customer_priorities, ", "));
    if (!state.sales_readiness.empty() &&
        state.sales_readiness != "exploring")
        parts.push_back("readiness: " + state.sales_readiness);
    if (!state.last_customer_concern.empty())
        parts.push_back("last concern: " + state.last_customer_concern);
    if (!state.next_best_action.empty())
        parts.push_back("next step: " + state.next_best_action);
    if (!entities_get_str(state.entities, "pending_team_item").empty())
        parts.push_back("pending team check: " +
                        entities_get_str(state.entities, "pending_team_item").substr(0, 80));
    if (!entities_get_str(state.entities, "lead_id").empty() &&
        entities_get_str(state.entities, "_lead_saved") == "1")
        parts.push_back("lead saved: " + entities_get_str(state.entities, "lead_id"));
    else if (!entities_get_str(state.entities, "_lead_collect").empty() &&
             entities_get_str(state.entities, "_lead_collect") != "") {
        std::string lt = entities_get_str(state.entities, "lead_type");
        if (lt == "sales_manager_call") {
            std::vector<std::string> slot_parts;
            for (const char* k : {"visit_when", "lead_date", "lead_time"}) {
                std::string v = entities_get_str(state.entities, k);
                if (!v.empty()) slot_parts.push_back(v);
            }
            std::string slot = join(slot_parts, " ");
            if (!slot.empty()) parts.push_back("callback requested: " + slot);
            parts.push_back("collecting callback details");
        } else {
            parts.push_back("collecting lead details");
        }
    }
    if (!state.summary.empty()) parts.push_back("earlier: " + state.summary);
    return join(parts, "; ");
}

std::string MemoryEngine::build_summary(const SessionState& state) {
    std::vector<std::string> parts;
    parts.push_back("stage=" + state.stage);
    std::string lang = entities_get_str(state.entities, "reply_lang");
    if (lang == "hindi" || lang == "hinglish" || lang == "english")
        parts.push_back("lang=" + lang);
    std::string name = entities_get_str(state.entities, "lead_name");
    if (!name.empty()) parts.push_back("name=" + name);
    bool lead_saved = !entities_get_str(state.entities, "lead_id").empty() &&
                      entities_get_str(state.entities, "_lead_saved") == "1";
    bool lead_collect = !entities_get_str(state.entities, "_lead_collect").empty();
    if (lead_saved) {
        parts.push_back("lead_saved");
    } else if (lead_collect) {
        std::string lt = entities_get_str(state.entities, "lead_type");
        std::vector<std::string> slot_parts;
        for (const char* k : {"visit_when", "lead_date", "lead_time"}) {
            std::string v = entities_get_str(state.entities, k);
            if (!v.empty()) slot_parts.push_back(v);
        }
        std::string slot = join(slot_parts, " ");
        parts.push_back("collecting=" + (lt.empty() ? "lead" : lt) +
                        (slot.empty() ? "" : " slot=" + slot));
    }
    if (!state.unresolved_concerns.empty())
        parts.push_back("unresolved: " + join(state.unresolved_concerns, ","));
    if (!state.primary_buying_priority.empty())
        parts.push_back("primary_priority=" + state.primary_buying_priority);
    if (!state.customer_goal.empty() && state.customer_goal != "exploring")
        parts.push_back("goal=" + state.customer_goal);
    if (!state.sales_readiness.empty() && state.sales_readiness != "exploring")
        parts.push_back("readiness=" + state.sales_readiness);
    if (entities_get_int(state.entities, "bhk"))
        parts.push_back(std::to_string(entities_get_int(state.entities, "bhk")) + " BHK");
    if (entities_get_double(state.entities, "budget_lakh")) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "budget ~Rs %.6g lakh",
                      entities_get_double(state.entities, "budget_lakh"));
        parts.push_back(buf);
    }
    if (!state.preferences.empty())
        parts.push_back("interests: " + join(state.preferences, ", "));
    if (!state.objections.empty())
        parts.push_back("objections: " + join(state.objections, ", "));
    if (!state.shared_topics.empty())
        parts.push_back(std::to_string(state.shared_topics.size()) +
                        " KB entries explained");
    if (!state.last_topic.empty())
        parts.push_back("last topic: " + state.last_topic);
    if (!state.pending_goal.empty())
        parts.push_back("pending: " + state.pending_goal);
    return join(parts, "; ");
}

bool MemoryEngine::is_anaphoric(const std::string& text) {
    return ANAPHORA_RE.search(text);
}

// ---------------- update_conversation_state ----------------

void update_conversation_state(SessionState& state,
                               const std::string& user_text,
                               const std::string& intent,
                               const std::string& signal,
                               const std::string& stage_in,
                               const std::string& topic,
                               const std::vector<std::string>& interests,
                               const std::string& reply_text) {
    std::string stage = !stage_in.empty() ? stage_in : state.stage;

    // call permission
    if (signal == "busy" || signal == "pause" || intent == "busy") {
        // pending
    } else if (intent == "not_interested") {
        state.call_permission = "declined";
    } else if (!trim(user_text).empty() &&
               intent != "greeting" && intent != "thanks" &&
               intent != "goodbye") {
        state.call_permission = "granted";
    }

    // customer goal & buying_purpose
    std::string purpose = entities_get_str(state.entities, "purpose");
    if (purpose == "investment") {
        state.customer_goal = "investment";
        state.buying_purpose = "investment";
    } else if (purpose == "family") {
        state.customer_goal = "family_home";
        state.buying_purpose = "family_home";
    } else if (purpose == "self_use") {
        state.customer_goal = "family_home";
        state.buying_purpose = "self_use";
    } else if (state.customer_goal.empty()) {
        state.customer_goal = "exploring";
    }

    // stated_interests
    auto stated = entities_get_str_list(state.entities, "stated_interests");
    bool has_family = std::find(stated.begin(), stated.end(), "family") != stated.end();
    bool has_invest = std::find(stated.begin(), stated.end(), "investment") != stated.end();
    if (has_family && has_invest) {
        state.buying_purpose = "both";
    } else if (!stated.empty() && state.buying_purpose.empty()) {
        state.buying_purpose = has_invest ? "investment" : "family_home";
    }

    // primary_buying_priority & secondary_interests
    std::string prev_q = prev_assistant_text(state);
    bool answering_priority_prompt = PRIORITY_PROMPT_RE.search(prev_q);
    bool explicit_priority_cue = PRIORITY_CUE_RE.search(user_text);
    auto hits = detect_priority_topics(user_text, intent);
    std::string chosen = pick_chosen_priority(user_text, hits);
    if (!chosen.empty()) {
        if (state.primary_buying_priority.empty()) {
            state.primary_buying_priority = chosen;
        } else if (chosen != state.primary_buying_priority &&
                   (explicit_priority_cue || answering_priority_prompt)) {
            std::string old = state.primary_buying_priority;
            if (std::find(state.secondary_interests.begin(),
                          state.secondary_interests.end(), old) ==
                state.secondary_interests.end())
                state.secondary_interests.push_back(old);
            state.primary_buying_priority = chosen;
            state.secondary_interests.erase(
                std::remove(state.secondary_interests.begin(),
                            state.secondary_interests.end(), chosen),
                state.secondary_interests.end());
        }
    }
    int word_count = 0;
    {
        std::istringstream iss(user_text);
        std::string w;
        while (iss >> w) word_count++;
    }
    bool prompt_answer = answering_priority_prompt && word_count <= 4;
    if (state.primary_buying_priority == "investment" &&
        state.buying_purpose.empty() &&
        user_text.find('?') == std::string::npos &&
        (explicit_priority_cue || prompt_answer)) {
        state.buying_purpose = "investment";
    }

    for (const auto& h : hits)
        if (h != state.primary_buying_priority &&
            std::find(state.secondary_interests.begin(),
                      state.secondary_interests.end(), h) ==
                state.secondary_interests.end())
            state.secondary_interests.push_back(h);
    auto add_secondary = [&](const std::string& cat) {
        if (!cat.empty() && cat != state.primary_buying_priority &&
            std::find(state.secondary_interests.begin(),
                      state.secondary_interests.end(), cat) ==
                state.secondary_interests.end())
            state.secondary_interests.push_back(cat);
    };
    for (const auto& i : interests) add_secondary(i);
    if (!topic.empty()) add_secondary(topic);
    if (state.secondary_interests.size() > 12)
        state.secondary_interests.erase(state.secondary_interests.begin(),
                                        state.secondary_interests.end() - 12);

    // customer_priorities
    auto add_prio = [&](const std::string& p) {
        if (!p.empty() &&
            std::find(state.customer_priorities.begin(),
                      state.customer_priorities.end(), p) ==
                state.customer_priorities.end())
            state.customer_priorities.push_back(p);
    };
    if (!state.primary_buying_priority.empty())
        add_prio(state.primary_buying_priority);
    for (const auto& kv : PRIORITY_BY_ENTITY)
        if (entities_get_double(state.entities, kv.first) != 0.0 ||
            entities_get_int(state.entities, kv.first) != 0 ||
            !entities_get_str(state.entities, kv.first).empty())
            add_prio(kv.second);
    for (const auto& pref : state.preferences) {
        auto it = PRIORITY_BY_PREF.find(pref);
        if (it != PRIORITY_BY_PREF.end()) add_prio(it->second);
    }
    if (state.customer_priorities.size() > 12)
        state.customer_priorities.erase(state.customer_priorities.begin(),
                                        state.customer_priorities.end() - 12);

    // known_answers / current_topic
    auto add_known = [&](const std::string& cat) {
        if (!cat.empty() &&
            std::find(state.known_answers.begin(), state.known_answers.end(),
                      cat) == state.known_answers.end())
            state.known_answers.push_back(cat);
    };
    add_known(topic);
    for (const auto& i : interests) add_known(i);
    if (state.known_answers.size() > 20)
        state.known_answers.erase(state.known_answers.begin(),
                                  state.known_answers.end() - 20);
    if (!state.last_topic.empty()) state.current_topic = state.last_topic;

    // benefits_already_explained
    if (!reply_text.empty() && stage != "opening" &&
        intent != "permission_granted" && intent != "proactive_opening") {
        std::string rlow = to_lower(reply_text);
        for (const auto& bm : BENEFIT_MARKERS) {
            bool hit = false;
            for (const auto& cue : bm.second)
                if (contains(rlow, cue)) { hit = true; break; }
            if (hit &&
                std::find(state.benefits_already_explained.begin(),
                          state.benefits_already_explained.end(),
                          bm.first) == state.benefits_already_explained.end())
                state.benefits_already_explained.push_back(bm.first);
        }
        if (state.benefits_already_explained.size() > 20)
            state.benefits_already_explained.erase(
                state.benefits_already_explained.begin(),
                state.benefits_already_explained.end() - 20);
    }

    // stated_concerns / unresolved_concerns
    std::string concern;
    {
        auto it = CONCERN_BY_SIGNAL.find(signal);
        if (it != CONCERN_BY_SIGNAL.end()) concern = it->second;
        else {
            auto it2 = CONCERN_BY_SIGNAL.find(intent);
            if (it2 != CONCERN_BY_SIGNAL.end()) concern = it2->second;
        }
    }
    if (!concern.empty()) {
        state.last_customer_concern = concern;
        static const std::set<std::string> soft = {
            "visit_interest", "wants_details", "callback_request"};
        if (!soft.count(concern) &&
            std::find(state.stated_concerns.begin(), state.stated_concerns.end(),
                      concern) == state.stated_concerns.end())
            state.stated_concerns.push_back(concern);
        static const std::set<std::string> unresolved_set = {
            "price", "hesitation", "comparing_options", "family_discussion",
            "location_concern", "value_concern", "team_confirmation",
            "soft_rejection", "trust_concern", "investment_returns"};
        if (unresolved_set.count(concern) &&
            std::find(state.unresolved_concerns.begin(),
                      state.unresolved_concerns.end(), concern) ==
                state.unresolved_concerns.end())
            state.unresolved_concerns.push_back(concern);
    } else if (starts_with(intent, "ask_") || intent == "general_question") {
        state.last_customer_concern = "";
    }

    // site_visit_interest
    bool visit_signal = intent == "visit_interest" || signal == "visit_interest" ||
                        stage == "conversion" ||
                        !entities_get_str(state.entities, "visit_when").empty() ||
                        !entities_get_str(state.entities, "_lead_collect").empty() ||
                        !entities_get_str(state.entities, "_lead_saved").empty();
    if (intent != "not_interested" && visit_signal) {
        state.site_visit_interest = true;
        for (const char* softc : {"hesitation", "value_concern"})
            if (concern != softc)
                state.unresolved_concerns.erase(
                    std::remove(state.unresolved_concerns.begin(),
                                state.unresolved_concerns.end(), softc),
                    state.unresolved_concerns.end());
    } else if (intent == "not_interested") {
        state.site_visit_interest = false;
    }
    if (state.stated_concerns.size() > 12)
        state.stated_concerns.erase(state.stated_concerns.begin(),
                                    state.stated_concerns.end() - 12);
    if (state.unresolved_concerns.size() > 12)
        state.unresolved_concerns.erase(state.unresolved_concerns.begin(),
                                        state.unresolved_concerns.end() - 12);

    // sales readiness
    if (intent == "not_interested" || stage == "closed") {
        state.sales_readiness = "not_interested";
    } else {
        if (state.sales_readiness == "not_interested" &&
            (starts_with(intent, "ask_") || intent == "general_question"))
            state.sales_readiness = "exploring";
        std::string target = state.sales_readiness.empty()
                                 ? "exploring" : state.sales_readiness;
        if (intent == "visit_interest" || intent == "ask_booking" ||
            stage == "visit_cta" || stage == "conversion" ||
            !entities_get_str(state.entities, "visit_when").empty()) {
            target = "considering_visit";
        } else if (intent == "send_details" || intent == "wants_callback" ||
                   stage == "callback") {
            if (readiness_rank(target) < readiness_rank("interested"))
                target = "interested";
        }
        if (readiness_rank(target) >=
            readiness_rank(state.sales_readiness.empty()
                               ? "exploring" : state.sales_readiness))
            state.sales_readiness = target;
    }

    state.next_best_action = next_best_action(state, stage);
}

std::string next_best_action(const SessionState& state,
                             const std::string& stage) {
    if (state.sales_readiness == "not_interested" || stage == "closed")
        return "close_politely";
    if (!entities_get_str(state.entities, "_lead_collect").empty())
        return "collect_lead_details";
    if (!entities_get_str(state.entities, "_lead_saved").empty())
        return "lead_saved_close";
    const std::string& pg = state.pending_goal;
    if (pg == "resume_conversation") return "resume_when_customer_free";
    if (pg == "confirm_visit_slot" || stage == "conversion" ||
        !entities_get_str(state.entities, "visit_when").empty())
        return "confirm_visit_request_with_team";
    if (stage == "callback" || pg == "offer_sales_manager_call")
        return "offer_sales_manager_call";
    if (pg == "await_team_confirmation" ||
        !entities_get_str(state.entities, "pending_team_item").empty())
        return "await_team_confirmation";
    if (pg == "customer_reviewing_details") return "share_details_option";
    if (stage == "visit_cta" || state.sales_readiness == "considering_visit")
        return "offer_site_visit";
    if (pg == "reassure_and_offer_options" || pg == "address_budget_concern")
        return pg;
    if (stage == "objection" || !state.last_customer_concern.empty())
        return "address_customer_concern";
    if (stage == "opening") {
        if (!entities_get_str(state.entities, "_call_session").empty() &&
            state.call_permission != "granted")
            return "check_call_permission";
        return "introduce_project";
    }
    if (stage == "qualification") return "continue_need_discovery";
    if (stage == "value_build" || stage == "presentation")
        return "present_relevant_value";
    return "continue_discovery";
}

}  // namespace pk
