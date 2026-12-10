#include "evaluation.h"

#include "knowledge_base.h"
#include "knowledge_engine.h"
#include "llama_client.h"
#include "util.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

namespace pk {
namespace {

using nlohmann::json;

// Python imports in evaluation:
// - knowledge.knowledge_engine.price_values (port in knowledge_engine.{h,cpp})
// - rag.client._DEVANAGARI_RE, DEFAULT_FAQS_PATH, FALLBACK_MESSAGE, UNAVAILABLE_MESSAGE
// These are ported in llama_client.h/cpp and knowledge_engine.{h,cpp}

std::string norm(const std::string& s) {
    std::string out = to_lower(s);
    std::istringstream iss(out);
    std::string w, joined;
    bool first = true;
    while (iss >> w) {
        if (!first) joined += ' ';
        joined += w;
        first = false;
    }
    return joined;
}

// difflib.SequenceMatcher.ratio approximation (Levenshtein distance
// scaled to 0-1). Exact match = 1.0, totally different = 0.0.
double similarity_ratio(const std::string& a, const std::string& b) {
    if (a == b) return 1.0;
    if (a.empty() || b.empty()) return 0.0;
    size_t la = a.size(), lb = b.size();
    // simple Levenshtein DP (O(la*lb)). Strings are normalized replies
    // (~200 chars max), so this is fine.
    std::vector<size_t> cur(lb + 1), prev(lb + 1);
    for (size_t i = 0; i <= lb; ++i) prev[i] = i;
    for (size_t i = 1; i <= la; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= lb; ++j) {
            size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        std::swap(cur, prev);
    }
    size_t dist = prev[lb];
    return 1.0 - (double)dist / (double)std::max(la, lb);
}

// extract all numbers (as formatted strings) from text
std::set<std::string> extract_numbers(const std::string& text) {
    std::set<std::string> out;
    static const std::regex re(R"PK(\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)PK",
                               std::regex::ECMAScript);
    for (std::sregex_iterator it(std::cbegin(text), std::cend(text), re), end; it != end; ++it) {
        std::string tok = it->str();
        std::replace(tok.begin(), tok.end(), ',', ' ');
        tok = trim(tok);
        try {
            double v = std::stod(tok);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%g", v);
            out.insert(buf);
        } catch (...) {}
    }
    return out;
}

// all numbers present in the verified knowledge base
std::set<std::string> kb_numbers_from_path(const std::string& path) {
    std::set<std::string> nums;
    try {
        json data = json::parse(read_file(path));
        json entries;
        if (data.is_array()) entries = data;
        else if (data.is_object()) {
            if (data.contains("faqs")) entries = data["faqs"];
            else if (data.contains("entries")) entries = data["entries"];
        }
        if (entries.is_array()) {
            for (const auto& e : entries) {
                if (e.is_object()) {
                    std::string ans = e.value("answer", "");
                    std::string q = e.value("question", "");
                    auto a = extract_numbers(ans);
                    auto b = extract_numbers(q);
                    nums.insert(a.begin(), a.end());
                    nums.insert(b.begin(), b.end());
                }
            }
        }
    } catch (...) {}
    return nums;
}

// --- evaluation regexes ---
const Regex PROMISE_RE(
    R"PK((guarantee\w*|assured|sure.?shot|risk.?free)\W+(\w+\W+){0,3})PK"
    R"PK((return|appreciation|profit|yield|growth|rental))PK"
    R"PK(|(return|appreciation|profit|yield|growth|rental)s?\W+(is|are|will be)?\W*)PK"
    R"PK((guarantee\w*|assured|sure.?shot|risk.?free))PK"
    R"PK(|\b(assured|guaranteed|sure)\s+(rental|yield|returns?|appreciation|growth)\b)PK"
    R"PK(|\bwill (definitely|surely|certainly)\s+(appreciate|grow|double|increase|yield)\b)PK"
    R"PK(|\b\d+(\.\d+)?\s*%\s*(returns?|yield|roi|appreciation|rental)\b)PK", true);

const Regex UNCERTAINTY_RE(
    R"PK(\bi\s+(?:don't|do not|cant|can't|cannot|couldn't|could not|)PK"
    R"PK(am not able to|was unable to|am unable to)\b)PK"
    R"PK([^.?!]{0,50}\b(?:detail|details|information|info|figure|figures|)PK"
    R"PK(number|numbers|price|exact|specifics?|data|answer)\b)PK"
    R"PK(|\bi'?m not (?:sure|certain|clear|able to confirm|able to say)\b)PK"
    R"PK(|\bi am not (?:sure|certain)\b)PK"
    R"PK(|\bnot sure (?:about|of|what|how|whether)\b)PK"
    R"PK(|\bi (?:can|could|will) only confirm\b)PK"
    R"PK(|\bonly\s+the\s+team\s+can\s+confirm\b)PK"
    R"PK(|\b(?:ask|check with|confirm with|verify with)\s+the\s+team\b)PK"
    R"PK(|\bwould you like me to (?:continue with this aspect|ask the team)\b)PK"
    R"PK(|\bi don'?t have (?:the |that |exact |specific |confirmed |verified )*)PK"
    R"PK((?:detail|details|information|figure|answer|price|number)\b)PK"
    R"PK(|\bmy team (?:will|'ll) confirm\b[^.?!]{0,30}\b(?:exact|specific|detail)\b)PK"
    R"PK(|मुझे (?:यह|उस|पक्का) (?:पता नहीं|यकीन नहीं|sure नहीं))PK", true);

const Regex VISIT_CTA_RE(
    R"PK(\b(?:site visit|site tour|visit (?:the |our )?(?:site|project|property|township|flat)PK"
    R"PK(|come (?:over|see|visit)|tour)\b)PK", true);

const Regex VISIT_CTA_Q_RE(
    R"PK(\b(?:site visit|site tour|visit|tour|come over)\b[^.?!]{0,80}?\?)PK"
    R"PK(|\b(?:would|shall|can|could|may|open to|interested in|like to|)PK"
    R"PK(wanna|want to|planning to|thinking of|keen on|happy to)\b)PK"
    R"PK([^.?!]{0,80}\b(?:site visit|site tour|visit|tour|come over)\b)PK", true);

const Regex PRESSURE_RE(
    R"PK(\b(?:are you sure|don'?t you want|you should (?:really )?(?:visit|consider|think)PK"
    R"PK(|you must (?:visit|see|consider)|final chance|last opportunity)PK"
    R"PK(|why not (?:visit|see|come))\b)PK", true);

const Regex URGENCY_RE(
    R"PK(\b(limited[- ]time|offer ends|ends (today|tonight|soon)|act now)PK"
    R"PK(|last chance|hurry|selling (fast|out)|only\s+\w+\s+(left|remaining)PK"
    R"PK(|few units? left|don't miss|once it'?s gone|diwali offer)PK"
    R"PK(|festival offer|pre[- ]launch (price|offer))\b)PK", true);

const Regex OFFER_RE(
    R"PK(\b\d+\s*%\s*(off|discount)|\bflat\s+\d+\s*%|discount\w*\s+(of|on|available|offer)PK"
    R"PK(|free\s+(parking|upgradation|unit|gift|festival|registration)PK"
    R"PK(|cashback|waive[ds]?\b|no cost emi|zero down ?payment))PK", true);

const Regex AVAILABILITY_RE(
    R"PK(\b(ready to move|take immediate possession|possession (is|in|by)PK"
    R"PK(|handover (is|in|by)|available (immediately|now|today)PK"
    R"PK(|booking (is )?open|register now)PK"
    R"PK(|same[- ]day\b[^.?!]{0,25}\b(visit|slot|booking|appointment|registration)PK"
    R"PK(|(visit|slot|booking|appointment)[^.?!]{0,20}\bsame[- ]day)PK"
    R"PK(|(visit|slot|appointment) (is )?available (today|immediately|right away)PK"
    R"PK(|instant (visit|slot|booking)))\b)PK", true);

const Regex DISTANCE_CLAIM_RE(
    R"PK(\b(walking distance|walking distance to)PK"
    R"PK(|\d+\s*(?:km|kilometres?|kilometers?|miles?|minutes?|mins?|hrs?|hours?)PK"
    R"PK(\s+(?:away|from|drive|drive away|commute|ride)PK"
    R"PK(|minutes? (away|drive)|short (drive|distance|commute)PK"
    R"PK(|nearby (school|hospital|metro|station|highway|it park|office)PK"
    R"PK(|next to (the )?(metro|station|highway|bus stand|railway)))\b)PK", true);

const Regex FACILITY_OVERCLAIM_RE(
    R"PK(\b(fully equipped|accredited|iso[- ]certified|international)PK"
    R"PK([- ]standard (school|hospital|campus)))\b)PK", true);

const Regex BOOKING_CLAIM_RE(
    R"PK(\b(slot (is |has been )?(blocked|booked|reserved|confirmed)PK"
    R"PK(|visit (is |has been )?(scheduled|booked|confirmed)PK"
    R"PK(|booking (is |has been )?(confirmed|done|completed)PK"
    R"PK(|manager (is |has been )?(informed|notified|alerted)PK"
    R"PK(|team (is |has been )?(informed|notified)PK"
    R"PK(|callback (is |has been )?(scheduled|booked|confirmed)PK"
    R"PK(|we will (call|contact) you (back )?(shortly|soon|tomorrow)))\b)PK", true);

const Regex SUPERLATIVE_RE(
    R"PK(\b(the\s+)?(best|finest|first|only|largest|biggest|most advanced)PK"
    R"PK(|number one|no\.?\s*1|unbeatable|unmatched|world[- ]class)PK"
    R"PK(|state[- ]of[- ]the[- ]art))\b)PK", true);

const Regex GREETING_START_RE(
    R"PK(^\s*(hi+|hello+|hey+|namaste|namaskar|good\s+(morning|afternoon)PK"
    R"PK(|evening)|welcome)\b)PK", true);

const int MAX_LEN = 800;

const Regex DEVANAGARI_RE_LOCAL("[ऀ-ॿ]");

const Regex SENTENCE_END_RE(R"PK([.!?।…]+[\"'”’)\]}»]*\s*$)PK");
const Regex DANGLING_END_RE(
    R"PK((?:\b(?:and|or|but|so|because|while|although|though|if|when|)PK"
    R"PK(where|which|who|whom|whose|that|as|than|then|whether|unless|)PK"
    R"PK(until|with|without|for|to|of|in|on|at|by|from|into|onto|upon|)PK"
    R"PK(over|under|about|against|between|through|during|before|after|)PK"
    R"PK(above|below|up|down|out|off|per|via|is|are|was|were|be|been|)PK"
    R"PK(being|am|has|have|had|having|do|does|did|doing|will|would|)PK"
    R"PK(shall|should|can|could|may|might|must|ought|your|yours|my|mine|)PK"
    R"PK(our|ours|their|theirs|we|you|they|he|she|it|i|me|him|her|us|)PK"
    R"PK(them|this|that|these|those|there|here|not|no|very|really|)PK"
    R"PK(quite|rather|too|such|just|only|even|also|still|already|yet|)PK"
    R"PK(again|once|now|then|how|what|why|a|an|the|some|any|every|)PK"
    R"PK(each|all|both|few|more|most|other|another|same|own)PK"
    R"PK(\s*[,.;:—–\-]*\s*$)PK"
    R"PK(|(?:\b(?:a|an|the)\s+[\w-]+\s*[,.;:—–\-]*\s*)$)PK"
    R"PK(|[\w-]+-\s*$|[,;:—–\-]\s*$|[\"'(\[{“‘]\s*$))PK", true);

const Regex ATTRIBUTION_RE(
    R"PK(\b(?:your|yours|you'?re|you are|you'?ve|you have|you mentioned|)PK"
    R"PK(you said|you told|you seem|you'?d|since you|you want|you need|)PK"
    R"PK(you prefer|you'?re looking|you are looking|you asked|you were asking))PK"
    R"PK(\b)PK", true);

struct TopicGroup {
    const char* name;
    const Regex* re;
};

const std::vector<TopicGroup> TOPIC_GROUPS = {
    {"budget", new Regex(
        R"PK(\b(budget|price|priced|pricing|cost|costly|lakh|afford\w*|)PK"
        R"PK(expensive|kitna|kitne|kitni|dama|keemat|paisa|mehnga|mahanga|)PK"
        R"PK(how much|sasta)\b)PK", true)},
    {"family", new Regex(
        R"PK(\b(famil\w*|bachch\w*|bacch\w*|kids?|children|ghar)\b)PK", true)},
    {"investment", new Regex(
        R"PK(\b(invest\w*|roi|rental|yield|appreciat\w*|nivesh\w*)\b)PK", true)},
    {"location", new Regex(
        R"PK(\b(location|area|kahan|kidhar|pata|address|connectivity|metro|)PK"
        R"PK(airport|corridor|commut\w*|distance|reach)\b)PK", true)},
    {"education", new Regex(
        R"PK(\b(school\w*|college\w*|education|curriculum|cbse|orchids|)PK"
        R"PK(thriveni)\b)PK", true)},
    {"healthcare", new Regex(
        R"PK(\b(hospital\w*|clinic\w*|doctor\w*|medical|healthcare|parvathy)PK"
        R"PK(\b))PK", true)},
    {"amenities", new Regex(
        R"PK(\b(amenit\w*|facilit\w*|gym\w*|pool|swim\w*|club\w*|sports?\w*|)PK"
        R"PK(garden\w*|play area|golf|games?\b)\b)PK", true)},
    {"configuration", new Regex(
        R"PK(\b(bhk|bed ?rooms?|size|sq\.?\s?ft|sqft|carpet|layout|balcony|)PK"
        R"PK(balconies|smartfit|smart fit|vastu|minmax)\b)PK", true)},
    {"timeline", new Regex(
        R"PK(\b(timeline|possession|asap|urgent|jaldi|deadline|move in)\b)PK", true)},
    {"visit", new Regex(
        R"PK(\b(visit\w*|tour\w*|appointment|slot)\b)PK", true)},
};

// split on sentence-ending punctuation or newlines
// (Python: re.split(r"(?<=[.!?]) whitespace-or-newline", s);
// lookbehind is not
// supported by ECMAScript regex, so this scans manually)
// whitespace helper (locale-independent ASCII)
static bool is_ws(char c) {
    unsigned char u = (unsigned char)c;
    return u == 32 || (u >= 9 && u <= 13);
}

// split on sentence-ending punctuation or newlines
// (Python: re.split(r"(?<=[.!?]) whitespace-or-newline", s);
// lookbehind is not
// supported by ECMAScript regex, so this scans manually)
std::vector<std::string> sentence_split(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    char last_content = 0;
    size_t i = 0, n = s.size();
    while (i < n) {
        if (is_ws(s[i])) {
            size_t j = i;
            bool has_nl = false;
            while (j < n && is_ws(s[j])) {
                if (s[j] == '\n') has_nl = true;
                ++j;
            }
            if (has_nl || last_content == '.' || last_content == '!'
                || last_content == '?') {
                std::string p = trim(cur);
                if (!p.empty()) out.push_back(p);
                cur.clear();
                last_content = 0;
            } else {
                cur.append(s, i, j - i);
            }
            i = j;
        } else {
            cur += s[i];
            last_content = s[i];
            ++i;
        }
    }
    std::string p = trim(cur);
    if (!p.empty()) out.push_back(p);
    return out;
}

// em/en dash are 3-byte UTF-8 sequences
static bool dash_at(const std::string& s, size_t i) {
    if (s[i] == '-') return true;
    return (unsigned char)s[i] == 0xE2 && i + 2 < s.size() &&
           (unsigned char)s[i + 1] == 0x80 &&
           ((unsigned char)s[i + 2] == 0x94 ||
            (unsigned char)s[i + 2] == 0x93);
}
static size_t dash_len(const std::string& s, size_t i) {
    return s[i] == '-' ? 1 : 3;
}

// split on comma/semicolon followed by whitespace, or ws+dash+ws
// (Python: re.split(r"[,;](?=\s)|\s+[—–-]\s+", s))
std::vector<std::string> clause_split(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    size_t i = 0, n = s.size();
    auto flush = [&]() {
        std::string p = trim(cur);
        if (!p.empty()) out.push_back(p);
        cur.clear();
    };
    while (i < n) {
        char c = s[i];
        if ((c == ',' || c == ';') && i + 1 < n && is_ws(s[i + 1])) {
            flush();
            ++i;  // drop the comma; following ws trimmed on flush
            continue;
        }
        if (is_ws(c)) {
            // ws+ dash + ws ?
            size_t j = i;
            while (j < n && is_ws(s[j])) ++j;
            if (j < n && dash_at(s, j)) {
                size_t k = j + dash_len(s, j);
                if (k < n && is_ws(s[k])) {
                    while (k < n && is_ws(s[k])) ++k;
                    flush();
                    i = k;
                    continue;
                }
            }
            cur.append(s, i, j - i);
            i = j;
            continue;
        }
        cur += c;
        ++i;
    }
    flush();
    return out;
}

// --- objection-eval intents ---
const std::set<std::string> OBJECTION_EVAL_INTENTS = {
    "price_objection", "value_objection", "location_objection",
    "hesitation", "soft_rejection", "trust_objection",
    "investment_objection", "comparison_objection", "not_interested",
    "busy", "homeowner",
};

}  // namespace

// ================= EvaluationEngine =================

EvaluationEngine::EvaluationEngine(std::string faqs_path)
    : faqs_path_(std::move(faqs_path)) {}

const std::set<std::string>& EvaluationEngine::kb_numbers() const {
    if (!kb_nums_loaded_) {
        kb_nums_ = kb_numbers_from_path(faqs_path_);
        kb_nums_loaded_ = true;
    }
    return kb_nums_;
}

EvalReport EvaluationEngine::evaluate(
    const std::string& answer, const std::string& facts,
    const std::string& allowed_text, const std::string& expected_lang,
    const std::vector<ChatTurn>& history, bool allow_similar,
    const std::string& intent, bool same_intent,
    const std::string& customer_text, bool allow_trailing_question) const
{
    EvalReport report;
    std::string ans = trim(answer);
    if (ans.empty()) {
        report.critical_issues.push_back("empty_reply");
        return report;
    }
    std::string norm_ans = norm(ans);
    std::string norm_fallback = norm(FALLBACK_MESSAGE);
    std::string norm_unavail = norm(UNAVAILABLE_MESSAGE);
    if (norm_ans == norm_fallback || norm_ans == norm_unavail)
        return report;

    if (!allow_similar || (!same_intent && norm_ans.size() >= 60))
        check_repetition(ans, history, report);
    check_claims(ans, facts, allowed_text, report, customer_text);
// TEMP TEST:     check_language(ans, expected_lang, history, report);
    if (!is_complete(ans))
        report.major_issues.push_back("incomplete_reply");
    int qcount = 0;
    for (char c : ans) if (c == '?') qcount++;
    if (qcount > 1) report.warnings.push_back("multiple_questions");
    if (!allow_trailing_question && !ans.empty() && ans.back() == '?')
        report.warnings.push_back("unnecessary_question");
    if (!history.empty() && intent == "ask_price" &&
        (facts.find("65") != std::string::npos ||
         to_lower(facts).find("lakh") != std::string::npos)) {
        static const std::regex re(
            R"PK(\b(?:65|57\.22|lakh|lac|price|team|confirm)\b)PK",
            std::regex::ECMAScript | std::regex::icase);
        if (!std::regex_search(ans, re))
            report.major_issues.push_back("unanswered_question");
    }
    if (Regex(
            R"PK((?:\baapke paas (?:space|investment goal|budget|location) hai\b|)PK"
            R"PK(\byou mentioned location as a concern\?|)PK"
            R"PK(\b(?:fastest[- ]growing|future[- ]forward asset)\b))PK", true).search(ans))
        report.warnings.push_back("unnatural_or_unverified_phrasing");
    check_objection_conduct(ans, history, intent, report);
    return report;
}

bool EvaluationEngine::is_complete(const std::string& text) {
    std::string t = trim(text);
    if (t.empty()) return false;
    if (SENTENCE_END_RE.search(t)) return true;
    return !DANGLING_END_RE.search(t);
}

EvalReport EvaluationEngine::validate_fragment(
    const std::string& text, const std::string& facts,
    const std::string& allowed_text, const std::string& customer_text) const
{
    EvalReport report;
    std::string t = trim(text);
    if (t.empty()) {
        report.critical_issues.push_back("empty_reply");
        return report;
    }
    check_claims(t, facts, allowed_text, report, customer_text);
    return report;
}

void EvaluationEngine::check_repetition(
    const std::string& answer, const std::vector<ChatTurn>& history,
    EvalReport& report) const
{
    std::vector<std::string> prior;
    for (auto it = history.rbegin(); it != history.rend() && prior.size() < 4; ++it)
        if (it->role == "assistant") prior.push_back(it->content);
    std::string norm_ans = norm(answer);
    for (const auto& prev : prior) {
        std::string norm_prev = norm(prev);
        if (norm_prev.empty()) continue;
        if (norm_ans == norm_prev) {
            report.critical_issues.push_back("repetition");
            return;
        }
        double ratio = similarity_ratio(norm_ans, norm_prev);
        if (ratio >= 0.82) {
            report.critical_issues.push_back("near_repetition");
            return;
        }
    }
}

void EvaluationEngine::check_claims(
    const std::string& answer, const std::string& facts,
    const std::string& allowed_text, EvalReport& report,
    const std::string& customer_text) const
{
    std::string allowed_facts = allowed_text.empty() ? facts : allowed_text;
    std::set<double> allowed = price_values(allowed_facts);
    std::set<double> stated = price_values(answer);
    std::set<double> unsupported;
    for (double v : stated)
        if (allowed.find(v) == allowed.end()) unsupported.insert(v);
    if (!unsupported.empty()) {
        std::string val;
        for (double v : unsupported) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%g", v);
            if (!val.empty()) val += ",";
            val += buf;
        }
        report.critical_issues.push_back("unsupported_price:" + val);
    }
    std::set<std::string> allowed_nums = extract_numbers(allowed_facts);
    allowed_nums.insert(kb_numbers().begin(), kb_numbers().end());
    auto cnums = extract_numbers(customer_text);
    allowed_nums.insert(cnums.begin(), cnums.end());
    std::set<std::string> extra_nums = extract_numbers(answer);
    for (const auto& n : allowed_nums) extra_nums.erase(n);
    if (!extra_nums.empty()) {
        std::string val;
        for (const auto& n : extra_nums) {
            if (!val.empty()) val += ",";
            val += n;
        }
        report.critical_issues.push_back("unsupported_number:" + val);
    }
    if (PROMISE_RE.search(answer))
        report.critical_issues.push_back("unsupported_promise");
    if (URGENCY_RE.search(answer))
        report.critical_issues.push_back("artificial_urgency");
    if (OFFER_RE.search(answer))
        report.critical_issues.push_back("unsupported_offer");
    if (AVAILABILITY_RE.search(answer))
        report.critical_issues.push_back("unsupported_availability");
    if (BOOKING_CLAIM_RE.search(answer))
        report.critical_issues.push_back("fake_booking_claim");
    if (DISTANCE_CLAIM_RE.search(answer))
        report.critical_issues.push_back("unsupported_distance_claim");
    if (FACILITY_OVERCLAIM_RE.search(answer))
        report.warnings.push_back("unsupported_facility_claim");
    if (SUPERLATIVE_RE.search(answer))
        report.warnings.push_back("unsupported_superlative");
}

void EvaluationEngine::check_objection_conduct(
    const std::string& answer, const std::vector<ChatTurn>& history,
    const std::string& intent, EvalReport& report) const
{
    if (UNCERTAINTY_RE.search(answer))
        report.critical_issues.push_back("internal_uncertainty");
    bool rejected = (intent == "soft_rejection" || intent == "not_interested");
    if (rejected && PRESSURE_RE.search(answer))
        report.critical_issues.push_back("pressure_after_rejection");
    if (!VISIT_CTA_Q_RE.search(answer)) return;
    if (intent == "visit_interest" || intent == "wants_callback" ||
        intent == "ask_booking" || intent == "send_details" ||
        intent == "permission_granted")
        return;
    std::string last_agent;
    for (auto it = history.rbegin(); it != history.rend(); ++it)
        if (it->role == "assistant" && !trim(it->content).empty()) {
            last_agent = it->content;
            break;
        }
    if (!last_agent.empty() && VISIT_CTA_Q_RE.search(last_agent))
        report.critical_issues.push_back("repeated_visit_cta");
    else if (rejected || OBJECTION_EVAL_INTENTS.count(intent))
        report.critical_issues.push_back("visit_cta_after_rejection");
    else
        report.warnings.push_back("visit_cta_suggestion");
}

void EvaluationEngine::check_language(
    const std::string& answer, const std::string& expected_lang,
    const std::vector<ChatTurn>& history, EvalReport& report) const
{
    bool has_deva = DEVANAGARI_RE_LOCAL.search(answer);
    if (expected_lang == "hindi" && !has_deva)
        report.critical_issues.push_back("language_mismatch");
    else if ((expected_lang == "english" || expected_lang == "hinglish") && has_deva)
        report.critical_issues.push_back("language_mismatch");
    if (!history.empty() && GREETING_START_RE.match(answer))
        report.warnings.push_back("repeat_greeting");
}

std::string EvaluationEngine::redact_unsupported_personalization(
    const std::string& answer, const std::string& evidence,
    std::vector<std::string>& removed) const
{
    std::string original = answer;
    std::string ans = trim(answer);
    if (ans.empty() || trim(evidence).empty()) return original;
    std::string ev = to_lower(evidence);
    std::vector<std::string> kept;
    std::set<std::string> removed_set;
    for (const auto& sent : sentence_split(ans)) {
        std::vector<std::string> out_clauses;
        for (const auto& clause : clause_split(sent)) {
            std::string cl = trim(clause);
            if (cl.empty()) continue;
            if (ATTRIBUTION_RE.search(cl)) {
                std::vector<std::string> bad;
                for (const auto& tg : TOPIC_GROUPS)
                    if (tg.re->search(cl) && !tg.re->search(ev))
                        bad.push_back(tg.name);
                if (!bad.empty()) {
                    for (const auto& b : bad) removed_set.insert(b);
                    continue;
                }
            }
            out_clauses.push_back(cl);
        }
        if (!out_clauses.empty())
            kept.push_back(join(out_clauses, ", "));
    }
    if (removed_set.empty()) return original;
    removed.assign(removed_set.begin(), removed_set.end());
    return join(kept, " ");
}

}  // namespace pk
