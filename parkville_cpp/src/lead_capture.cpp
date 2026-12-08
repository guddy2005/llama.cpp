#include "lead_capture.h"

#include "leads.h"
#include "models.h"
#include "util.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <regex>
#include <set>
#include <sstream>

namespace pk {
namespace {

using nlohmann::json;

// ---- small helpers ----
std::string lower(std::string s) { return to_lower(s); }
std::string trim_ws(const std::string& s) { return trim(s); }

std::string json_str(const json& j, const char* key) {
    if (!j.is_object()) return "";
    auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return "";
    return it->get<std::string>();
}
bool json_bool(const json& j, const char* key) {
    if (!j.is_object()) return false;
    auto it = j.find(key);
    return it != j.end() && it->is_boolean() && it->get<bool>();
}

// ---- Devanagari digit normalization (U+0966-U+096F -> 0-9) ----
std::string dev_digits_to_ascii(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size();) {
        unsigned char c = (unsigned char)in[i];
        // UTF-8 lead byte E0, then A5, then A6-AF for Devanagari digits
        if (c == 0xE0 && i + 2 < in.size() &&
            (unsigned char)in[i + 1] == 0xA5 &&
            (unsigned char)in[i + 2] >= 0xA6 &&
            (unsigned char)in[i + 2] <= 0xAF) {
            out += char('0' + ((unsigned char)in[i + 2] - 0xA6));
            i += 3;
        } else {
            out += in[i++];
        }
    }
    return out;
}

// ---- date math (days-from-civil, Monday=0 weekday) ----
long days_from_civil(int y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097L + (long)doe - 719468L;
}
void civil_from_days(long z, int& y, unsigned& m, unsigned& d) {
    z += 719468;
    const long era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = (unsigned)(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = (int)yoe + (int)era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

LocalDate from_days(long days) {
    int y; unsigned m, d;
    civil_from_days(days, y, m, d);
    return LocalDate{y, (int)m, (int)d};
}
long to_days(const LocalDate& d) {
    return days_from_civil(d.year, (unsigned)d.month, (unsigned)d.day);
}

}  // namespace

// current date in Asia/Kolkata (UTC+05:30, no DST)
LocalDate today_ist() {
    auto now = std::chrono::system_clock::now();
    auto tp = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tp);
#else
    gmtime_r(&tp, &tm_utc);
#endif
    // add 5h30m
    long epoch = (long)tp + 5 * 3600 + 30 * 60;
    std::time_t t2 = (std::time_t)epoch;
    std::tm tm_ist{};
#ifdef _WIN32
    gmtime_s(&tm_ist, &t2);
#else
    gmtime_r(&t2, &tm_ist);
#endif
    LocalDate d{tm_ist.tm_year + 1900, tm_ist.tm_mon + 1, tm_ist.tm_mday};
    return d;
}


int LocalDate::weekday() const {
    // 1970-01-01 was Thursday (Python weekday=3)
    long days = to_days(*this);
    long wd = (days + 3) % 7;
    if (wd < 0) wd += 7;
    return (int)wd;
}

bool valid_date(int y, int m, int d) {
    if (m < 1 || m > 12 || d < 1 || d > 31) return false;
    static const int dim[] = {31,28,31,30,31,30,31,31,30,31,30,31};
    int maxd = dim[m - 1];
    if (m == 2 && ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0)) maxd = 29;
    return d <= maxd;
}

LocalDate add_days(const LocalDate& d, int n) { return from_days(to_days(d) + n); }

std::string iso_date(const LocalDate& d) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", d.year, d.month, d.day);
    return buf;
}

// ================= SiteVisitState =================

nlohmann::json SiteVisitState::to_dict() const {
    json j;
    j["visit_requested"] = visit_requested;
    j["preferred_visit_date"] = preferred_visit_date;
    j["preferred_visit_date_text"] = preferred_visit_date_text;
    j["preferred_visit_time"] = preferred_visit_time;
    j["preferred_time_period"] = preferred_time_period;
    j["customer_contact"] = customer_contact;
    j["missing_required_fields"] = missing_required_fields;
    j["request_status"] = request_status;
    j["confirmation_status"] = confirmation_status;
    j["slot_confirmed"] = slot_confirmed;
    return j;
}

SiteVisitState SiteVisitState::from_dict(const json& data) {
    SiteVisitState vs;
    if (!data.is_object()) return vs;
    auto get_s = [&](const char* k) -> std::string {
        auto it = data.find(k);
        return (it != data.end() && it->is_string()) ? it->get<std::string>() : "";
    };
    auto get_b = [&](const char* k, bool dflt) -> bool {
        auto it = data.find(k);
        return (it != data.end() && it->is_boolean()) ? it->get<bool>() : dflt;
    };
    vs.visit_requested = get_b("visit_requested", false);
    vs.preferred_visit_date = get_s("preferred_visit_date");
    vs.preferred_visit_date_text = get_s("preferred_visit_date_text");
    vs.preferred_visit_time = get_s("preferred_visit_time");
    vs.preferred_time_period = get_s("preferred_time_period");
    vs.customer_contact = get_s("customer_contact");
    auto it = data.find("missing_required_fields");
    if (it != data.end() && it->is_array())
        for (const auto& v : *it)
            if (v.is_string()) vs.missing_required_fields.push_back(v.get<std::string>());
    vs.request_status = get_s("request_status");
    if (vs.request_status.empty()) vs.request_status = "idle";
    vs.confirmation_status = get_s("confirmation_status");
    if (vs.confirmation_status.empty()) vs.confirmation_status = "unconfirmed";
    vs.slot_confirmed = get_b("slot_confirmed", false);
    return vs;
}

std::string mask_phone(const std::string& phone) {
    std::string digits;
    for (char c : phone)
        if (isdigit((unsigned char)c)) digits += c;
    if (digits.size() < 4) return "***";
    return digits.substr(0, 2) + std::string(digits.size() - 4, '*') +
           digits.substr(digits.size() - 2);
}

namespace {

// --- phone -------------------------------------------------------------
const Regex PHONE_LIKE_RE(
    "(^|[^0-9])\\+?[0-9][0-9\\s\\-()]{7,16}[0-9](?![0-9])");

// --- name ---------------------------------------------------------------
const std::vector<Regex> NAME_RES = {
    Regex("\\b(?:my name is|this is|i am|i'm|myself|call me"
          "|known as|please call me)\\s+"
          "([A-Za-z][A-Za-z' .-]{1,40})", true),
    Regex("\\b(?:mera naam|meri naam)\\s+"
          "([A-Za-z][A-Za-z' -]{1,30}?)\\s+"
          "(?:hai|hain|he|hun|hoon)\\b", true),
    Regex("\\b(?:main|mujhe)\\s+"
          "([A-Za-z][A-Za-z' -]{1,30}?)\\s+"
          "(?:hoon|hun|kehte\\s+(?:hain|hoon|hun|he)"
          "|kehti\\s+(?:hain|hoon|hun|he)"
          "|bolte\\s+(?:hain|hoon|hun|he)"
          "|bolti\\s+(?:hain|hoon|hun|he))\\b", true),
    Regex("\\b([A-Z][a-z]{2,}(?:\\s+[A-Z][a-z]{2,})?)\\s+"
          "(?:here|speaking|on call)\\b", false),
};

const std::set<std::string> NAME_STOP = {
    "interested", "interest", "looking", "planning", "thinking", "not",
    "just", "here", "fine", "okay", "ok", "good", "busy", "free",
    "available", "calling", "sure", "yes", "no", "maybe", "really",
    "very", "the", "a", "an", "and", "for", "with", "from", "that",
    "this", "your", "my", "our", "their", "want", "like", "love",
    "need", "have", "has", "had", "will", "would", "can", "could",
    "shall", "should", "may", "might", "must", "please", "thanks",
    "thank", "is", "are", "am", "on", "at", "to", "of", "in", "it",
    "me", "phone", "number", "mobile", "cell", "contact", "call",
    "visit", "site", "property", "flat", "apartment", "book",
    "schedule", "tomorrow", "today", "tonight", "morning",
    "afternoon", "evening", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "kal", "aaj",
    "parso", "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december",
    "nahi", "nahin", "nhi", "na", "hai", "hain", "he", "hun", "hoon",
    "chahiye", "chahta", "chahti", "chahte", "jaana", "jana", "jaane",
    "dekhna", "dekho", "karna", "karo", "karti", "karta", "karte",
    "batao", "bataiye", "batana", "bataun", "dena", "lena", "len",
    "price", "cost", "kitna", "kitne", "kitni", "location", "kahan",
    "kidhar", "school", "hospital", "clinic", "project", "booking",
    "payment", "details", "detail", "time", "din", "date", "samay",
    "plan", "plans", "family", "bachche", "bachcha", "investment",
    "invest", "buy", "purchase", "deal", "offer", "offers",
    "you", "yours", "ye", "yeh", "aap", "aapka", "aapki", "aapke",
    "aapse", "hum", "humne", "humko", "hume", "inhe", "unhe", "isko",
    "usko", "isse", "usse", "isliye", "kyunki", "kyun", "anytime",
    "prices", "costs", "rates", "charges", "figures", "numbers",
    "digits", "amounts", "valuations",
    "yet", "still", "also", "too", "either", "neither", "perhaps",
    "probably", "definitely", "certainly", "obviously", "clearly",
    "simply", "even", "ever", "never", "always", "often", "sometimes",
    "usually", "rarely", "seldom", "hardly", "barely", "scarcely",
    "nearly", "almost", "quite", "rather", "fairly", "pretty",
    "enough", "indeed", "truly", "generally", "typically", "normally",
    "hopefully", "thankfully", "luckily", "unfortunately",
    "fortunately", "surprisingly", "apparently", "seemingly",
    "supposedly", "allegedly", "reportedly", "conceivably", "possibly",
    "different", "area", "areas", "locality", "localities",
    "neighborhood", "neighbourhood", "region", "regions", "city",
    "cities", "town", "towns", "place", "places", "side", "sides",
    "zone", "zones", "sector", "sectors", "district", "districts",
    "state", "states", "country", "countries", "world", "nearby",
    "around", "elsewhere", "anywhere", "everywhere", "somewhere",
    "when", "what", "where", "why", "how", "who", "which", "whose",
    "whom", "whatever", "whenever", "wherever", "however", "whether",
    "if", "unless", "until", "till", "since", "ago", "before",
    "after",
    "someday", "later", "soon", "shortly", "whenever", "whatever",
    "comparing", "compare", "comparison", "exploring", "explore",
    "checking", "check", "searching", "search", "considering",
    "consider", "thinking", "wondering", "deciding", "decide",
    "choosing", "choose", "selecting", "select", "finalizing",
    "finalise", "finalizing", "buying", "selling", "renting",
    "rental", "moving", "move", "shifting", "shift", "relocating",
    "relocate", "staying", "stay", "living", "live", "working",
    "work", "waiting", "visit", "visiting", "touring", "tour",
    "attending", "browse", "browsing", "shortlisting", "enquiring",
    "enquire", "inquiring", "inquire", "asking", "tell",
    "other", "others", "option", "options", "properties", "property",
    "homes", "home", "flats", "flat", "things", "stuff", "way",
    "part", "back", "again", "now", "currently", "presently",
    "actually", "basically", "literally", "seriously", "honestly",
    "anyway", "anyways", "somehow", "whatever", "whoever",
    "something", "anything", "everything", "nothing", "someone",
    "anyone", "everyone", "everybody", "somebody", "anybody",
    "purpose", "end", "self", "use", "using", "enduse",
    "liye", "liya", "liyeh", "ke", "ki", "ka", "ko", "se", "mein",
    "me", "par", "pe", "tak", "bhi", "hi", "na", "aur", "ya",
    "wala", "wali", "wale", "jaisa", "jaisi", "jaise", "waise",
    "waisa", "waisi", "apna", "apni", "apne", "humara", "hamara",
    "hamari", "humari", "mera", "meri", "mere", "tera", "teri",
    "unke", "uske", "uski", "unki", "raha", "rahi", "rahe", "rahega",
    "rahegi", "dekh", "dekhta", "dekhti", "dekhte", "lena", "samajh",
    "samjho", "samajhna", "samjhna", "ghar", "gharle", "gharpe",
    "baat", "baatein", "sakta", "sakti", "sakte", "chahiye",
    "kar", "karta", "karti", "karte", "ho", "hun", "hoon", "hain",
    "hai", "tha", "thi", "the", "karna", "karne", "karlo", "karo",
    "kijiye", "dena", "dete",
    "aana", "aane", "ana", "ene", "jana", "jane", "dekhna", "dekhne",
    "dekhni", "karna", "karne", "karni", "dena", "dene", "deni",
    "lena", "lene", "leni", "milna", "milne", "milni", "bataana",
    "bataane", "bataa",
    "pata", "pataana", "pataane", "rakha", "rakhi", "rakhe", "le", "li",
    "wana", "wane", "paana", "paane", "dijiye", "karni", "dekhne",
    "wala", "waale", "raha", "rahi",
    "bye", "goodbye", "wait", "hold", "care", "stop", "enough",
    "pardon", "repeat", "hang", "busy", "offline", "later",
    "idk", "idc", "dunno", "duno", "okie", "okey", "hmm", "huh",
    "uhh", "umm", "wow", "yo", "sup", "thx", "ty", "plz", "pls",
    "bro", "yaar", "gonna", "wanna", "gotta", "lemme", "kinda",
    "sorta", "maybe", "perhaps",
};

const Regex NAME_BLOCK_RE(
    "\\b(interested|interest|price|cost|kitna|kitne|kitni|location"
    "|kahan|kidhar|school|hospital|clinic|visit|dekhna|dekho|jaana"
    "|jana|karna|karo|chahiye|nahi|nahin|time|din|samay|booking"
    "|payment|details?|project|flat|apartment|plan|family|bachche"
    "|bachcha|invest\\w*|buy|purchase|deal|offer|offers|budget"
    "|size|bhk|room|balcony|amenit\\w*|hospital|doctor|metro"
    "|airport|corridor|construction|possession|rera"
    "|compare|compares|comparing|comparison|explore|explores"
    "|exploring|exploration|check|checks|checking|checked"
    "|search|searches|searching|searched|consider|considers"
    "|considering|considered|think|thinks|thinking|thought"
    "|wonder|wonders|wondering|wondered|decide|decides|deciding"
    "|decision|decided|choose|chooses|choosing|choice|chosen"
    "|select|selects|selecting|selection|finalize|finalizes"
    "|finalizing|finalise|finalises|finalising|buy|buys|buying"
    "|buyer|sell|sells|selling|seller|rent|rents|renting"
    "|rented|rental|move|moves|moving|moved|movement|shift"
    "|shifts|shifting|shifted|relocate|relocates|relocating"
    "|relocated|stay|stays|staying|stayed|live|lives|living"
    "|lived|work|works|working|worked|worker|wait|waits|waiting"
    "|waited|tour|tours|touring|toured|attend|attends|attending"
    "|attended|browse|browses|browsing|browsed|shortlist"
    "|shortlists|shortlisting|shortlisted|enquire|enquires"
    "|enquiring|enquired|inquire|inquires|inquiring|inquired"
    "|ask|asks|asking|asked|tell|tells|telling|option|options"
    "|propert(?:y|ies)|home|homes|flat|flats|thing|things|stuff"
    "|part|back|again|now|current|currently|present|presently"
    "|actual|actually|basic|basically|literal|literally|serious"
    "|seriously|honest|honestly|anyway|anyways|somehow|whatever"
    "|whoever|something|anything|everything|nothing|someone"
    "|anyone|everyone|everybody|somebody|anybody|purpose|self"
    "|using|enduse"
    "|liye|liya|liyeh|raha|rahi|rahe|rahega|rahegi|dekh|dekhta"
    "|dekhti|dekhte|samajh\\w*|samjh\\w*|sakta|sakti|sakte|liye\\b"
    "|wale|waali|waale|jaisa|jaisi|jaise|waise|waisa|waisi"
    "|apna|apni|apne|hamara|hamari|humara|humari|mera|meri"
    "|mere|tera|teri|unke|uske|uski|unki|ghar|gharle|gharpe"
    "|baat|baatein|karna|karne|karlo|karo|kijiye|dena|dete"
    "|liye)\\b", true);

const Regex NAME_TRAIL_RE(
    "\\s+(?:only|please|here|speaking|too|as well|ji|na|yaar)\\b.*$", true);
const Regex NAME_CUT_RE(
    "\\s+(?:from|in|at|near|of|for|on|to|and|but|so|because|as|if"
    "|when|where|which|who|whom|whose|than|then|also|just|really"
    "|very|too|into|onto|upon|with|without|within|about|around"
    "|between|among|through|during|before|after|since|until"
    "|while|though|although|however|therefore|moreover|furthermore"
    "|meanwhile|instead|otherwise|besides|except|including)\\b.*$", true);
const Regex NAME_BARE_RE(
    "^\\s*([A-Z][a-z]+(?:[ '\\-][A-Z][a-z]+){0,2})\\s*\\.?\\s*$", false);
const Regex NAME_BARE_ANY_RE(
    "^\\s*([A-Za-z]+(?:[ '\\-][A-Za-z]+){0,3})\\s*\\.?\\s*$", false);

// --- preferred date / time ----------------------------------------------
const std::map<std::string, int> WEEKDAY_MAP = {
    {"monday", 0}, {"mon", 0}, {"somwar", 0}, {"somvaar", 0},
    {"सोमवार", 0}, {"सोमवाड़", 0},
    {"tuesday", 1}, {"tue", 1}, {"tues", 1}, {"mangalwar", 1},
    {"mangalvaar", 1}, {"मंगलवार", 1}, {"मंगलवाड़", 1},
    {"wednesday", 2}, {"wed", 2}, {"budhwar", 2}, {"budhvaar", 2},
    {"बुधवार", 2}, {"बुधवाड़", 2},
    {"thursday", 3}, {"thu", 3}, {"thurs", 3}, {"guruwar", 3},
    {"guruvaar", 3}, {"गुरुवार", 3}, {"गुरूवार", 3},
    {"friday", 4}, {"fri", 4}, {"shukrawar", 4}, {"shukravaar", 4},
    {"शुक्रवार", 4}, {"शुक्रवाड़", 4},
    {"saturday", 5}, {"sat", 5}, {"shaniwar", 5}, {"shanivaar", 5},
    {"शनिवार", 5}, {"शनिवाड़", 5},
    {"sunday", 6}, {"sun", 6}, {"raviwar", 6}, {"ravivaar", 6},
    {"रविवार", 6}, {"रविवाड़", 6},
};

const std::map<std::string, int> MONTH_MAP = {
    {"jan", 1}, {"january", 1}, {"feb", 2}, {"february", 2},
    {"mar", 3}, {"march", 3}, {"apr", 4}, {"april", 4}, {"may", 5},
    {"jun", 6}, {"june", 6}, {"jul", 7}, {"july", 7}, {"aug", 8},
    {"august", 8}, {"sep", 9}, {"sept", 9}, {"september", 9},
    {"oct", 10}, {"october", 10}, {"nov", 11}, {"november", 11},
    {"dec", 12}, {"december", 12},
};

// weekday alternation, longest names first (Python sorted by len desc)
std::string weekday_alternation() {
    static std::string alt;
    static bool init = false;
    if (init) return alt;
    init = true;
    std::vector<std::pair<std::string, int>> kv(WEEKDAY_MAP.begin(),
                                                WEEKDAY_MAP.end());
    std::sort(kv.begin(), kv.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size())
                      return a.first.size() > b.first.size();
                  return a.first < b.first;
              });
    for (size_t i = 0; i < kv.size(); ++i) {
        if (i) alt += "|";
        alt += kv[i].first;
    }
    return alt;
}

std::string build_date_re() {
    static std::string pat;
    static bool init = false;
    if (init) return pat;
    init = true;
    const std::string MONTHS_LONG =
        "january|february|march|april|may|june|july|august|"
        "september|october|november|december|"
        "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec";
    pat =
        "\\b("
        "day after tomorrow|day after|parso|parson"
        "|tomorrow|kal|today|aaj"
        "|आज|कल|परसों"
        "|(?:this|next)\\s+(?:weekend|सप्ताहांत)"
        "|(?:weekend|सप्ताहांत)"
        "|(?:(?:on|this|next|agle|agla|is|aane\\s+wal[ae]"
        "|अगले|अगली|अगला|इस)\\s+)?(?:" +
        weekday_alternation() + ")"
        "|\\d{1,2}(?:st|nd|rd|th)?\\s+(?:" + MONTHS_LONG + ")\\b"
        "|(?:" + MONTHS_LONG + ")\\s+\\d{1,2}(?:st|nd|rd|th)?\\b"
        "|\\d{1,2}[/-]\\d{1,2}(?:[/-]\\d{2,4})?"
        ")(?!\\w)";
    return pat;
}

const std::string PERIOD_WORDS =
    "morning|afternoon|evening|night|shaam|sham|subah|subha|dopahar"
    "|raat|prabhat|शाम|सुबह|दोपहर|रात|प्रातः|प्रातह";

const std::map<std::string, std::string> PERIOD_CANON = {
    {"morning", "morning"}, {"subah", "morning"}, {"subha", "morning"},
    {"prabhat", "morning"}, {"सुबह", "morning"}, {"प्रातः", "morning"},
    {"प्रातह", "morning"},
    {"afternoon", "afternoon"}, {"dopahar", "afternoon"},
    {"दोपहर", "afternoon"},
    {"evening", "evening"}, {"shaam", "evening"}, {"sham", "evening"},
    {"शाम", "evening"},
    {"night", "night"}, {"raat", "night"}, {"रात", "night"},
};

struct TimePattern {
    Regex re;
    // group indices: hour, min, ampm, period (-1 = absent)
    int g_hour, g_min, g_ampm, g_period;
};

std::vector<TimePattern> time_patterns() {
    static std::vector<TimePattern> pats;
    static bool init = false;
    if (init) return pats;
    init = true;
    const std::string PW = PERIOD_WORDS;
    pats = {
        // period + hour + optional baje/ampm
        {Regex("\\b(" + PW + ")\\s+(?:at\\s+|around\\s+|karib\\s+)?"
               "([0-9]{1,2})(?::([0-9]{2}))?"
               "(?:\\s*(a\\.?m\\.?|p\\.?m\\.?)|\\s*(?:baje|बजे))?\\b", true),
         2, 3, 4, 1},
        // hour[:min] am/pm [+ period]
        {Regex("\\b([0-9]{1,2})(?::([0-9]{2}))?\\s*"
               "(a\\.?m\\.?|p\\.?m\\.?)(?:\\s+(" + PW + "))?\\b", true),
         1, 2, 3, 4},
        // hour[:min] baje/बजे [+ period]
        {Regex("\\b([0-9]{1,2})(?::([0-9]{2}))?\\s*(?:baje|बजे)"
               "(?:\\s+(" + PW + "))?\\b", true),
         1, 2, -1, 3},
        // hour[:min] o'clock [in the] [period]
        {Regex("\\b([0-9]{1,2})(?::([0-9]{2}))?\\s*(?:o'?clock|oclock)"
               "(?:\\s+(?:in\\s+the\\s+|in\\s+)?(" + PW + "))?\\b", true),
         1, 2, -1, 3},
        // hour[:min] in the period
        {Regex("\\b([0-9]{1,2})(?::([0-9]{2}))?\\s+in\\s+the\\s+"
               "(" + PW + ")\\b", true),
         1, 2, -1, 3},
        // around/at/karib/lagbhag hour[:min] [period]
        {Regex("\\b(?:around|at|karib|lagbhag)\\s+([0-9]{1,2})"
               "(?::([0-9]{2}))?(?:\\s+(" + PW + "))?\\b", true),
         1, 2, -1, 3},
        // bare period word, edges via lookarounds approximated
        {Regex("(^|[^A-Za-z0-9_])(" + PW + ")([^A-Za-z0-9_]|$)", true),
         -1, -1, -1, 2},
    };
    return pats;
}

// consent / refusal
const Regex CONSENT_NO_RE(
    "\\b(nahi chahiye|mat (?:karo|kijiye|batao|bolna|share|dena)"
    "|don'?t (?:want to |need to )?(?:share|give|tell|call|contact|reach)"
    "[^.?!]{0,30}(?:number|phone|details?)?"
    "|do not (?:share|give|call|contact|reach)[^.?!]{0,30}"
    "|no need to (?:call|contact|share)[^.?!]{0,20}"
    "|won'?t share|will not share|not sharing|prefer not to share"
    "|band karo|stop calling|nahi bolna)\\b", true);

const Regex CONSENT_YES_RE(
    "(^|[^A-Za-z0-9_])(yes|haan|han|ji|sure|okay|ok|bilkul|theek hai"
    "|chalega|chalo|confirm|confirmed|correct|sahi hai|thik hai"
    "|go ahead|please do"
    "|हाँ|हां|हाँजी|हांजी|जी हाँ|जी हां|ठीक है|सही है|पक्का|चलो"
    "|चलेंगे|बिल्कुल|आगे बढ़ाइए|आगे बढ़ाएं)([^A-Za-z0-9_]|$)", true);

const Regex SITE_VISIT_RE(
    "\\b(site visit|visit|tour|dekhna|dekhn(a|e)|ghoomna|ana|aana"
    "|come (?:over|visit)|drop (?:by|in)|physical)\\b", true);
const Regex CALLBACK_RE(
    "\\b(call ?back|callback|call me back|ring me|manager"
    "|sales (?:team|executive|person|manager)"
    "|talk to (?:someone|a person|manager|executive)"
    "|phone call|phone (?:par|pe)\\s*(?:baat|call)"
    "|call kar do|call kar dena)\\b", true);

const Regex PHONE_CANDIDATE_STRIP_RE(
    "(^|[^0-9])(\\+?[0-9][0-9\\s().\\-]{7,17}[0-9])(?![0-9])");

// slot confirmation
const Regex SLOT_CONFIRM_BLOCK_RE(
    "\\b(price|kitna|kitne|location|kahan|school|hospital|tell|what|how"
    "|batao|bataiye|detail|jankari|kyu|kyun)\\b", true);

// helpers
std::string strip_edges(const std::string& s) {
    static const std::string chars = " .,-";
    size_t a = s.find_first_not_of(chars);
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(chars);
    return s.substr(a, b - a + 1);
}

bool name_stop_word(const std::string& w) {
    std::string lw = to_lower(strip_edges(w));
    return NAME_STOP.count(lw) > 0;
}

std::string collapse_ws(const std::string& s) {
    std::istringstream iss(s);
    std::string w, out;
    bool first = true;
    while (iss >> w) {
        if (!first) out += ' ';
        out += w;
        first = false;
    }
    return out;
}

// Python re.sub with " " replacement for phone-candidate strip:
// preserves the leading non-digit char via group 1.
std::string strip_phone_candidates(const std::string& text) {
    static const std::regex re(PHONE_CANDIDATE_STRIP_RE.pattern,
                               std::regex::ECMAScript);
    std::string out;
    std::string::const_iterator it = text.cbegin();
    std::smatch m;
    while (std::regex_search(it, text.cend(), m, re)) {
        out.append(text.cbegin() + (it - text.cbegin()), m[0].first);
        // m[0] includes prefix char + candidate; rebuild: prefix + " "
        std::string whole = m.str();
        std::string cand = m.size() > 2 ? m[2].str() : "";
        if (!cand.empty()) {
            // replace whole match with prefix char + space
            out += whole.substr(0, whole.size() - cand.size());
            out += ' ';
        } else {
            out += whole;
        }
        it = m.suffix().first;
    }
    out.append(it, text.cend());
    return out;
}

// canonical time key for equality ('7pm' == '7:00 pm')
std::string time_key(const std::string& t) {
    std::string s = to_lower(trim_ws(t));
    static const std::regex re("^([0-9]{1,2})(?::([0-9]{2}))?\\s*([ap])\\.?m\\.?$",
                               std::regex::ECMAScript);
    std::smatch m;
    if (std::regex_match(s, m, re)) {
        int h = std::stoi(m[1].str()) % 12 + (m[3].str() == "p" ? 12 : 0);
        int min = m[2].matched ? std::stoi(m[2].str()) : 0;
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%d:%02d", h, min);
        return buf;
    }
    return s;
}

}  // namespace

// ================= resolve_relative_date =================

std::string resolve_relative_date(const std::string& expr,
                                  const LocalDate* now) {
    std::string raw = collapse_ws(to_lower(expr));
    if (raw.empty()) return "";
    LocalDate today = now ? *now : today_ist();

    auto in_set = [&](std::initializer_list<const char*> xs) {
        for (auto x : xs) if (raw == x) return true;
        return false;
    };
    if (in_set({"today", "aaj", "आज"})) return iso_date(today);
    if (in_set({"tomorrow", "kal", "कल"})) return iso_date(add_days(today, 1));
    if (in_set({"day after tomorrow", "day after", "parso", "parson",
                "परसों"}))
        return iso_date(add_days(today, 2));
    if (raw.find("weekend") != std::string::npos ||
        raw.find("सप्ताहांत") != std::string::npos) {
        int days_to_sat = (5 - today.weekday()) % 7;
        if (days_to_sat < 0) days_to_sat += 7;
        if (raw.find("next") != std::string::npos && days_to_sat == 0)
            days_to_sat = 7;
        return iso_date(add_days(today, days_to_sat));
    }

    // weekday match in _WEEKDAY_MAP insertion order
    // NOTE: std::map sorts keys; Python dict preserved insertion order.
    // Order only matters when multiple weekday names appear in one
    // phrase - rare; sorted order is a documented approximation.
    static const std::vector<std::pair<std::string, int>> WD_ORDER = [] {
        std::vector<std::pair<std::string, int>> v;
        // rebuild Python insertion order explicitly
        const char* seq[] = {
            "monday","mon","somwar","somvaar","सोमवार","सोमवाड़",
            "tuesday","tue","tues","mangalwar","mangalvaar","मंगलवार","मंगलवाड़",
            "wednesday","wed","budhwar","budhvaar","बुधवार","बुधवाड़",
            "thursday","thu","thurs","guruwar","guruvaar","गुरुवार","गुरूवार",
            "friday","fri","shukrawar","shukravaar","शुक्रवार","शुक्रवाड़",
            "saturday","sat","shaniwar","shanivaar","शनिवार","शनिवाड़",
            "sunday","sun","raviwar","ravivaar","रविवार","रविवाड़",
        };
        for (auto s : seq) {
            auto it = WEEKDAY_MAP.find(s);
            if (it != WEEKDAY_MAP.end())
                v.emplace_back(s, it->second);
        }
        return v;
    }();
    for (const auto& kv : WD_ORDER) {
        Regex wre("\\b" + kv.first + "\\b", false);
        if (!wre.search(raw)) continue;
        int days = (kv.second - today.weekday()) % 7;
        if (days < 0) days += 7;
        bool is_next = Regex(
            "\\b(next|agle|agla|aane|अगले|अगली|अगला)\\b", true).search(raw);
        if (days == 0 && is_next) days = 7;
        return iso_date(add_days(today, days));
    }

    // numeric DD/MM[/YYYY]
    {
        static const std::regex re(
            "^([0-9]{1,2})[/-]([0-9]{1,2})(?:[/-]([0-9]{2,4}))?$",
            std::regex::ECMAScript);
        std::smatch m;
        if (std::regex_match(raw, m, re)) {
            int day = std::stoi(m[1].str()), mon = std::stoi(m[2].str());
            std::string yr_s = m.size() > 3 && m[3].matched ? m[3].str() : "";
            int yr;
            if (yr_s.empty()) yr = today.year;
            else if (yr_s.size() == 2) yr = 2000 + std::stoi(yr_s);
            else yr = std::stoi(yr_s);
            if (!valid_date(yr, mon, day)) return "";
            LocalDate cand{yr, mon, day};
            if (yr_s.empty() && to_days(cand) < to_days(today))
                cand = LocalDate{yr + 1, mon, day};
            return iso_date(cand);
        }
    }
    // "5 march" / "march 5"
    {
        static const std::regex re1(
            "^([0-9]{1,2})(?:st|nd|rd|th)?\\s+([a-z]+)$",
            std::regex::ECMAScript | std::regex::icase);
        std::smatch m;
        if (std::regex_match(raw, m, re1)) {
            auto mit = MONTH_MAP.find(to_lower(m[2].str()));
            if (mit != MONTH_MAP.end()) {
                int day = std::stoi(m[1].str()), mon = mit->second;
                if (!valid_date(today.year, mon, day)) return "";
                LocalDate cand{today.year, mon, day};
                if (to_days(cand) < to_days(today))
                    cand = LocalDate{today.year + 1, mon, day};
                return iso_date(cand);
            }
        }
        static const std::regex re2(
            "^([a-z]+)\\s+([0-9]{1,2})(?:st|nd|rd|th)?$",
            std::regex::ECMAScript | std::regex::icase);
        if (std::regex_match(raw, m, re2)) {
            auto mit = MONTH_MAP.find(to_lower(m[1].str()));
            if (mit != MONTH_MAP.end()) {
                int mon = mit->second, day = std::stoi(m[2].str());
                if (!valid_date(today.year, mon, day)) return "";
                LocalDate cand{today.year, mon, day};
                if (to_days(cand) < to_days(today))
                    cand = LocalDate{today.year + 1, mon, day};
                return iso_date(cand);
            }
        }
    }
    return "";
}

// ================= parse_time_expression =================

nlohmann::json parse_time_expression(const std::string& text_in) {
    json none = json::object();
    std::string text = text_in;
    for (const auto& tp : time_patterns()) {
        std::smatch m;
        if (!tp.re.search(text, &m)) continue;
        // raw = collapsed lowercase of whole match
        std::string raw = collapse_ws(to_lower(m.str()));
        std::string period_raw;
        if (tp.g_period > 0 && tp.g_period < (int)m.size() && m[tp.g_period].matched)
            period_raw = to_lower(m[tp.g_period].str());
        std::string period;
        auto pit = PERIOD_CANON.find(period_raw);
        if (pit != PERIOD_CANON.end()) period = pit->second;

        std::string hour_s, min_s, ampm_raw;
        if (tp.g_hour > 0 && tp.g_hour < (int)m.size() && m[tp.g_hour].matched)
            hour_s = m[tp.g_hour].str();
        if (tp.g_min > 0 && tp.g_min < (int)m.size() && m[tp.g_min].matched)
            min_s = m[tp.g_min].str();
        if (tp.g_ampm > 0 && tp.g_ampm < (int)m.size() && m[tp.g_ampm].matched) {
            ampm_raw = to_lower(m[tp.g_ampm].str());
            ampm_raw.erase(std::remove(ampm_raw.begin(), ampm_raw.end(), '.'),
                           ampm_raw.end());
        }

        if (hour_s.empty()) {
            json r;
            r["time"] = period.empty() ? raw : period;
            r["period"] = period;
            r["raw"] = raw;
            return r;
        }
        int hour = std::stoi(hour_s);
        int minute = min_s.empty() ? 0 : std::stoi(min_s);
        if (minute > 59 || hour > 23 ||
            (!ampm_raw.empty() && (hour < 1 || hour > 12)))
            continue;

        if (ampm_raw.empty()) {
            if ((period == "evening" || period == "afternoon" ||
                 period == "night") && hour >= 1 && hour <= 11) {
                ampm_raw = "pm";
            } else if (period == "morning" && hour >= 1 && hour <= 11) {
                ampm_raw = "am";
            } else if (hour >= 1 && hour <= 7) {
                ampm_raw = "pm";
                if (period.empty()) period = "evening";
            } else if (hour >= 8 && hour <= 11) {
                ampm_raw = "am";
                if (period.empty()) period = "morning";
            } else if (hour == 12) {
                ampm_raw = "pm";
                if (period.empty()) period = "afternoon";
            }
        }
        if (period.empty() && !ampm_raw.empty()) {
            if (ampm_raw == "am") period = "morning";
            else if (hour == 12 || (hour >= 1 && hour <= 4)) period = "afternoon";
            else if (hour >= 5 && hour <= 8) period = "evening";
            else period = "night";
        }

        bool had_ampm = tp.g_ampm > 0 && m[tp.g_ampm].matched;
        std::string disp;
        if (had_ampm && raw.find("baje") == std::string::npos &&
            raw.find("बजे") == std::string::npos && period_raw.empty()) {
            if (min_s.empty()) {
                // compact: "10am"
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%d%s", hour,
                              ampm_raw.c_str());
                disp = buf;
            } else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%d:%02d%s", hour, minute,
                              ampm_raw.c_str());
                disp = buf;
            }
        } else {
            char buf[48];
            if (!min_s.empty())
                std::snprintf(buf, sizeof(buf), "%d:%02d", hour, minute);
            else
                std::snprintf(buf, sizeof(buf), "%d:00", hour);
            disp = buf;
            if (!ampm_raw.empty()) disp += " " + ampm_raw;
            if (ampm_raw.empty()) disp = raw;
        }
        json r;
        r["time"] = disp;
        r["period"] = period;
        r["raw"] = raw;
        return r;
    }
    return none;
}

// ================= extract_contact_details =================

nlohmann::json extract_contact_details(const std::string& text_in,
                                       const LocalDate* now) {
    json out = json::object();
    std::string text = dev_digits_to_ascii(text_in);

    std::string phone = normalize_phone(text);
    if (!phone.empty()) out["phone"] = phone;
    else if (PHONE_LIKE_RE.search(text) &&
             Regex("[0-9]{7,}", false).search(text))
        out["phone_invalid"] = true;

    std::string stripped = trim_ws(text);

    // bare capitalized name as entire message
    {
        std::smatch bm;
        if (NAME_BARE_RE.match(stripped, &bm)) {
            std::string cand = strip_edges(bm[1].str());
            // filter stop words
            std::istringstream iss(cand);
            std::string w, kept;
            bool first = true;
            while (iss >> w) {
                if (name_stop_word(w)) continue;
                if (!first) kept += ' ';
                kept += w;
                first = false;
            }
            cand = strip_edges(kept);
            if (cand.size() >= 2 && cand.size() <= 40 &&
                !NAME_BLOCK_RE.search(cand)) {
                out["name"] = cand;
                out["name_strong"] = true;
            }
        }
    }

    // bare lowercase/mixed-case name reply (weak)
    if (!out.contains("name")) {
        std::smatch bm;
        if (NAME_BARE_ANY_RE.match(stripped, &bm)) {
            std::string cand = strip_edges(bm[1].str());
            std::istringstream iss(cand);
            std::vector<std::string> words;
            std::string w;
            while (iss >> w) words.push_back(w);
            bool all_ok = !words.empty() && words.size() <= 3;
            for (auto& w : words)
                if (name_stop_word(w)) all_ok = false;
            if (all_ok && cand.size() >= 2 && cand.size() <= 40 &&
                !NAME_BLOCK_RE.search(cand)) {
                out["name"] = cand;
                bool has_upper = std::any_of(cand.begin(), cand.end(),
                    [](char c) { return std::isupper((unsigned char)c); });
                if (has_upper) out["name_strong"] = true;
            }
        }
    }

    // explicit self-introductions
    if (!out.contains("name")) {
        for (const auto& rx : NAME_RES) {
            std::smatch m;
            if (!rx.search(text, &m)) continue;
            std::string name;
            {
                static const std::regex trail(NAME_TRAIL_RE.pattern,
                                              std::regex::ECMAScript |
                                                  std::regex::icase);
                name = std::regex_replace(m[1].str(), trail, "");
            }
            {
                static const std::regex cut(NAME_CUT_RE.pattern,
                                            std::regex::ECMAScript |
                                                std::regex::icase);
                name = std::regex_replace(name, cut, "");
            }
            name = strip_edges(name);
            std::istringstream iss(name);
            std::string w, kept;
            bool first = true;
            while (iss >> w) {
                if (name_stop_word(w)) continue;
                if (!first) kept += ' ';
                kept += w;
                first = false;
            }
            name = strip_edges(kept);
            bool has_digit = std::any_of(name.begin(), name.end(),
                [](char c) { return std::isdigit((unsigned char)c); });
            if (name.size() >= 2 && name.size() <= 40 && !has_digit &&
                !NAME_BLOCK_RE.search(name)) {
                out["name"] = name;
                out["name_strong"] = true;
                break;
            }
        }
    }

    // date / time on phone-stripped text
    std::string text_for_dt = strip_phone_candidates(text);
    {
        static const std::regex dre(build_date_re(),
                                    std::regex::ECMAScript |
                                        std::regex::icase);
        std::smatch m;
        std::string::const_iterator it = text_for_dt.cbegin();
        while (std::regex_search(it, text_for_dt.cend(), m, dre)) {
            std::string date_text = collapse_ws(to_lower(m[1].str()));
            if (starts_with(date_text, "on "))
                date_text = trim_ws(date_text.substr(3));
            out["date"] = date_text;
            std::string resolved = resolve_relative_date(date_text, now);
            if (!resolved.empty()) out["date_iso"] = resolved;
            break;
        }
    }
    json tinfo = parse_time_expression(text_for_dt);
    if (!tinfo.empty()) {
        if (tinfo.contains("time")) out["time"] = tinfo["time"];
        if (tinfo.contains("period") && !json_str(tinfo, "period").empty())
            out["time_period"] = tinfo["period"];
    }

    if (CONSENT_NO_RE.search(text)) out["consent"] = "no";
    else if (CONSENT_YES_RE.search(text)) out["consent"] = "yes";

    if (SITE_VISIT_RE.search(text)) out["lead_type"] = "site_visit";
    else if (CALLBACK_RE.search(text)) out["lead_type"] = "sales_manager_call";

    return out;
}

// ================= confirmations =================

bool is_confirmation(const std::string& text) {
    return CONSENT_YES_RE.search(text);
}

bool is_slot_confirmation(const std::string& text) {
    std::string t = trim_ws(text);
    if (t.empty()) return false;
    std::istringstream iss(t);
    std::string w;
    int n = 0;
    while (iss >> w) n++;
    if (n > 4) return false;
    if (SLOT_CONFIRM_BLOCK_RE.search(t)) return false;
    return is_confirmation(t);
}

bool is_slot_correction_no(const std::string& text) {
    std::string lowered = to_lower(text);
    std::vector<std::string> toks;
    {
        static const std::regex tre("[a-z']+", std::regex::ECMAScript);
        for (std::sregex_iterator it(std::cbegin(lowered), std::cend(lowered), tre),
                                  end; it != end; ++it)
            toks.push_back(it->str());
    }
    std::vector<std::string> dev;
    {
        // Devanagari runs: bytes E0 A4 xx - E0 A5 xx roughly; match UTF-8
        // sequences starting with E0
        static const std::regex dre("(?:\xE0[\xA4-\xA5][\x80-\xBF])+",
                                    std::regex::ECMAScript);
        for (std::sregex_iterator it(std::cbegin(text), std::cend(text), dre), end;
             it != end; ++it)
            dev.push_back(it->str());
    }
    if (toks.empty() && dev.empty()) return false;
    if (!dev.empty()) {
        static const std::set<std::string> no_dev = {
            "नहीं", "नही", "ना", "मत", "गलत", "नहीं जी", "ग़लत"};
        for (const auto& d : dev)
            if (!no_dev.count(d)) return false;
        return true;
    }
    static const std::set<std::string> no_words = {
        "no", "nope", "nah", "nahi", "nahin", "nhi", "incorrect",
        "wrong", "galat", "nahiye"};
    for (const auto& t : toks)
        if (!no_words.count(t)) return false;
    return true;
}

// ================= missing_lead_fields =================

std::vector<std::string> missing_lead_fields(const SessionState& state) {
    std::vector<std::string> missing;
    SiteVisitState vs = SiteVisitState::from_dict(state.entities);
    bool has_date = !vs.preferred_visit_date_text.empty() ||
                    state.entities.contains("lead_date");
    bool has_time = !vs.preferred_visit_time.empty() ||
                    state.entities.contains("lead_time");

    if (!has_date && !has_time) missing.push_back("preferred day and time");
    else if (!has_date) missing.push_back("preferred day");
    else if (!has_time) missing.push_back("preferred time");
    if (!state.entities.contains("lead_phone") ||
        state.entities["lead_phone"].get<std::string>().empty())
        missing.push_back("phone");
    if ((!state.entities.contains("lead_name") ||
         state.entities["lead_name"].get<std::string>().empty()) &&
        state.entities.contains("lead_type") &&
        state.entities["lead_type"].get<std::string>() == "sales_manager_call")
        missing.push_back("name");
    return missing;
}

// ================= sync_visit_state =================

SiteVisitState sync_visit_state(SessionState& state,
                                const json& details_in,
                                std::optional<bool> visit_requested,
                                const LocalDate* now) {
    json& ents = state.entities;
    json details = details_in.is_object() ? details_in : json::object();
    SiteVisitState vs = SiteVisitState::from_dict(ents.value("visit_state", json()));
    if (visit_requested.has_value())
        vs.visit_requested = vs.visit_requested || visit_requested.value();

    auto dj = [&](const char* k) -> std::string { return json_str(details, k); };

    if (details.contains("date") && details["date"].is_string() &&
        !details["date"].get<std::string>().empty()) {
        vs.preferred_visit_date_text = details["date"].get<std::string>();
        ents["lead_date"] = details["date"];
        std::string resolved;
        auto dit = details.find("date_iso");
        if (dit != details.end() && dit->is_string())
            resolved = dit->get<std::string>();
        if (resolved.empty())
            resolved = resolve_relative_date(vs.preferred_visit_date_text, now);
        if (!resolved.empty()) {
            vs.preferred_visit_date = resolved;
            ents["lead_date_iso"] = resolved;
        }
    }
    if (details.contains("time") && details["time"].is_string() &&
        !details["time"].get<std::string>().empty() &&
        time_key(details["time"].get<std::string>()) !=
            time_key(vs.preferred_visit_time)) {
        vs.preferred_visit_time = details["time"].get<std::string>();
        ents["lead_time"] = details["time"];
    }
    if (details.contains("time_period") &&
        details["time_period"].is_string() &&
        !details["time_period"].get<std::string>().empty())
        vs.preferred_time_period = details["time_period"].get<std::string>();
    if (details.contains("phone") && details["phone"].is_string() &&
        !details["phone"].get<std::string>().empty())
        vs.customer_contact = details["phone"].get<std::string>();

    if (vs.customer_contact.empty() && ents.contains("lead_phone") &&
        ents["lead_phone"].is_string())
        vs.customer_contact = ents["lead_phone"].get<std::string>();
    if (vs.preferred_visit_date_text.empty() && ents.contains("lead_date") &&
        ents["lead_date"].is_string()) {
        vs.preferred_visit_date_text = ents["lead_date"].get<std::string>();
        if (vs.preferred_visit_date.empty())
            vs.preferred_visit_date = resolve_relative_date(
                vs.preferred_visit_date_text, now);
    }
    if (vs.preferred_visit_time.empty() && ents.contains("lead_time") &&
        ents["lead_time"].is_string())
        vs.preferred_visit_time = ents["lead_time"].get<std::string>();

    if (!vs.preferred_visit_date_text.empty() ||
        !vs.preferred_visit_time.empty()) {
        std::string slot;
        if (!vs.preferred_visit_date_text.empty()) {
            slot += vs.preferred_visit_date_text;
            if (!vs.preferred_visit_time.empty()) slot += ' ';
        }
        slot += vs.preferred_visit_time;
        if (!slot.empty()) ents["visit_when"] = slot;
    }

    vs.missing_required_fields = missing_lead_fields(state);
    if (vs.visit_requested) {
        if (vs.confirmation_status == "pending_confirmation" ||
            vs.confirmation_status == "confirmed" ||
            vs.confirmation_status == "rejected") {
            // keep status
        } else if (vs.missing_required_fields.empty()) {
            vs.request_status = "visit_request_ready";
        } else {
            vs.request_status = "collecting";
        }
    }
    ents["visit_state"] = vs.to_dict();
    return vs;
}

}  // namespace pk
