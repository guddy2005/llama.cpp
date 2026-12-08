#include "perception.h"

#include "llama_client.h"   // GREETING_RE etc. are in llama_client.cpp anon ns
#include "memory_engine.h"
#include "models.h"
#include "util.h"

#include <regex>
#include <set>
#include <sstream>

namespace pk {
namespace {

// Ordered follow-up patterns; first match wins.
struct FollowupPattern { const char* kind; const char* pattern; };
const FollowupPattern FOLLOWUP_RES[] = {
    {"new_query",
     "\\b(another|one more|next|ek aur|aur ek|ek aur saal)\\s+"
     "(query|question|sawal|doubt|baat|cheez)\\b"
     "|\\b(mujhe|i have|i've got|i got)\\s+(another|one more|next)\\b"
     "|\\b(aur|ek)\\s+(query|question|sawal)\\s+(hai|hain|bhi)\\b"},
    {"clarify",
     "^\\s*(?:how so|why|why so|kaise|kyun|kyu|kya matlab|"
     "what do you mean|meaning|explain)\\s*[?!.]*$"},
    {"next_step",
     "\\b(so now|now what|what now|what'?s next|what is next"
     "|what happens next|what do you want|what you want"
     "|what would you like|what'?s the (?:next|plan)"
     "|aage kya|next step)\\b"},
    {"continue_cue",
     "^\\s*(?:ok|okay|yeah|yes|yep|haan|han|ji|right|acha|accha|alright)?"
     "[\\s,]*(?:so|toh|and|then|phir)\\b[\\s.,!?]*$"},
    {"resume",
     "^\\s*(continue|aage|aage batao|aage badho|go on|woh|wohi|wo wala"
     "|pehle|resume|continue karo|wahi|pichla|last wala|jo bola tha)"
     "[\\s!.?]*$"},
    {"unique",
     "\\b(unique|khaas|special|kya special|kya unique|distinct|different"
     "|uspe|usp|stand ?out|best (part|thing|feature)|best part)\\b"},
    {"advantages",
     "\\b(why (should|to) (i|we|one) (buy|choose|invest|pick|go for|consider)"
     "|kyu (khareed|len)|advantage\\w*|benefit\\w*|plus point"
     "|faida|kya mil(?:ta|ega)|kya fayda)\\b"},
    {"evaluate",
     "\\b(is (it|this|parkville|the (project|flat|apartment|society))"
     " (good|worth|nice|great|the best|best)|worth (it|buying|the"
     " (money|price|it))|should i (buy|invest|go for|choose)"
     "|good (choice|option)|suitable for me|best for me)\\b"},
    {"continue",
     "\\b(what else|anything else|what more|and more|aur kya|aur batao"
     "|kya aur|baaki|baki|more about|tell me more|go on|continue"
     "|aage|next|aage batao|aur detail|aur jankari|aur information"
     "|already (told|said|shared|mentioned)|dobara|fir se)\\b"},
};

const Regex POSITIVE_RE(
    "\\b(good|great|nice|best|awesome|impressive|love|like|interested"
    "|excited|perfect|wonderful|accha|achha|badhiya|best hai"
    "|kaafi accha|shandaar|solid)\\b", true);
const Regex NEGATIVE_RE(
    "\\b(bad|terrible|worst|hate|awful|pathetic|mehnga|mahanga|expensive"
    "|costly|problem|issue|worried|scam|fraud|nahi pasand)\\b", true);
const Regex BYE_RE(
    "\\b(?:bye+|good\\s?bye|alvida|alwida|tata|phir\\s+milenge"
    "|अलविदा|फिर मिलेंगे)\\b", true);
const Regex FAREWELL_RE(
    "\\b(that'?s all|that is all|nothing else|i'?m done|im done"
    "|we'?re done|were done|call it a day|talk later"
    "|talk to you later|speak (?:to you )?later|see you"
    "|bas it|itna hi|chalta hai|chalte hain|phir milte"
    "|baad mein baat|good ?night|have a (?:good|great|nice) day)\\b",
    true);

const Regex GREETING_RE_LOCAL(
    "^\\s*(hi+|hello+|hey+|namaste|namaskar|pranam|good\\s+(morning|afternoon|evening)"
    "|good\\s*day|shubh\\s+(prabhat|din|sandhya|ratri))[\\s!.,?]*$", true);
const Regex THANKS_RE_LOCAL(
    "^\\s*(thanks|thank\\s*you|thx|ty|bye+|goodbye|alvida|alwida"
    "|dhanyavad|dhanyawad|shukriya|shukriyaa|abhi\\s+ke\\s+liye\\s+itna"
    "|itna\\s+hi)[\\s!.,?]*$", true);

const Regex ENGLISH_FUNC_RE(
    "\\b(the|is|are|was|were|my|your|our|their|his|her|its|me|you|"
    "we|they|he|she|i|what|when|where|which|who|whom|whose|why|"
    "how|this|that|these|those|there|here|and|but|or|so|if|then|"
    "than|because|about|into|over|after|before|between|through|"
    "during|without|within|along|among|price|cost|visit|booking|"
    "appointment|please|thanks|thank|sorry|hello|hi|yes|yeah|"
    "no|not|want|need|like|would|could|should|will|shall|can|"
    "may|might|must|do|does|did|have|has|had|tell|say|said|"
    "know|think|feel|see|look|come|go|get|make|take|give|"
    "really|very|just|also|too|much|many|more|most|some|any|"
    "all|each|other|another|such|only|own|same|now|still|even|"
    "back|well|good|great|nice|fine|okay|sure|right|correct)\\b",
    true);
const Regex LANG_REQUEST_RE(
    "\\b(?:hindi|हिंदी|हिन्दी|hindustani|हिंदुस्तानी)"
    "(?:\\s+(?:mein|me|language|bol|batao|chahiye|prefer))*\\b"
    "|\\b(?:english|angrezi|अंग्रेजी|अंग्रेज़ी)"
    "(?:\\s+(?:mein|me|language|bol|batao|chahiye|prefer|please))*\\b"
    "|\\bhinglish\\b", true);

// Roman-script Hinglish markers (mirrors _HINGLISH_RE in client.py)
const Regex HINGLISH_RE_LOCAL(
    "\\b(kahan|kidhar|kya|kaise|kyun|kab|kitna|kitni|kitne|batao"
    "|bataiye|bata|hai|hain|nahi|nahin|mein|mai|ka|ki|ke|aur|iska"
    "|iski|uska|uski|mujhe|chahiye|accha|achha|theek|bhai|ji|sahi"
    "|galat|bahut|zyada|kam|thoda|itna|utna|kaunsa|kaunsi|konsa"
    "|konsi|suno|dekho|wala|wali|raha|rahi|gaya|gayi|dena|lena)\\b",
    true);
const Regex DEVANAGARI_RE_LOCAL("[ऀ-ॿ]");

int count_words(const std::string& s) {
    std::istringstream iss(s);
    std::string w;
    int n = 0;
    while (iss >> w) n++;
    return n;
}

}  // namespace

Perception PerceptionEngine::perceive(const std::string& message,
                                      const SessionState& state) {
    Perception p;
    p.text = trim(message);
    p.has_history = !state.history.empty();
    if (p.text.empty()) return p;

    p.language = resolve_language(p.text, &state);
    p.entities = extract_entities(p.text);
    p.signal = sales_.detect_signal(p.text);
    p.question_intents = sales_.detect_question_intents(p.text);
    if (!p.question_intents.empty()) p.question_intent = p.question_intents[0];
    p.small_talk = small_talk(p.text);
    p.followup_kind = followup_kind(p.text);
    p.is_followup = !p.followup_kind.empty() ||
        (!state.last_topic.empty() && MemoryEngine::is_anaphoric(p.text));
    p.sentiment = sentiment(p.text, p.signal.get());
    p.confidence = (!p.question_intent.empty() || p.signal) ? 0.9 : 0.6;
    return p;
}

std::string PerceptionEngine::small_talk(const std::string& text) {
    if (GREETING_RE_LOCAL.search(text)) return "greeting";
    if (THANKS_RE_LOCAL.search(text))
        return BYE_RE.search(text) ? "goodbye" : "thanks";
    if (FAREWELL_RE.search(text) || BYE_RE.search(text)) return "goodbye";
    return "";
}

std::string PerceptionEngine::followup_kind(const std::string& text) {
    for (const auto& fp : FOLLOWUP_RES)
        if (Regex(fp.pattern, true).search(text)) return fp.kind;
    return "";
}

std::string PerceptionEngine::sentiment(const std::string& text,
                                        const SalesSignal* signal) {
    if (signal) {
        static const std::set<std::string> neg = {
            "not_interested", "busy", "price_objection", "hesitation",
            "location_objection", "value_objection", "comparing",
            "trust_objection", "investment_objection"};
        if (neg.count(signal->name)) return "negative";
    }
    if (NEGATIVE_RE.search(text)) return "negative";
    if (POSITIVE_RE.search(text)) return "positive";
    return "neutral";
}

std::string PerceptionEngine::resolve_language(const std::string& text,
                                               const SessionState* state) {
    std::string stored;
    if (state)
        stored = entities_get_str(state->entities, "reply_lang");

    std::smatch m;
    if (LANG_REQUEST_RE.search(text, &m)) {
        std::string seg = to_lower(m.str());
        if (contains(seg, "हिंदी") || contains(seg, "हिन्दी") ||
            contains(seg, "hindustani") || contains(seg, "हिंदुस्तानी") ||
            Regex("\\bhindi\\b").search(seg))
            return "hindi";
        if (contains(seg, "hinglish")) return "hinglish";
        return "english";
    }
    // detect_language equivalent
    std::string detected;
    if (DEVANAGARI_RE_LOCAL.search(text)) detected = "hindi";
    else if (HINGLISH_RE_LOCAL.search(text)) detected = "hinglish";
    else detected = "english";

    if (detected == "hindi") return "hindi";
    int words = count_words(text);
    if (detected == "hinglish") {
        // count marker occurrences
        int markers = 0;
        std::string::const_iterator it = text.cbegin();
        static const std::regex hming(HINGLISH_RE_LOCAL.pattern,
                                      std::regex::ECMAScript |
                                          std::regex::icase);
        std::smatch mm;
        while (std::regex_search(it, text.cend(), mm, hming)) {
            markers++;
            it = mm.suffix().first;
        }
        if (markers >= 2 || words >= 3 || stored.empty()) return "hinglish";
        return stored;
    }
    // english-detected
    if (stored.empty()) return "english";
    int func = 0;
    {
        std::string::const_iterator it = text.cbegin();
        static const std::regex freg(ENGLISH_FUNC_RE.pattern,
                                     std::regex::ECMAScript |
                                         std::regex::icase);
        std::smatch mm;
        while (std::regex_search(it, text.cend(), mm, freg)) {
            func++;
            it = mm.suffix().first;
        }
    }
    if (words >= 4 && func >= 2) return "english";
    return stored;
}

}  // namespace pk
