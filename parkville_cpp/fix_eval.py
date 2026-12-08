import io
src = open('evaluation.cpp', encoding='utf-8').read()
start = src.index('// --- evaluation regexes ---')
end = src.index('// split on sentence-ending punctuation')
block = '''// --- evaluation regexes ---
const Regex PROMISE_RE(
    R"PK((guarantee\\w*|assured|sure.?shot|risk.?free)\\W+(\\w+\\W+){0,3})PK"
    R"PK((return|appreciation|profit|yield|growth|rental))PK"
    R"PK(|(return|appreciation|profit|yield|growth|rental)s?\\W+(is|are|will be)?\\W*)PK"
    R"PK((guarantee\\w*|assured|sure.?shot|risk.?free))PK"
    R"PK(|\\b(assured|guaranteed|sure)\\s+(rental|yield|returns?|appreciation|growth)\\b)PK"
    R"PK(|\\bwill (definitely|surely|certainly)\\s+(appreciate|grow|double|increase|yield)\\b)PK"
    R"PK(|\\b\\d+(\\.\\d+)?\\s*%\\s*(returns?|yield|roi|appreciation|rental)\\b)PK", true);

const Regex UNCERTAINTY_RE(
    R"PK(\\bi\\s+(?:don't|do not|cant|can't|cannot|couldn't|could not|)PK"
    R"PK(am not able to|was unable to|am unable to)\\b)PK"
    R"PK([^.?!]{0,50}\\b(?:detail|details|information|info|figure|figures|)PK"
    R"PK(number|numbers|price|exact|specifics?|data|answer)\\b)PK"
    R"PK(|\\bi'?m not (?:sure|certain|clear|able to confirm|able to say)\\b)PK"
    R"PK(|\\bi am not (?:sure|certain)\\b)PK"
    R"PK(|\\bnot sure (?:about|of|what|how|whether)\\b)PK"
    R"PK(|\\bi (?:can|could|will) only confirm\\b)PK"
    R"PK(|\\bonly\\s+the\\s+team\\s+can\\s+confirm\\b)PK"
    R"PK(|\\b(?:ask|check with|confirm with|verify with)\\s+the\\s+team\\b)PK"
    R"PK(|\\bwould you like me to (?:continue with this aspect|ask the team)\\b)PK"
    R"PK(|\\bi don'?t have (?:the |that |exact |specific |confirmed |verified )*)PK"
    R"PK((?:detail|details|information|figure|answer|price|number)\\b)PK"
    R"PK(|\\bmy team (?:will|'ll) confirm\\b[^.?!]{0,30}\\b(?:exact|specific|detail)\\b)PK"
    R"PK(|मुझे (?:यह|उस|पक्का) (?:पता नहीं|यकीन नहीं|sure नहीं))PK", true);

const Regex VISIT_CTA_RE(
    R"PK(\\b(?:site visit|site tour|visit (?:the |our )?(?:site|project|property|township|flat)PK"
    R"PK(|come (?:over|see|visit)|tour)\\b)PK", true);

const Regex VISIT_CTA_Q_RE(
    R"PK(\\b(?:site visit|site tour|visit|tour|come over)\\b[^.?!]{0,80}?\\?)PK"
    R"PK(|\\b(?:would|shall|can|could|may|open to|interested in|like to|)PK"
    R"PK(wanna|want to|planning to|thinking of|keen on|happy to)\\b)PK"
    R"PK([^.?!]{0,80}\\b(?:site visit|site tour|visit|tour|come over)\\b)PK", true);

const Regex PRESSURE_RE(
    R"PK(\\b(?:are you sure|don'?t you want|you should (?:really )?(?:visit|consider|think)PK"
    R"PK(|you must (?:visit|see|consider)|final chance|last opportunity)PK"
    R"PK(|why not (?:visit|see|come))\\b)PK", true);

const Regex URGENCY_RE(
    R"PK(\\b(limited[- ]time|offer ends|ends (today|tonight|soon)|act now)PK"
    R"PK(|last chance|hurry|selling (fast|out)|only\\s+\\w+\\s+(left|remaining)PK"
    R"PK(|few units? left|don't miss|once it'?s gone|diwali offer)PK"
    R"PK(|festival offer|pre[- ]launch (price|offer))\\b)PK", true);

const Regex OFFER_RE(
    R"PK(\\b\\d+\\s*%\\s*(off|discount)|\\bflat\\s+\\d+\\s*%|discount\\w*\\s+(of|on|available|offer)PK"
    R"PK(|free\\s+(parking|upgradation|unit|gift|festival|registration)PK"
    R"PK(|cashback|waive[ds]?\\b|no cost emi|zero down ?payment))PK", true);

const Regex AVAILABILITY_RE(
    R"PK(\\b(ready to move|take immediate possession|possession (is|in|by)PK"
    R"PK(|handover (is|in|by)|available (immediately|now|today)PK"
    R"PK(|booking (is )?open|register now)PK"
    R"PK(|same[- ]day\\b[^.?!]{0,25}\\b(visit|slot|booking|appointment|registration)PK"
    R"PK(|(visit|slot|booking|appointment)[^.?!]{0,20}\\bsame[- ]day)PK"
    R"PK(|(visit|slot|appointment) (is )?available (today|immediately|right away)PK"
    R"PK(|instant (visit|slot|booking)))\\b)PK", true);

const Regex DISTANCE_CLAIM_RE(
    R"PK(\\b(walking distance|walking distance to)PK"
    R"PK(|\\d+\\s*(?:km|kilometres?|kilometers?|miles?|minutes?|mins?|hrs?|hours?)PK"
    R"PK(\\s+(?:away|from|drive|drive away|commute|ride)PK"
    R"PK(|minutes? (away|drive)|short (drive|distance|commute)PK"
    R"PK(|nearby (school|hospital|metro|station|highway|it park|office)PK"
    R"PK(|next to (the )?(metro|station|highway|bus stand|railway)))\\b)PK", true);

const Regex FACILITY_OVERCLAIM_RE(
    R"PK(\\b(fully equipped|accredited|iso[- ]certified|international)PK"
    R"PK([- ]standard (school|hospital|campus)))\\b)PK", true);

const Regex BOOKING_CLAIM_RE(
    R"PK(\\b(slot (is |has been )?(blocked|booked|reserved|confirmed)PK"
    R"PK(|visit (is |has been )?(scheduled|booked|confirmed)PK"
    R"PK(|booking (is |has been )?(confirmed|done|completed)PK"
    R"PK(|manager (is |has been )?(informed|notified|alerted)PK"
    R"PK(|team (is |has been )?(informed|notified)PK"
    R"PK(|callback (is |has been )?(scheduled|booked|confirmed)PK"
    R"PK(|we will (call|contact) you (back )?(shortly|soon|tomorrow)))\\b)PK", true);

const Regex SUPERLATIVE_RE(
    R"PK(\\b(the\\s+)?(best|finest|first|only|largest|biggest|most advanced)PK"
    R"PK(|number one|no\\.?\\s*1|unbeatable|unmatched|world[- ]class)PK"
    R"PK(|state[- ]of[- ]the[- ]art))\\b)PK", true);

const Regex GREETING_START_RE(
    R"PK(^\\s*(hi+|hello+|hey+|namaste|namaskar|good\\s+(morning|afternoon)PK"
    R"PK(|evening)|welcome)\\b)PK", true);

const int MAX_LEN = 800;

const Regex SENTENCE_END_RE(R"PK([.!?।…]+[\\"'”’)\\]}»]*\\s*$)PK");
const Regex DANGLING_END_RE(
    R"PK((?:\\b(?:and|or|but|so|because|while|although|though|if|when|)PK"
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
    R"PK(\\s*[,.;:—–\\-]*\\s*$)PK"
    R"PK(|(?:\\b(?:a|an|the)\\s+[\\w-]+\\s*[,.;:—–\\-]*\\s*)$)PK"
    R"PK(|[\\w-]+-\\s*$|[,;:—–\\-]\\s*$|[\\"'(\\[{“‘]\\s*$))PK", true);

const Regex ATTRIBUTION_RE(
    R"PK(\\b(?:your|yours|you'?re|you are|you'?ve|you have|you mentioned|)PK"
    R"PK(you said|you told|you seem|you'?d|since you|you want|you need|)PK"
    R"PK(you prefer|you'?re looking|you are looking|you asked|you were asking))PK"
    R"PK(\\b)PK", true);

struct TopicGroup {
    const char* name;
    const Regex* re;
};

const std::vector<TopicGroup> TOPIC_GROUPS = {
    {"budget", new Regex(
        R"PK(\\b(budget|price|priced|pricing|cost|costly|lakh|afford\\w*|)PK"
        R"PK(expensive|kitna|kitne|kitni|dama|keemat|paisa|mehnga|mahanga|)PK"
        R"PK(how much|sasta)\\b)PK", true)},
    {"family", new Regex(
        R"PK(\\b(famil\\w*|bachch\\w*|bacch\\w*|kids?|children|ghar)\\b)PK", true)},
    {"investment", new Regex(
        R"PK(\\b(invest\\w*|roi|rental|yield|appreciat\\w*|nivesh\\w*)\\b)PK", true)},
    {"location", new Regex(
        R"PK(\\b(location|area|kahan|kidhar|pata|address|connectivity|metro|)PK"
        R"PK(airport|corridor|commut\\w*|distance|reach)\\b)PK", true)},
    {"education", new Regex(
        R"PK(\\b(school\\w*|college\\w*|education|curriculum|cbse|orchids|)PK"
        R"PK(thriveni)\\b)PK", true)},
    {"healthcare", new Regex(
        R"PK(\\b(hospital\\w*|clinic\\w*|doctor\\w*|medical|healthcare|parvathy)PK"
        R"PK(\\b))PK", true)},
    {"amenities", new Regex(
        R"PK(\\b(amenit\\w*|facilit\\w*|gym\\w*|pool|swim\\w*|club\\w*|sports?\\w*|)PK"
        R"PK(garden\\w*|play area|golf|games?\\b)\\b)PK", true)},
    {"configuration", new Regex(
        R"PK(\\b(bhk|bed ?rooms?|size|sq\\.?\\s?ft|sqft|carpet|layout|balcony|)PK"
        R"PK(balconies|smartfit|smart fit|vastu|minmax)\\b)PK", true)},
    {"timeline", new Regex(
        R"PK(\\b(timeline|possession|asap|urgent|jaldi|deadline|move in)\\b)PK", true)},
    {"visit", new Regex(
        R"PK(\\b(visit\\w*|tour\\w*|appointment|slot)\\b)PK", true)},
};

'''
src = src[:start] + block + src[end:]
src = src.replace('trim_ws(', 'trim(')
open('evaluation.cpp', 'w', encoding='utf-8').write(src)
print('done')
