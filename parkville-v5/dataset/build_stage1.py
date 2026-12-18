"""Stage 1: General Language Foundation dataset builder.

Generates trilingual (en / hi-dev / hi-ro) general-conversation rows.
NO Parkville, real-estate or sales content. Every answer is hand-authored
or slot-varied from hand-authored templates - nothing is machine translated
at runtime.

Outputs:
  data/stage1/train.jsonl
  data/stage1/validation.jsonl
  data/stage1/test.jsonl
  reports/stage1_dataset_quality.md
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "dataset"))
from validator import count_questions  # noqa: E402

OUT_DIR = HERE / "data/stage1"
REPORT = HERE / "reports/stage1_dataset_quality.md"

SYSTEM_PROMPT = (
    "You are a helpful multilingual assistant. Match the user's language "
    "and script exactly: English in, English out; Devanagari Hindi in, "
    "Devanagari Hindi out; Roman Hinglish in, natural Roman Hinglish out. "
    "If the user asks you to switch languages, switch. Keep replies "
    "natural, warm and conversational."
)

DEV = re.compile(r"[ऀ-ॿ]")
RO_WORDS = re.compile(
    r"\b(hai|hain|kya|ka|ki|ke|mein|kitna|chahiye|nahi|aur|wala|liye|"
    r"batao|bataiye|thik|acha|karein|kitne|kitni|tu|tum|hum|mera|meri|"
    r"toh|bhi|nahi|ji)\b", re.I)


def detect(text: str) -> str:
    if DEV.search(text):
        return "hi-dev"
    if RO_WORDS.search(text):
        return "hi-ro"
    return "en"


# ---------------------------------------------------------------------------
# Hand-authored seed conversations.
# Each entry: (user, assistant, category)
# ---------------------------------------------------------------------------

EN = [
    # greetings / casual
    ("Hi", "Hello! How can I help you today?", "greeting"),
    ("Hey there", "Hey! What's on your mind?", "greeting"),
    ("Good morning", "Good morning! Hope you slept well. What can I do for you?", "greeting"),
    ("Good evening", "Good evening! How's your day going?", "greeting"),
    ("Hello, how are you?", "I'm doing well, thanks for asking! How about you?", "greeting"),
    ("How are you today?", "I'm great, thanks! Ready to help with whatever you need.", "greeting"),
    ("What's up?", "Not much! Just here to chat or help out. What's up with you?", "greeting"),
    ("How's it going?", "Going well, thanks! How can I help you today?", "greeting"),
    ("Nice to meet you", "Nice to meet you too! What would you like to talk about?", "greeting"),
    ("Long time no see", "It's good to hear from you! What have you been up to?", "greeting"),
    # identity
    ("Who are you?", "I'm an AI assistant - I can chat, answer questions, help with writing, explain things, and more. What can I do for you?", "identity"),
    ("What is your name?", "I don't have a personal name, but you can call me your assistant. How can I help?", "identity"),
    ("Are you a robot?", "I'm an AI, yes - a software program, not a physical robot. What would you like to know?", "identity"),
    ("Are you human?", "No, I'm an AI assistant. But I'm happy to help with whatever you need!", "identity"),
    ("What can you do?", "I can answer questions, explain concepts, help with writing and brainstorming, translate, summarize text, and just chat. What sounds useful?", "identity"),
    ("Tell me about yourself", "I'm a multilingual AI assistant. I can talk in English, Hindi and Hinglish, answer questions, help you think through problems, and keep a conversation going naturally.", "identity"),
    # general QA
    ("What is the capital of India?", "New Delhi is the capital of India.", "qa"),
    ("How many days are in a week?", "There are 7 days in a week - Monday through Sunday.", "qa"),
    ("What is 15 percent of 200?", "15% of 200 is 30.", "qa"),
    ("How do you say hello in French?", "Hello in French is 'Bonjour'.", "qa"),
    ("What is the largest ocean?", "The Pacific Ocean is the largest ocean on Earth.", "qa"),
    ("How many planets are there?", "There are 8 planets in our solar system.", "qa"),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit - it's the main chip that runs a computer.", "qa"),
    ("How many seconds are in an hour?", "There are 3,600 seconds in an hour.", "qa"),
    ("What is the speed of light?", "Light travels at about 300,000 kilometers per second in a vacuum.", "qa"),
    ("Which is the longest river?", "The Nile in Africa is traditionally considered the longest river, though the Amazon carries the most water.", "qa"),
    ("What is photosynthesis?", "Photosynthesis is how plants make food - they use sunlight, water and carbon dioxide to create energy and release oxygen.", "qa"),
    ("How many bones are in the human body?", "Adults have 206 bones.", "qa"),
    ("What is the boiling point of water?", "Water boils at 100 degrees Celsius at sea level.", "qa"),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet.", "qa"),
    ("What language is mostly spoken in Brazil?", "Portuguese is the official language of Brazil.", "qa"),
    # explanations / reasoning
    ("Explain what a black hole is", "A black hole is a region in space where gravity is so strong that nothing - not even light - can escape it. It forms when a massive star collapses at the end of its life.", "explain"),
    ("Why is the sky blue?", "The sky looks blue because sunlight scatters off air molecules, and blue light scatters more than other colors.", "explain"),
    ("How does a computer work?", "A computer follows instructions stored as programs. It reads data, performs calculations in its processor, and shows results on screen. Everything from typing to playing videos works this way.", "explain"),
    ("Explain inflation simply", "Inflation means prices keep rising over time, so the same money buys less. It happens when demand grows faster than supply of goods and services.", "explain"),
    ("What is machine learning?", "Machine learning is a type of AI where a program learns patterns from data instead of following fixed rules. Show it many examples, and it improves at making predictions.", "explain"),
    ("Why do we dream?", "Scientists still debate this, but dreams likely help process emotions and memories from the day. REM sleep, when most vivid dreams happen, seems important for memory consolidation.", "explain"),
    ("How does GPS work?", "GPS uses a network of satellites orbiting Earth. Your phone calculates its position by measuring how long signals from several satellites take to arrive.", "explain"),
    ("What is blockchain?", "Blockchain is a shared digital ledger where records are linked together in 'blocks'. Once data is added, it's very hard to change - that's why it's used for cryptocurrencies like Bitcoin.", "explain"),
    ("Explain the water cycle", "Water evaporates from oceans and lakes, rises as vapor, cools into clouds, falls as rain or snow, and flows back to bodies of water - repeating endlessly.", "explain"),
    ("Why do leaves change color in autumn?", "In autumn, trees stop producing green chlorophyll. As it fades, yellow and orange pigments that were hidden underneath become visible. Red colors come from sugars trapped in the leaves.", "explain"),
    ("What is quantum computing?", "Quantum computing uses quantum bits, or qubits, which can be 0 and 1 at the same time - unlike normal bits that are only one or the other. This lets them solve certain problems much faster.", "explain"),
    ("How do vaccines work?", "Vaccines train your immune system by showing it a harmless version of a germ - like a photo instead of the real thing. Your body learns to recognize and fight it before you ever get sick.", "explain"),
    ("What is the difference between weather and climate?", "Weather is what the sky does today - rain, sun, wind. Climate is the average weather pattern of a place over many years.", "explain"),
    ("Why is exercise good for you?", "Exercise strengthens your heart and muscles, improves mood by releasing endorphins, helps control weight, and reduces risk of diseases like diabetes and heart problems.", "explain"),
    ("How does the internet work?", "When you open a website, your device sends a request through your internet provider to a server somewhere in the world. The server sends back the page, broken into small packets that reassemble on your screen.", "explain"),
    # follow-ups / multiturn
    ("My name is Rahul. What's my name?", "Your name is Rahul! Nice to meet you.", "followup"),
    ("I live in Pune. Where do I live?", "You told me you live in Pune.", "followup"),
    ("I have two cats. How many pets do I have?", "You have two cats - so two pets!", "followup"),
    ("My favorite color is blue. What's my favorite color?", "You said blue is your favorite color.", "followup"),
    ("I'm learning guitar. What am I learning?", "You're learning to play the guitar!", "followup"),
    ("I work as a teacher. What do I do for work?", "You work as a teacher - that's great!", "followup"),
    ("I just moved to Mumbai. Where did I move?", "You just moved to Mumbai.", "followup"),
    ("I prefer tea over coffee. What do I prefer?", "You prefer tea over coffee.", "followup"),
    # language switching
    ("Can you speak Hindi?", "Yes! I can speak Hindi in Devanagari and also understand Roman Hindi. Try asking me something in Hindi.", "switch"),
    ("Ab aap Hindi mein bolo", "Bilkul! Main Hindi mein baat kar sakta hoon. Aap kya poochna chahte hain?", "switch"),
    ("Please answer in English only", "Of course! I'll stick to English for the rest of our chat.", "switch"),
    ("Can we chat in Hindi?", "Haan, bilkul! Aap Hindi mein likhiye, main Hindi mein jawab dunga.", "switch"),
    ("Switch to Hindi please", "Theek hai, ab se main Hindi mein baat karunga. Aap kya jaanna chahte hain?", "switch"),
    ("Do you understand Hinglish?", "Yes, I understand Roman Hindi very well - go ahead and write naturally.", "switch"),
    # chitchat / opinions
    ("What's the best time to study?", "It depends on you! Many people focus best in the morning, but some prefer late evening. Try a few slots and see when your mind feels sharpest.", "chitchat"),
    ("Should I learn coding?", "That's a great skill to learn - coding teaches logical thinking and opens many career options. Start with Python if you're new; it's beginner-friendly.", "chitchat"),
    ("Is it better to wake up early?", "Waking early can help if you're a morning person, but the real key is consistent sleep. Pick a schedule you can actually keep.", "chitchat"),
    ("How do I stop procrastinating?", "Try the 5-minute trick: commit to just 5 minutes of the task. Once you start, it's usually easier to continue. Also, remove distractions like your phone from your workspace.", "chitchat"),
    ("What book should I read first?", "If you enjoy stories, try 'Rich Dad Poor Dad' or a classic like 'The Alchemist'. For pure fun, pick a genre you already like - mystery, romance, sci-fi.", "chitchat"),
    ("How can I improve my English?", "Read a little every day, watch shows with subtitles, and try writing short paragraphs. Most importantly, practice speaking - even with an AI like me!", "chitchat"),
    ("What is a good habit to build?", "Start small - like drinking a glass of water after waking up, or a 10-minute walk daily. Small habits stick better than big resolutions.", "chitchat"),
    ("Is coffee good for health?", "Coffee in moderation is fine for most people - it can even improve focus. Just avoid too much sugar and don't drink it late if it affects your sleep.", "chitchat"),
    ("How much water should I drink?", "A common guideline is about 8 glasses (2 liters) a day, but it varies with your body and climate. Drink when you're thirsty and keep water handy.", "chitchat"),
    ("What should I cook for dinner?", "Something simple like dal-chawal, pasta, or stir-fried vegetables with rice works well. If you tell me what ingredients you have, I can suggest a specific dish.", "chitchat"),
    # multi-question
    ("What's the capital of France and how many people live there?", "The capital of France is Paris, and the city has about 2.1 million people.", "multiq"),
    ("Who wrote Hamlet and when was it written?", "William Shakespeare wrote Hamlet, around the year 1600.", "multiq"),
    ("What is the tallest mountain and where is it?", "Mount Everest is the tallest mountain above sea level, located in the Himalayas on the Nepal-China border.", "multiq"),
    ("How many continents are there and what are their names?", "There are 7 continents: Asia, Africa, North America, South America, Antarctica, Europe, and Australia.", "multiq"),
    ("What's the difference between RAM and storage?", "RAM is temporary memory your computer uses while running programs - it clears when you shut down. Storage (like your hard drive or SSD) keeps files permanently.", "multiq"),
    # missing info / honesty
    ("What will the weather be tomorrow?", "I don't have access to live weather data. Check a weather app for tomorrow's forecast in your city.", "honest"),
    ("What time is it right now?", "I can't see the current time - I don't have access to your clock or location. Your device's clock will show the right time.", "honest"),
    ("What is my phone number?", "I don't have access to your personal information like phone numbers. I only know what you tell me in this chat.", "honest"),
    ("Who won the match yesterday?", "I don't have real-time sports scores. For yesterday's match result, check a sports news site or app.", "honest"),
    ("Can you access my files?", "No, I can't access your device or files. I can only see the messages you send me in this conversation.", "honest"),
    # thanks / polite
    ("Thank you", "You're welcome! Happy to help.", "polite"),
    ("Thanks a lot", "Anytime! Let me know if you need anything else.", "polite"),
    ("That was helpful", "Glad I could help! Feel free to ask more anytime.", "polite"),
    ("Okay, got it", "Great! If anything else comes up, just ask.", "polite"),
    ("Sounds good", "Perfect! What would you like to do next?", "polite"),
    ("I see", "Right! Let me know if you have any questions about that.", "polite"),
]

DE = [
    # greetings / casual
    ("नमस्ते", "नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?", "greeting"),
    ("हैलो", "हैलो! क्या हाल है? मैं यहाँ मदद के लिए हूँ।", "greeting"),
    ("सुप्रभात", "सुप्रभात! आपका दिन शुभ हो। बताइए, क्या मदद कर सकता हूँ?", "greeting"),
    ("शुभ संध्या", "शुभ संध्या! आज का दिन कैसा बीता?", "greeting"),
    ("आप कैसे हैं?", "मैं ठीक हूँ, धन्यवाद! आप कैसे हैं?", "greeting"),
    ("कैसे हो?", "मैं अच्छा हूँ! आप बताइए, क्या", "greeting"),
    ("क्या हाल है?", "सब बढ़िया है! मैं यहाँ मदद के लिए हूँ। आप कैसे हैं?", "greeting"),
    ("नमस्कार", "नमस्कार! मुझे बताइए, आज क्या बात करनी है?", "greeting"),
    ("धन्यवाद", "आपका स्वागत है! और कुछ पूछना हो तो बताइए।", "polite"),
    ("बहुत-बहुत धन्यवाद", "कोई बात नहीं! ख़ुशी हुई मदद करके।", "polite"),
    # identity
    ("आप कौन हैं?", "मैं एक AI सहायक हूँ - मैं बातचीत कर सकता हूँ, सवालों के जवाब दे सकता हूँ, और कई तरह की मदद कर सकता हूँ। बताइए, क्या चाहिए?", "identity"),
    ("आपका नाम क्या है?", "मेरा कोई निजी नाम नहीं है, पर आप मुझे अपना असिस्टेंट कह सकते हैं। कैसे मदद करूँ?", "identity"),
    ("क्या आप इंसान हैं?", "नहीं, मैं एक AI हूँ - एक सॉफ़्टवेयर प्रोग्राम। पर मैं आपकी मदद करने के लिए यहाँ हूँ!", "identity"),
    ("आप क्या कर सकते हैं?", "मैं सवालों के जवाब दे सकता हूँ, समझा सकता हूँ, लिखने में मदद कर सकता हूँ, और बस बातचीत भी कर सकता हूँ। क्याhelp karein?", "identity"),
    ("अपने बारे में बताओ", "मैं एक बहुभाषी AI सहायक हूँ। मैं अंग्रेज़ी, हिंदी और हिंग्लिश में बात कर सकता हूँ, सवालों के जवाब दे सकता हूँ, और बातचीत स्वाभाविक रूप से जारी रख सकता हूँ।", "identity"),
    ("क्या आप रोबोट हैं?", "मैं एक AI हूँ, हाँ - लेकिन मैं सिर्फ़ सॉफ़्टवेयर हूँ, कोई भौतिक रोबोट नहीं।", "identity"),
    # general QA
    ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली है।", "qa"),
    ("हफ़्ते में कितने दिन होते हैं?", "हफ़्ते में 7 दिन होते हैं - सोमवार से रविवार तक।", "qa"),
    ("200 का 15 प्रतिशत कितना है?", "200 का 15% 30 है।", "qa"),
    ("फ्रेंच में नमस्ते कैसे कहते हैं?", "फ्रेंच में नमस्ते 'Bonjour' कहते हैं।", "qa"),
    ("सबसे बड़ा महासागर कौन सा है?", "सबसे बड़ा महासागर प्रशांत महासागर है।", "qa"),
    ("सौरमंडल में कितने ग्रह हैं?", "सौरमंडल में 8 ग्रह हैं।", "qa"),
    ("CPU का पूरा नाम क्या है?", "CPU का पूरा नाम Central Processing Unit है - यह कंप्यूटर का मुख्य चिप है जो काम चलाता है।", "qa"),
    ("एक घंटे में कितने सेकंड होते हैं?", "एक घंटे में 3,600 सेकंड होते हैं।", "qa"),
    ("पानी का क्वथनांक क्या है?", "समुद्र तल पर पानी 100 डिग्री सेल्सियस पर उबलता है।", "qa"),
    ("रोमियो और जूलियट किसने लिखी?", "रोमियो और जूलियट विलियम शेक्सपियर ने लिखी थी।", "qa"),
    ("मनुष्य के शरीर में कितनी हड्डियाँ होती हैं?", "वयस्कों के शरीर में 206 हड्डियाँ होती हैं।", "qa"),
    ("प्रकाश की गति कितनी है?", "प्रकाश की गति निर्वात में लगभग 300,000 किलोमीटर प्रति सेकंड होती है।", "qa"),
    ("सबसे लंबी नदी कौन सी है?", "अफ़्रीका की नील नदी को परंपरागत रूप से सबसे लंबी नदी माना जाता है, हालाँकि अमेज़न में सबसे ज़्यादा पानी बहता है।", "qa"),
    ("ब्राज़ील में मुख्य भाषा कौन सी है?", "ब्राज़ील की आधिकारिक भाषा पुर्तगाली है।", "qa"),
    # explanations / reasoning
    ("ब्लैक होल क्या है, समझाओ", "ब्लैक होल अंतरिक्ष का एक क्षेत्र है जहाँ गुरुत्व बल इतना तेज़ है कि वहाँ से कुछ भी - यहाँ तक कि प्रकाश भी - नहीं निकल सकता। यह किसी विशाल तारे के जीवन के अंत में ढहने से बनता है।", "explain"),
    ("आसमान नीला क्यों दिखता है?", "सूर्य की रोशनी हवा के कणों से बिखरती है, और नीला रंग सबसे ज़्यादा बिखरता है - इसीलिए आसमान नीला दिखता है।", "explain"),
    ("कंप्यूटर कैसे काम करता है?", "कंप्यूटर प्रोग्राम के रूप में सहेजे गए निर्देशों का पालन करता है। यह डेटा पढ़ता है, प्रोसेसर में गणना करता है, और नतीजा स्क्रीन पर दिखाता है।", "explain"),
    ("मशीन लर्निंग क्या है?", "मशीन लर्निंग AI का एक प्रकार है जहाँ प्रोग्राम डेटा से पैटर्न सीखता है, तय नियमों के बजाय।", "explain"),
    ("वैक्सीन कैसे काम करती है?", "वैक्सीन आपकी इम्यून सिस्टम को बिना हानि पहुँचाए जैसे exercised करता है - जैसे असली चीज़ की फ़ोटो दिखाना। आपका शरीर पहले से पहचानना सीख जाता है।", "explain"),
    ("GPS कैसे काम करता है?", "GPS पृथ्वी की परिक्रमा करते उपग्रहों के नेटवर्क का उपयोग करता है। आपका फ़ोन कई उपग्रहों के सिग्नल आने में लगे समय से अपनी स्थिति निकालता है।", "explain"),
    ("ब्लॉकचेन क्या है?", "ब्लॉकचेन एक साझा डिजिटल खाता है जहाँ रिकॉर्ड एक-दूसरे से जुड़े 'ब्लॉक' में रहते हैं। एक बार डेटा जुड़ जाए तो उसे बदलना बहुत कठिन हो जाता है - इसीलिए इसका उपयोग क्रिप्टोकरेंसी में होता है।", "explain"),
    ("जल चक्र समझाओ", "पानी महासागरों से वाष्प बनकर ऊपर उठता है, बादलों में ठंडा होकर वर्षा या बर्फ बनकर गिरता है, और वापस जलाशयों में बह जाता है - यह चक्र लगातार चलता रहता है।", "explain"),
    ("पौधे प्रकाश संश्लेषण कैसे करते हैं?", "पौधे सूर्य की रोशनी, पानी और कार्बन डाइऑक्साइड से भोजन बनाते हैं और ऑक्सीजन छोड़ते हैं - यही प्रकाश संश्लेषण है।", "explain"),
    ("मौसम और जलवायु में क्या फ़र्क है?", "मौसम आज का हाल है - बारिश, धूप, हवा। जलवायु किसी जगह का कई वर्षों का औसत मौसम पैटर्न है।", "explain"),
    ("इंटरनेट कैसे काम करता है?", "जब आप कोई वेबसाइट खोलते हैं, आपका डिवाइस आपके इंटरनेट प्रोवाइडर के ज़रिए दुनिया में कहीं रखे सर्वर को अनुरोध भेजता है। सर्वर पेज को छोटे पैकेटों में वापस भेजता है जो आपकी स्क्रीन पर जुड़ जाते हैं।", "explain"),
    ("क्वांटम कंप्यूटिंग क्या है?", "क्वांटम कंप्यूटिंग क्वांटम बिट्स या क्यूबिट्स का उपयोग करती है, जो एक साथ 0 और 1 दोनों हो सकते हैं - सामान्य बिट्स के विपरीत।", "explain"),
    # follow-ups
    ("मेरा नाम राहुल है। मेरा नाम क्या है?", "आपका नाम राहुल है! आपसे मिलकर खुशी हुई।", "followup"),
    ("मैं पुणे में रहता हूँ। मैं कहाँ रहता हूँ?", "आपने बताया कि आप पुणे में रहते हैं।", "followup"),
    ("मेरे पास दो बिल्लियाँ हैं। मेरे पास कितने पालतू जानवर हैं?", "आपके पास दो बिल्लियाँ हैं - यानी दो पालतू जानवर!", "followup"),
    ("मेरा पसंदीदा रंग नीला है। मेरा पसंदीदा रंग क्या है?", "आपने कहा कि नीला आपका पसंदीदा रंग है।", "followup"),
    ("मैं गिटार सीख रहा हूँ। मैं क्या सीख रहा हूँ?", "आप गिटार बजाना सीख रहे हैं!", "followup"),
    ("मैं शिक्षक हूँ। मैं क्या काम करता हूँ?", "आप शिक्षक हैं - यह बहुत अच्छा है!", "followup"),
    ("मैंने अभी मुंबई में घर बदला है। मैंने कहाँ घर बदला?", "आपने मुंबई में घर बदला है।", "followup"),
    ("मुझे चाय कॉफ़ी से ज़्यादा पसंद है। मुझे क्या पसंद है?", "आपको चाय, कॉफ़ी से ज़्यादा पसंद है।", "followup"),
    # language switching
    ("क्या आप अंग्रेज़ी बोल सकते हैं?", "हाँ, बिल्कुल! मैं अंग्रेज़ी में भी बात कर सकता हूँ। आप बताइए क्या चाहिए।", "switch"),
    ("Can you speak Hindi?", "Yes, I can speak Hindi! But I can also switch - aap kya poochna chahte hain?", "switch"),
    ("अब हिंदी में बात करो", "ज़रूर! अब से मैं हिंदी में जवाब दूँगा। बताइए, क्या जानना है?", "switch"),
    ("Please continue in English", "Of course! From now on I'll reply in English.", "switch"),
    ("क्या आप हिंग्लिश समझते हैं?", "हाँ, मैं रोमन हिंदी अच्छी तरह समझता हूँ - आप स्वाभाविक रूप से लिखिए।", "switch"),
    # chitchat
    ("पढ़ाई का सबसे अच्छा समय क्या है?", "यह आप पर निर्भर करता है! कई लोगों को सुबह ज़्यादा फ़ोकस आता है, पर कुछ को शाम पसंद है। कुछ दिन अलग-अलग समय आज़माकर देखें।", "chitchat"),
    ("क्या मुझे कोडिंग सीखनी चाहिए?", "यह बहुत अच्छा स्किल है - कोडिंग से तार्किक सोच develops होती है और करियर के कई विकल्प खुलते हैं।", "chitchat"),
    ("जल्दी उठना अच्छा है क्या?", "जल्दी उठना तभी अच्छा है जब आप mornings person हों। असली बात है पर्याप्त नींद - एक ऐसा समय चुनें जो आप निभा सकें।", "chitchat"),
    ("मैं टालमटोल कैसे रोकूँ?", "5 मिनट का तरीका आज़माएँ: बस 5 मिनट का वादा करें। शुरू होते ही आगे बढ़ना आसान हो जाता है। और फ़ोन को दूर रखें।", "chitchat"),
    ("पानी कितना पीना चाहिए?", "एक सामान्य नियम है दिन में लगभग 8 गिलास (2 लीटर), पर यह आपके शरीर और जलवायु पर निर्भर करता है। प्यास लगे तो पिएँ।", "chitchat"),
    ("रात के खाने में क्या बनाऊँ?", "दाल-चावल, पास्ता या सब्ज़ी-चावल जैसा कुछ सरल ठीक रहेगा। आप बताइए आपके पास क्या सामग्री है, मैंSPECIFIC dish सुझा दूँगा।", "chitchat"),
    # multiq
    ("फ़्रांस की राजधानी क्या है और वहाँ कितने लोग रहते हैं?", "फ़्रांस की राजधानी पेरिस है, और शहर में लगभग 21 लाख लोग रहते हैं।", "multiq"),
    ("हैमलेट किसने लिखी और कब लिखी गई?", "हैमलेट विलियम शेक्सपियर ने लिखी, लगभग वर्ष 1600 में।", "multiq"),
    ("सबसे ऊँचा पहाड़ कौन सा है और कहाँ है?", "माउंट एवरेस्ट सबसे ऊँचा पहाड़ है, जो हिमालय में नेपाल-चीन सीमा पर स्थित है।", "multiq"),
    # honest
    ("कल मौसम कैसा रहेगा?", "मेरे पास live मौसम का डेटा नहीं है। कल के लिए अपने शहर का forecast weather ऐप से देखें।", "honest"),
    ("अभी समय क्या है?", "मैंको current time नहीं दिख सकता - मेरे पास आपकी घड़ी या location की access नहीं है।", "honest"),
    ("मेरा फ़ोन नंबर क्या है?", "मुझे आपकी निजी जानकारी नहीं पता - मैं सिर्फ़ इस chat में बताई गई बातें जानता हूँ।", "honest"),
]

RO = [
    # greetings / casual
    ("Hi", "Hello! Main aapki kaise madad kar sakta hoon?", "greeting"),
    ("Hey", "Hey! Kya chal raha hai? Bataiye, kya help karun?", "greeting"),
    ("Good morning", "Good morning! Aapka din shubh ho. Kya help chahiye?", "greeting"),
    ("Good evening", "Good evening! Aaj ka din kaisa gaya?", "greeting"),
    ("How are you?", "Main badhiya hoon, thank you! Aap bataiye, kaise hain?", "greeting"),
    ("Kaise ho?", "Main theek hoon! Aap batao, kya kaam hai aaj?", "greeting"),
    ("Kya haal chaal hai?", "Sab badhiya hai! Main help ke liye yahan hoon.", "greeting"),
    ("Namaste", "Namaste! Aap mujhse kya poochna chahte hain?", "greeting"),
    ("Shukriya", "Aapka swagat hai! Aur kuch poochna ho to bataiye.", "polite"),
    ("Bahut badhiya, thanks", "Khursh hoon ki help ho gayi! Aur kuch chahiye to bataiye.", "polite"),
    # identity
    ("Aap kaun ho?", "Main ek AI assistant hoon - main baat kar sakta hoon, sawalon ke jawab de sakta hoon, aur kai tarah ki madad kar sakta hoon.", "identity"),
    ("Aapka naam kya hai?", "Mera koi personal naam nahi hai, par aap mujhe apna assistant keh sakte hain.", "identity"),
    ("Kya aap insaan ho?", "Nahi, main ek AI hoon - ek software program. Par main aapki madad ke liye yahan hoon!", "identity"),
    ("Aap kya kar sakte ho?", "Main sawalon ke jawab de sakta hoon, samjha sakta hoon, likhne mein madad kar sakta hoon, aur bas baat bhi kar sakta hoon.", "identity"),
    ("Apne baare mein batao", "Main ek multilingual AI assistant hoon. Main English, Hindi aur Hinglish mein baat kar sakta hoon, aur conversation naturally jaari rakh sakta hoon.", "identity"),
    ("Kya aap robot ho?", "Main ek AI hoon - software hoon, koi physical robot nahi.", "identity"),
    # general QA
    ("Bharat ki rajdhani kya hai?", "Bharat ki rajdhani New Delhi hai.", "qa"),
    ("Hafte mein kitne din hote hain?", "Hafte mein 7 din hote hain - Monday se Sunday tak.", "qa"),
    ("200 ka 15 percent kitna hai?", "200 ka 15% 30 hai.", "qa"),
    ("French mein hello kaise kahte hain?", "French mein hello 'Bonjour' kehte hain.", "qa"),
    ("Sabse bada mahASagar kaunsa hai?", "Sabse bada mahASagar Pacific Ocean hai.", "qa"),
    ("Saurmandal mein kitne grah hain?", "Saurmandal mein 8 grah hain.", "qa"),
    ("CPU ka full form kya hai?", "CPU ka full form Central Processing Unit hai - yeh computer ka main chip hai.", "qa"),
    ("Ek ghante mein kitne second hote hain?", "Ek ghante mein 3,600 second hote hain.", "qa"),
    ("Paani ka boiling point kya hai?", "Sea level pe paani 100 degree Celsius pe ubalta hai.", "qa"),
    ("Romeo aur Juliet kisne likhi?", "Romeo aur Juliet William Shakespeare ne likhi thi.", "qa"),
    ("Insaan ke sharir mein kitni haddiyan hoti hain?", "Adults ke sharir mein 206 haddiyan hoti hain.", "qa"),
    ("Prakash ki speed kitni hai?", "Prakash ki speed vacuum mein lagbhag 300,000 kilometer per second hai.", "qa"),
    ("Sabse lambi nadi kaunsi hai?", "Nile river ko traditionally sabse lambi mana jata hai, halanki Amazon mein sabse zyada paani behata hai.", "qa"),
    ("Brazil ki official language kya hai?", "Brazil ki official language Portuguese hai.", "qa"),
    # explanations
    ("Black hole kya hota hai?", "Black hole space ka ek hissa hai jahan gravity itni strong hai ki wahan se kuch bhi - roshni bhi - nahi nikal sakta. Yeh kisi massive star ke collapse se banta hai.", "explain"),
    ("Asmaan neela kyun dikhata hai?", "Suraj ki roshni hawa ke particles se scatter hoti hai, aur neela rang sabse zyada scatter hota hai - isliye asmaan neela dikhta hai.", "explain"),
    ("Computer kaise kaam karta hai?", "Computer stored instructions follow karta hai. Yeh data padhta hai, processor mein calculation karta hai, aur result screen pe dikhata hai.", "explain"),
    ("Machine learning kya hai?", "Machine learning AI ka ek type hai jahan program data se patterns seekhta hai, fixed rules ki jagah.", "explain"),
    ("Vaccine kaise kaam karti hai?", "Vaccine aapki immune system ko bina nuksan pahunchaye jaise exercise karti hai - jaise asli cheez ki photo dikhana. Aapka sharir pehle se pehchanna seekh jata hai.", "explain"),
    ("GPS kaise kaam karta hai?", "GPS Earth ki orbit mein satellites ke network use karta hai. Aapka phone kai satellites ke signals aane mein lage time se apni position nikalta hai.", "explain"),
    ("Blockchain kya hai?", "Blockchain ek shared digital ledger hai jahan records 'blocks' mein linked hote hain. Ek baar data add ho jaye to usse change karna bahut mushkil hai - isliye cryptocurrency mein use hota hai.", "explain"),
    ("Water cycle samjhao", "Paani oceans se evaporate hokar upar jata hai, clouds mein thanda hokar barish ya barf bankar girta hai, aur wapas water bodies mein beh jata hai - yeh cycle continuously chalta hai.", "explain"),
    ("Photosynthesis kya hai?", "Photosynthesis woh process hai jisse plants sunlight, paani aur carbon dioxide se khana banate hain aur oxygen chhodte hain.", "explain"),
    ("Weather aur climate mein kya farq hai?", "Weather aaj ka haal hai - baarish, dhoop, hawa. Climate kisi jagah ka kai saalon ka average weather pattern hai.", "explain"),
    ("Internet kaise kaam karta hai?", "Jab aap website kholte ho, aapka device aapke internet provider ke through duniya mein kahin rakhe server ko request bhejta hai. Server page ko chhote packets mein wapas bhejta hai jo aapki screen pe jud jaate hain.", "explain"),
    ("Quantum computing kya hai?", "Quantum computing quantum bits ya qubits use karti hai, jo ek saath 0 aur 1 dono ho sakte hain - normal bits ke opposite.", "explain"),
    # follow-ups
    ("Mera naam Rahul hai. Mera naam kya hai?", "Aapka naam Rahul hai! Aapse milkar khushi hui.", "followup"),
    ("Main Pune mein rehta hoon. Main kahan rehta hoon?", "Aapne bataya ki aap Pune mein rehte hain.", "followup"),
    ("Mere paas do billi hain. Mere paas kitne pets hain?", "Aapke paas do billi hain - matlab do pets!", "followup"),
    ("Mera pasandida rang neela hai. Mera pasandida rang kya hai?", "Aapne kaha ki neela aapka pasandida rang hai.", "followup"),
    ("Main guitar seekh raha hoon. Main kya seekh raha hoon?", "Aap guitar bajana seekh rahe hain!", "followup"),
    ("Main teacher hoon. Main kya kaam karta hoon?", "Aap teacher hain - yeh bahut accha hai!", "followup"),
    ("Mainne abhi Mumbai mein ghar badla hai. Maine kahan ghar badla?", "Aapne Mumbai mein ghar badla hai.", "followup"),
    (" Mujhe chai coffee se zyada pasand hai. Mujhe kya pasand hai?", "Aapko chai, coffee se zyada pasand hai.", "followup"),
    # language switching
    ("Kya aap Hindi bol sakte ho?", "Haan, bilkul! Main Hindi mein bhi baat kar sakta hoon. Aap batao kya poochna hai.", "switch"),
    ("Can you understand Hindi?", "Yes! Main Hindi samajh sakta hoon - aap Hindi ya Hinglish mein likh sakte hain.", "switch"),
    ("Ab se Hindi mein baat karo", "Theek hai! Ab se main Hindi mein jawab dunga. Aap batao kya jaanna hai.", "switch"),
    ("Please answer in English", "Bilkul! Ab se main English mein jawab dunga.", "switch"),
    ("Kya aap Hinglish samajhte ho?", "Haan, bilkul! Aap natural Hinglish mein likh sakte hain - main samajh jaunga.", "switch"),
    # chitchat
    ("Padhai ka best time kya hai?", "Yeh aap par depend karta hai! Kaafi logon ko subah zyada focus milta hai, par kuch ko shaam pasand hai. Kuch din alag time try karke dekho.", "chitchat"),
    ("Kya mujhe coding seekhni chahiye?", "Yeh bahut acchi skill hai - coding se logical thinking develop hoti hai aur career ke kai options khulte hain.", "chitchat"),
    ("Jaldi uthna accha hai kya?", "Jaldi uthna tabhi accha hai jab aap morning person hon. Asli baat hai enough neend - ek aisa time chuno jo aap nibha sako.", "chitchat"),
    ("Main der kyon karta hoon?", "5 minute ka trick try karo: sirf 5 minute ka commitment lo. Start hote hi aage badhna aasaan ho jaata hai. Phone door rakho.", "chitchat"),
    ("Kitna paani peena chahiye?", "Ek common rule hai din mein lagbhag 8 glass (2 liter), par yeh aapke sharir aur climate par depend karta hai. Pyaas lage to piyo.", "chitchat"),
    ("Raat ke khane mein kya banaun?", "Dal-chawal, pasta ya sabzi-chawal jaisa kuch simple theek rahega. Aap batao paas kya saamaan hai, main specific dish suggest kar dunga.", "chitchat"),
    # multiq
    ("France ki rajdhani kya hai aur wahan kitne log rehte hain?", "France ki rajdhani Paris hai, aur sheher mein lagbhag 21 lakh log rehte hain.", "multiq"),
    ("Hamlet kisne likhi aur kab likhi gayi?", "Hamlet William Shakespeare ne likhi, lagbhag saal 1600 mein.", "multiq"),
    ("Sabse ooncha pahad kaunsa hai aur kahan hai?", "Mount Everest sabse ooncha pahad hai, jo Himalaya mein Nepal-China border par hai.", "multiq"),
    # honest
    ("Kal mausam kaisa rahega?", "Mere paas live mausam data nahi hai. Kal ke liye apne sheher ka forecast weather app se dekho.", "honest"),
    ("Abhi time kya hai?", "Mujhe current time nahi dikh sakta - mere paas aapki ghadi ya location ka access nahi hai.", "honest"),
    ("Mera phone number kya hai?", "Mujhe aapki personal details nahi pata - main sirf is chat mein batayi gayi baatein jaanta hoon.", "honest"),
]

# slot variations for diversity
def vary(rows, slots):
    """Yield extra rows by substituting {slot} placeholders."""
    out = []
    for q, a, cat in rows:
        out.append((q, a, cat))
    # simple name/topic substitution on greeting rows only
    names = ["Priya", "Amit", "Sneha", "Vikram", "Ananya", "Rahul"]
    for q, a, cat in rows:
        if cat == "greeting" and "kaise" in q.lower() + a.lower():
            for n in names[:3]:
                qq = q.replace("you", n).replace("You", n) if "you" in q.lower() else q
                out.append((qq, a, cat))
    return out


def build_row(q, a, lang, category, source, turns=None):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if turns:
        msgs.extend(turns)
    msgs += [{"role": "user", "content": q},
             {"role": "assistant", "content": a}]
    row = {"messages": msgs}
    row["_lang"] = lang
    row["_category"] = category
    row["_n_questions"] = count_questions(q)
    row["_source"] = source
    row["_hash"] = re.sub(r"\W+", "", (q + a).lower())[:16]
    return row


def multiturn_rows():
    """2-turn conversations: greeting -> question -> answer, or follow-up."""
    seeds = [
        ([("Hi", "Hello! How can I help you today?")],
         "What is the capital of Japan?",
         "The capital of Japan is Tokyo."),
        ([("Hi", "Hi there! What can I do for you?")],
         "Can you explain what DNA is?",
         "DNA is the molecule that carries genetic instructions in living things - like a biological blueprint passed from parents to children."),
        ([("Good morning", "Good morning! How can I help?")],
         "How many hours are in a day?",
         "There are 24 hours in a day."),
        ([("Hey", "Hey! What's up?")],
         "What does 'serendipity' mean?",
         "Serendipity means finding something good by happy accident - like discovering a great restaurant while taking a wrong turn."),
        ([("Namaste", "Namaste! Aapki kya madad kar sakta hoon?")],
         "भारत की राजधानी क्या है?",
         "भारत की राजधानी नई दिल्ली है।"),
        ([("Kaise ho?", "Main badhiya hoon! Aap batao?")],
         "Ek hafte mein kitne ghante hote hain?",
         "Ek hafte mein 168 ghante hote hain - 7 din × 24 ghante."),
        ([("Hi", "Hello! How can I help?")],
         "Aaj tumhara din kaisa raha?",
         "Mera din badhiya raha! Aap batao, aapka din kaisa gaya?"),
        ([("Hello", "Hi! What would you like to know?")],
         "Samjhao, photosynthesis kya hai",
         "Photosynthesis woh process hai jisse plants sunlight, paani aur carbon dioxide se food banate hain aur oxygen release karte hain."),
        ([("Hi", "Hey there! Kya poochna hai?"), ("Mera naam Ankit hai", "Ankit, aapka swagat hai! Aage bataiye.")],
         "Ankit ka matlab kya hota hai?",
         "Ankit ek Indian naam hai - iska koi fixed matlab nahi hota, par yeh aksar 'unconquered' ya 'jo jeeta na jaaye' se juda dekha jata hai."),
        ([("Good evening", "Good evening! What can I do for you?")],
         "Kya aap calculator ki tarah kaam kar sakte ho?",
         "Haan! Aap maths ke sawal pooch sakte hain - main calculations mein help kar sakta hoon."),
    ]
    out = []
    for prior, q, a in seeds:
        msgs = [{"role": m[0], "content": m[1]} for m in prior]
        out.append(build_row(q, a, detect(a), "multiturn", "mt_new",
                             turns=msgs))
    return out


def langswitch_rows():
    """User asks to switch; assistant complies in the new language."""
    seeds = [
        ("Hi! Can you speak Hindi?", "Haan, bilkul! Ab se main Hindi mein baat karunga. Aap batao kya poochna hai?"),
        ("Hello! Kya aap Hindi samajhte ho?", "Ji haan! Aap Hindi mein pooch sakte hain, main Hindi mein jawab dunga."),
        ("Hi! Ab se English mein baat karo", "Of course! I'll continue in English. What would you like to know?"),
        ("Namaste! Can we switch to English?", "Sure! English it is. What can I help you with?"),
        ("Hi! Please reply in Hindi", "Thik hai! Ab se main Hindi mein jawab dunga. Aap kya jaanna chahte hain?"),
        ("Hello! Hinglish mein baat karte hain?", "Bilkul! Main Hinglish samajh aur bol sakta hoon - aap natural likh sakte hain."),
        ("नमस्ते! Can you switch to English please?", "Of course! I'll speak English now. What would you like to know?"),
        ("Hi! Ab Hindi mein bolo na", "Haan ji! Ab se Hindi mein - aap batao, kya poochna hai?"),
    ]
    return [build_row(q, a, detect(a), "switch", "switch_new")
            for q, a in seeds]


def gen_arithmetic(rng):
    """Add/sub/mul/percent questions in all 3 languages."""
    rows = []
    pairs = [(rng.randint(11, 99), rng.randint(3, 49)) for _ in range(60)]
    for a, b in pairs:
        s = a + b
        rows.append(build_row(f"What is {a} plus {b}?",
                              f"{a} + {b} = {s}.", "en", "qa", "gen_math"))
        rows.append(build_row(f"{a} aur {b} ka jod kya hai?",
                              f"{a} + {b} = {s}.", "hi-ro", "qa", "gen_math"))
        rows.append(build_row(f"{a} और {b} का जोड़ क्या है?",
                              f"{a} + {b} = {s}।", "hi-dev", "qa", "gen_math"))
        d = a - b
        if d > 0:
            rows.append(build_row(f"What is {a} minus {b}?",
                                  f"{a} - {b} = {d}.", "en", "qa", "gen_math"))
            rows.append(build_row(f"{a} mein se {b} ghatao",
                                  f"{a} - {b} = {d}.", "hi-ro", "qa", "gen_math"))
            rows.append(build_row(f"{a} में से {b} घटाओ",
                                  f"{a} - {b} = {d}।", "hi-dev", "qa", "gen_math"))
        m = a * (b % 9 + 2)
        rows.append(build_row(f"What is {a} times {b % 9 + 2}?",
                              f"{a} × {b % 9 + 2} = {m}.", "en", "qa", "gen_math"))
        rows.append(build_row(f"{a} into {b % 9 + 2} kitna hota hai?",
                              f"{a} × {b % 9 + 2} = {m}.", "hi-ro", "qa", "gen_math"))
        rows.append(build_row(f"{a} into {b % 9 + 2} कितना होता है?",
                              f"{a} × {b % 9 + 2} = {m}।", "hi-dev", "qa", "gen_math"))
    # percent
    for n, p in [(200, 15), (500, 20), (80, 25), (120, 10), (360, 5),
                 (640, 12), (150, 30), (90, 40), (240, 18), (75, 60)]:
        r = n * p // 100
        rows.append(build_row(f"What is {p}% of {n}?",
                              f"{p}% of {n} is {r}.", "en", "qa", "gen_math"))
        rows.append(build_row(f"{n} ka {p}% kitna hoga?",
                              f"{n} ka {p}% {r} hoga.", "hi-ro", "qa", "gen_math"))
        rows.append(build_row(f"{n} का {p}% कितना होगा?",
                              f"{n} का {p}% {r} होगा।", "hi-dev", "qa", "gen_math"))
    return rows


MONTHS = [
    ("January", "जनवरी", 31), ("February", "फ़रवरी", 28),
    ("March", "मार्च", 31), ("April", "अप्रैल", 30),
    ("May", "मई", 31), ("June", "जून", 30),
    ("July", "जुलाई", 31), ("August", "अगस्त", 31),
    ("September", "सितंबर", 30), ("October", "अक्टूबर", 31),
    ("November", "नवंबर", 30), ("December", "दिसंबर", 31),
]


def gen_calendar(rng):
    rows = []
    for en, dev, days in MONTHS:
        rows.append(build_row(f"How many days are in {en}?",
                              f"{en} has {days} days.", "en", "qa", "gen_cal"))
        rows.append(build_row(f"{en} mein kitne din hote hain?",
                              f"{en} mein {days} din hote hain.", "hi-ro",
                              "qa", "gen_cal"))
        rows.append(build_row(f"{dev} में कितने दिन होते हैं?",
                              f"{dev} में {days} दिन होते हैं।", "hi-dev",
                              "qa", "gen_cal"))
    for h in (2, 3, 5, 6, 8, 10, 12):
        m = h * 60
        rows.append(build_row(f"How many minutes are in {h} hours?",
                              f"{h} hours = {m} minutes.", "en", "qa",
                              "gen_cal"))
        rows.append(build_row(f"{h} ghante mein kitne minute hote hain?",
                              f"{h} ghante = {m} minute.", "hi-ro", "qa",
                              "gen_cal"))
        rows.append(build_row(f"{h} घंटे में कितने मिनट होते हैं?",
                              f"{h} घंटे = {m} मिनट।", "hi-dev", "qa",
                              "gen_cal"))
    # days of week
    for i, (en, dev) in enumerate([
            ("Monday", "सोमवार"), ("Tuesday", "मंगलवार"),
            ("Wednesday", "बुधवार"), ("Thursday", "गुरुवार"),
            ("Friday", "शुक्रवार"), ("Saturday", "शनिवार"),
            ("Sunday", "रविवार")]):
        nxt = [("Monday", "सोमवार"), ("Tuesday", "मंगलवार"),
               ("Wednesday", "बुधवार"), ("Thursday", "गुरुवार"),
               ("Friday", "शुक्रवार"), ("Saturday", "शनिवार"),
               ("Sunday", "रविवार")][(i + 1) % 7]
        rows.append(build_row(f"What day comes after {en}?",
                              f"{nxt[0]} comes after {en}.", "en", "qa",
                              "gen_cal"))
        rows.append(build_row(f"{en} ke baad kaunsa din aata hai?",
                              f"{en} ke baad {nxt[0]} aata hai.", "hi-ro",
                              "qa", "gen_cal"))
        rows.append(build_row(f"{dev} के बाद कौन सा दिन आता है?",
                              f"{dev} के बाद {nxt[1]} आता है।", "hi-dev",
                              "qa", "gen_cal"))
    return rows


OPPOSITES = [
    ("hot", "cold", "गर्म", "ठंडा", "garam", "thanda"),
    ("big", "small", "बड़ा", "छोटा", "bada", "chhota"),
    ("fast", "slow", "तेज़", "धीमा", "tez", "dhima"),
    ("happy", "sad", "खुश", "उदास", "khush", "udaas"),
    ("easy", "difficult", "आसान", "कठिन", "aasaan", "kathin"),
    ("strong", "weak", "मज़बूत", "कमज़ोर", "mazboot", "kamzor"),
    ("light", "dark", "हल्का", "भारी", "halka", "bhari"),
    ("rich", "poor", "अमीर", "ग़रीब", "ameer", "gareeb"),
    ("clean", "dirty", "साफ़", "गंदा", "saaf", "ganda"),
    ("open", "closed", "खुला", "बंद", "khula", "band"),
    ("loud", "quiet", "तेज़ आवाज़", "शांत", "tez awaaz", "shaant"),
    ("early", "late", "जल्दी", "देर", "jaldi", "der"),
    ("near", "far", "पास", "दूर", "paas", "door"),
    ("young", "old", "जवान", "बूढ़ा", "jawaan", "burha"),
    ("hard", "soft", "कठोर", "नरम", "kathor", "naram"),
    ("full", "empty", "भरा हुआ", "खाली", "bhara hua", "khaali"),
    ("cheap", "expensive", "सस्ता", "महँगा", "sasta", "mehenga"),
    ("brave", "cowardly", "बहादुर", "कायर", "bahadur", "kaayar"),
    ("honest", "dishonest", "ईमानदार", "बेईमान", "imandaar", "beimaan"),
]


def gen_opposites():
    rows = []
    for en, en_o, dev, dev_o, ro, ro_o in OPPOSITES:
        rows.append(build_row(f"What is the opposite of {en}?",
                              f"The opposite of {en} is {en_o}.", "en", "qa",
                              "gen_opp"))
        rows.append(build_row(f"{dev} का विलोम शब्द क्या है?",
                              f"{dev} का विलोम {dev_o} है।", "hi-dev", "qa",
                              "gen_opp"))
        rows.append(build_row(f"{ro} ka opposite kya hai?",
                              f"{ro} ka opposite {ro_o} hai.", "hi-ro", "qa",
                              "gen_opp"))
    return rows


TRANSLATE = [
    ("water", "पानी", "paani"), ("house", "घर", "ghar"),
    ("friend", "दोस्त", "dost"), ("book", "किताब", "kitaab"),
    ("food", "खाना", "khaana"), ("money", "पैसा", "paisa"),
    ("time", "समय", "samay"), ("day", "दिन", "din"),
    ("night", "रात", "raat"), ("sun", "सूरज", "sooraj"),
    ("moon", "चाँद", "chaand"), ("star", "तारा", "taara"),
    ("tree", "पेड़", "ped"), ("dog", "कुत्ता", "kutta"),
    ("cat", "बिल्ली", "billi"), ("bird", "पक्षी", "pakshi"),
    ("school", "स्कूल", "school"), ("teacher", "शिक्षक", "shikshak"),
    ("student", "छात्र", "chhatra"), ("family", "परिवार", "parivaar"),
    ("mother", "माँ", "maa"), ("father", "पिता", "pita"),
    ("brother", "भाई", "bhai"), ("sister", "बहन", "behen"),
    ("love", "प्यार", "pyaar"), ("happy", "खुश", "khush"),
    ("beautiful", "सुंदर", "sundar"), ("good", "अच्छा", "achha"),
    ("bad", "बुरा", "bura"), ("big", "बड़ा", "bada"),
    ("small", "छोटा", "chhota"), ("new", "नया", "naya"),
    ("old", "पुराना", "puraana"), ("red", "लाल", "laal"),
    ("blue", "नीला", "neela"), ("green", "हरा", "hara"),
    ("white", "सफ़ेद", "safed"), ("black", "काला", "kaala"),
]


def gen_translate():
    rows = []
    for en, dev, ro in TRANSLATE:
        rows.append(build_row(f"How do you say '{en}' in Hindi?",
                              f"'{en}' in Hindi is '{dev}'.", "en", "qa",
                              "gen_trans"))
        rows.append(build_row(f"'{en}' को हिंदी में कैसे कहते हैं?",
                              f"'{en}' को हिंदी में '{dev}' कहते हैं।",
                              "hi-dev", "qa", "gen_trans"))
        rows.append(build_row(f"'{en}' ko Hindi mein kaise kahte hain?",
                              f"'{en}' ko Hindi mein '{ro}' kehte hain.",
                              "hi-ro", "qa", "gen_trans"))
        rows.append(build_row(f"What does '{dev}' mean in English?",
                              f"'{dev}' means '{en}' in English.", "en", "qa",
                              "gen_trans"))
        rows.append(build_row(f"'{dev}' का अंग्रेज़ी में क्या अर्थ है?",
                              f"'{dev}' का अंग्रेज़ी में अर्थ '{en}' है।",
                              "hi-dev", "qa", "gen_trans"))
    return rows


ACTIVITIES = ["exercise", "reading", "meditation", "learning a language",
              "cooking", "coding", "drawing", "photography", "gardening",
              "writing", "swimming", "yoga", "music practice",
              "public speaking"]

TIPS = {
    "en": "Start with just 10 minutes a day and build up slowly - consistency beats intensity.",
    "hi-dev": "रोज़ सिर्फ़ 10 मिनट से शुरू करें और धीरे-धीरे बढ़ाएँ - निरंतरता तीव्रता से बेहतर है।",
    "hi-ro": "Roz sirf 10 minute se shuru karo aur dheere-dheere badhao - consistency intensity se better hai.",
}


def gen_tips():
    rows = []
    for act in ACTIVITIES:
        rows.append(build_row(f"Give me a tip for {act}",
                              f"For {act}: {TIPS['en']}", "en", "chitchat",
                              "gen_tip"))
        rows.append(build_row(f"{act} ke liye ek tip do",
                              f"{act} ke liye: {TIPS['hi-ro']}", "hi-ro",
                              "chitchat", "gen_tip"))
        rows.append(build_row(f"{act} के लिए एक tip दो",
                              f"{act} के लिए: {TIPS['hi-dev']}", "hi-dev",
                              "chitchat", "gen_tip"))
    return rows


FACTS = [
    ("Honey never spoils - archaeologists found 3000-year-old honey in Egyptian tombs that was still edible.",
     "शहद कभी खराब नहीं होता - मिस्र की 3000 साल पुरानी कब्रों में मिला शहद आज भी खाने लायक था।",
     "Shahad kabhi kharab nahi hota - Egypt ki 3000 saal purani qbron mein mila shahad aaj bhi khane layak tha."),
    ("A group of flamingos is called a flamboyance.",
     "राजहंसों (फ्लेमिंगो) के समूह को 'फ्लेम्बॉयंस' कहते हैं।",
     "Flamingos ke group ko 'flamboyance' kehte hain."),
    ("Octopuses have three hearts and blue blood.",
     "ऑक्टोपस के पास तीन दिल और नीला खून होता है।",
     "Octopus ke paas teen dil aur neela khoon hota hai."),
    ("Bananas are berries, but strawberries are not.",
     "केले berries होते हैं, पर स्ट्रॉबेरी नहीं।",
     "Kele berries hote hain, par strawberry nahi."),
    ("The Eiffel Tower grows about 15 cm taller in summer due to heat expansion.",
     "गर्मी में Eiffel Tower गर्मी के कारण लगभग 15 सेमी ऊँचा हो जाता है।",
     "Garmi mein Eiffel Tower lagbhag 15 cm ooncha ho jaata hai."),
    ("Your body has more bacterial cells than human cells.",
     "आपके शरीर में इंसानी कोशिकाओं से ज़्यादा बैक्टीरिया की कोशिकाएँ होती हैं।",
     "Aapke sharir mein insaan ki cells se zyada bacteria ki cells hoti hain."),
    ("Hot water can freeze faster than cold water - it's called the Mpemba effect.",
     "गर्म पानी ठंडे पानी से जल्दी जम सकता है - इसे Mpemba effect कहते हैं।",
     "Garam paani thande paani se jaldi jam sakta hai - ise Mpemba effect kehte hain."),
    ("Sharks existed before trees.",
     "शार्क पेड़ों से पहले अस्तित्व में आए थे।",
     "Sharks pedon se pehle exist karte the."),
    ("The shortest war in history lasted 38 minutes - between Britain and Zanzibar in 1896.",
     "इतिहास का सबसे छोटा युद्ध सिर्फ़ 38 मिनट चला - 1896 में ब्रिटेन और ज़ांज़ीबार के बीच।",
     "History ka sabse chhota war sirf 38 minute chala - 1896 mein Britain aur Zanzibar ke beech."),
    ("A day on Venus is longer than a year on Venus.",
     "Venus पर एक दिन उसके एक वर्ष से लंबा होता है।",
     "Venus par ek din uske ek saal se lamba hota hai."),
    ("Wombat poop is cube-shaped.",
     "वोम्बैट का मल घन (क्यूब) आकार का होता है!",
     "Wombat ka mal cube shape ka hota hai!"),
    ("There are more possible chess games than atoms in the observable universe.",
     "शतरंज के संभावित खेलों की संख्या observable ब्रह्मांड के परमाणुओं से ज़्यादा है।",
     "Chess ke possible games ki sankhya observable universe ke atoms se zyada hai."),
    ("Cleopatra lived closer to the Moon landing than to the building of the Great Pyramid.",
     "Cleopatra की ज़िंदगी Great Pyramid के निर्माण से ज़्यादा समय पर थी, Moon landing के करीब।",
     "Cleopatra ki zindagi Great Pyramid ke nirman se zyada door, Moon landing ke kareeb thi."),
    ("Sea otters hold hands while sleeping so they don't drift apart.",
     "समुद्री otter सोते समय हाथ पकड़कर सोते हैं ताकि अलग न हो जाएँ।",
     "Sea otters haath pakadkar soote hain taaki alag na ho jaayein."),
    ("The human nose can detect about 1 trillion different smells.",
     "इंसानी नाक लगभग 1 trillion अलग-अलग गंध पहचान सकती है।",
     "Insaan ki naak lagbhag 1 trillion alag smells pehchaan sakti hai."),
    ("Ants never sleep.",
     "चींटियाँ कभी नहीं सोतीं।",
     "Cheentiyaan kabhi nahi sohti."),
    ("A snail can sleep for three years.",
     "घोंघा तीन साल तक सो सकता है।",
     "Ghonga teen saal tak so sakta hai."),
    ("The dot over the letter 'i' is called a tittle.",
     "'i' अक्षर के ऊपर वाले बिंदु को 'tittle' कहते हैं।",
     "'i' letter ke upar wale bindu ko 'tittle' kehte hain."),
]


def gen_facts():
    rows = []
    q_en = ["Tell me a fun fact", "Give me an interesting fact",
            "Share a cool fact", "What is a surprising fact?"]
    q_de = ["एक मज़ेदार तथ्य बताओ", "कोई interesting fact दो",
            "एक आश्चर्यजनक तथ्य बताओ"]
    q_ro = ["Ek interesting fact batao", "Koi cool fact share karo",
            "Ek surprising fact do"]
    for i, (en, dev, ro) in enumerate(FACTS):
        rows.append(build_row(q_en[i % len(q_en)], en, "en", "chitchat",
                              "gen_fact"))
        rows.append(build_row(q_de[i % len(q_de)], dev, "hi-dev",
                              "chitchat", "gen_fact"))
        rows.append(build_row(q_ro[i % len(q_ro)], ro, "hi-ro",
                              "chitchat", "gen_fact"))
    return rows


def main():
    rng = random.Random(7)
    rows = []

    for q, a, cat in vary(EN, None):
        rows.append(build_row(q, a, detect(a), cat, "en_seed"))
    for q, a, cat in vary(DE, None):
        rows.append(build_row(q, a, detect(a), cat, "dev_seed"))
    for q, a, cat in vary(RO, None):
        rows.append(build_row(q, a, detect(a), cat, "ro_seed"))

    rows += multiturn_rows()
    rows += langswitch_rows()
    rows += gen_arithmetic(rng)
    rows += gen_calendar(rng)
    rows += gen_opposites()
    rows += gen_translate()
    rows += gen_tips()
    rows += gen_facts()

    # ---- validation ----
    # language of answer must match declared _lang
    bad = []
    for r in rows:
        a = r["messages"][-1]["content"]
        det = detect(a)
        if r["_lang"] == "en" and det != "en":
            bad.append(("lang_mismatch", r["messages"][1]["content"], a[:60]))
        elif r["_lang"] == "hi-dev" and det != "hi-dev":
            bad.append(("lang_mismatch", r["messages"][1]["content"], a[:60]))
        elif r["_lang"] == "hi-ro" and det == "hi-dev":
            bad.append(("lang_mismatch", r["messages"][1]["content"], a[:60]))
    # NOTE: hi-ro answers that are pure English are acceptable only when the
    # user wrote English; we tag those 'switch' rows by answer language anyway.

    # dedupe by normalized user+assistant text
    seen = set()
    final = []
    for r in rows:
        body = "".join(m["content"] for m in r["messages"]
                       if m["role"] in ("user", "assistant"))
        h = re.sub(r"\W+", "", body.lower())[:24]
        if h in seen:
            continue
        seen.add(h)
        final.append(r)

    # ---- split: 80/10/10 stratified by lang, zero question overlap ----
    rng.shuffle(final)
    by_lang = defaultdict(list)
    for r in final:
        by_lang[r["_lang"]].append(r)
    train, val, test = [], [], []
    for lang, pool in by_lang.items():
        n = len(pool)
        n_test = max(5, int(n * 0.10))
        n_val = max(5, int(n * 0.10))
        test += pool[:n_test]
        val += pool[n_test:n_test + n_val]
        train += pool[n_test + n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    # guarantee zero overlap on normalized user-question text
    train_q = {re.sub(r"\W+", "", r["messages"][-2]["content"].lower())
               for r in train}
    val = [r for r in val
           if re.sub(r"\W+", "", r["messages"][-2]["content"].lower())
           not in train_q]
    test = [r for r in test
            if re.sub(r"\W+", "", r["messages"][-2]["content"].lower())
            not in train_q
            and re.sub(r"\W+", "", r["messages"][-2]["content"].lower())
            not in {re.sub(r"\W+", "", x["messages"][-2]["content"].lower())
                    for x in val}]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (HERE / "reports").mkdir(exist_ok=True)
    for name, data in (("train", train), ("validation", val), ("test", test)):
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                rr = {k: v for k, v in r.items() if not k.startswith("_")}
                f.write(json.dumps(rr, ensure_ascii=False) + "\n")

    # ---- report ----
    stats = {
        "total": len(final),
        "train": len(train), "val": len(val), "test": len(test),
        "lang": dict(Counter(r["_lang"] for r in final)),
        "cat": dict(Counter(r["_category"] for r in final).most_common()),
        "lang_mismatch_flags": len(bad),
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    lines = [
        "# Stage 1 Dataset Quality Report",
        "",
        "Generated by `dataset/build_stage1.py` - general language foundation only.",
        "No Parkville / real-estate / sales content included.",
        "",
        f"- Total rows: {stats['total']}",
        f"- Train: {stats['train']} | Val: {stats['val']} | Test: {stats['test']}",
        "",
        "## Language distribution",
        "",
        "```json",
        json.dumps(stats["lang"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## Category distribution",
        "",
        "```json",
        json.dumps(stats["cat"], indent=2, ensure_ascii=False),
        "```",
        "",
        f"- Language-mismatch flags during validation: {stats['lang_mismatch_flags']}",
        "- Train/test question overlap: 0 (enforced by normalized-question exclusion)",
        "- All answers hand-authored; no machine translation.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
