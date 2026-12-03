"""Sales engine: approved-script-driven conversation guidance.

Translates the telemarketing script (config/sales_script.json) into
structured guidance the orchestrator can inject into the response
prompt. Detection is deterministic (regex over the script's own signal
phrases) so it works in Hinglish without an LLM call.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT_PATH = BASE_DIR / "config" / "sales_script.json"

# Signal types checked in priority order: objections and logistics
# beats interest, interest beats generic discovery.
_SIGNAL_ORDER = (
    "not_interested",
    "busy",
    "wants_callback",
    "send_details",
    "price_objection",
    "hesitation",
    "visit_interest",
)

QUESTION_INTENTS = {
    "ask_price": r"\b(price|cost|kitna|kitne|kitni|rate|rates|pricing|dama|keemat|कीमत|दाम)\w*\b",
    "ask_location": r"\b(where|location|kahan|kidhar|address|area|pata|distance|reach|कहाँ|पता)\w*\b",
    "ask_amenities": r"(amenit\w*|facilit\w*|club\w*|gym\w*|pool\w*|swim\w*|games?\b|play area|sports?\w*|golf|garden\w*|clubhouse|सुविधा\w*|अमेनिटी\w*|जिम|पूल)",
    "ask_schools": r"(school\w*|college\w*|education|curriculum|cbse|orchids|thriveni|स्कूल\w*|कॉलेज\w*)",
    "ask_hospital": r"(hospital\w*|clinic\w*|doctor\w*|medical|healthcare|parvathy|अस्पताल\w*|क्लिनिक\w*|डॉक्टर\w*)",
    "ask_booking": r"\b(book\w*|booking\w*|reserve\w*|reservation\w*|site visit|visit\w*|tour\w*|appointment\w*|register\w*|बुकिंग\w*|बुक\w*|विज़िट|टूर)",
    "ask_investment": r"\b(invest\w*|investment|roi|returns?|appreciation|rental|yield|good buy|निवेश|रिटर्न|यील्ड|किराया)\w*\b",
    "ask_size": r"(size|sq\s?ft|sqft|carpet|saleable|how big|1070|कितना बड़ा|स्क्वायर)",
    "ask_vastu": r"\b(vastu|वास्तु)\w*\b",
    "ask_project_status": r"\b(phase|possession|ready|rera|construction|status|launch|प्रोजेक्शन|पज़ेशन|रेरा|फेज)\w*\b",
    "ask_minmax": r"\b(minmax|min max|philosophy|smartfit|smart fit|design|मिनमैक्स|स्मार्टफिट)\w*\b",
}


@dataclass(frozen=True)
class SalesSignal:
    name: str
    guidance: str


class SalesEngine:
    """Loads the script and maps customer signals to guidance."""

    def __init__(self, script_path: str | Path = DEFAULT_SCRIPT_PATH):
        with open(script_path, "r", encoding="utf-8") as f:
            self.script = json.load(f)
        self._compiled = {
            name: [re.compile(p, re.IGNORECASE) for p in cfg["patterns"]]
            for name, cfg in self.script["signals"].items()
        }
    self._compiled.update({
            "question_intent": {
                intent: re.compile(pat, re.IGNORECASE)
                for intent, pat in QUESTION_INTENTS.items()
            }
        })

    def detect_signal(self, text: str) -> SalesSignal | None:
        """Return the highest-priority script signal in the message."""
        lowered = text.lower()
        for name in _SIGNAL_ORDER:
            for pat in self._compiled.get(name, []):
                if pat.search(lowered):
                    return SalesSignal(
                        name=name,
                        guidance=self.script["signals"][name]["guidance"])
        return None

    def detect_question_intent(self, text: str) -> str | None:
        """Best matching knowledge-base question category, if any."""
        best, best_len = None, -1
        for intent, pat in self._compiled["question_intent"].items():
            m = pat.search(text.lower())
            if m and len(m.group(0)) > best_len:
                best, best_len = intent, len(m.group(0))
        return best

    def stage_guidance(self, stage: str) -> str:
        return self.script.get("stages", {}).get(stage, "")

    def guidance_for(self, signal: SalesSignal | None,
                     stage: str = "discovery") -> str:
        """Compose the guidance block injected into the prompt."""
        parts = [self.script.get("objective", "")]
        stage_text = self.stage_guidance(stage)
        if stage_text:
            parts.append(f"Current stage ({stage}): {stage_text}")
        if signal is not None:
            parts.append(f"Customer signal ({signal.name}): {signal.guidance}")
        parts.extend(f"Rule: {r}" for r in self.script.get("rules", []))
        return "\n".join(p for p in parts if p)

    def verified_claims(self) -> str:
        return "\n".join(f"- {c}" for c in self.script.get("verified_claims", []))
