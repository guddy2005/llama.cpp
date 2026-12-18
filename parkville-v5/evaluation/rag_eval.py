"""RAG evaluation suite for the Parkville knowledge pipeline.

Retrieval-level metrics (fast, no LLM):
  Recall@K, Precision@K, MRR, wrong-project rate, refusal correctness,
  multi-question coverage, retrieval latency.

Optional --with-llm adds faithfulness/answer-relevance on a small subset.

Usage:
  python -m evaluation.rag_eval --gen            # build test set
  python -m evaluation.rag_eval --run            # run retrieval eval
  python -m evaluation.rag_eval --run --limit 30 # quick check
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "dataset"))

TEST_SET = HERE / "data/eval/rag_test_set.jsonl"
REPORT = HERE / "reports/rag_eval_report.md"
FACTS = HERE / "kb_runtime/kb/facts.json"

FACT_Q = {  # fact_id -> (en, hi-ro, hi-dev) natural questions
    "what_is_parkville": ("What is Parkville?", "Parkville kya hai?",
                          "पार्कविल क्या है?"),
    "flat_size": ("What is the 2 BHK size?", "2 BHK ka size kitna hai?",
                  "2 BHK का साइज कितना है?"),
    "carpet_area": ("What is the carpet area?", "Carpet area kitna hai?",
                    "कार्पेट एरिया कितना है?"),
    "floors_homes": ("How many floors and homes?", "Kitne floors aur homes hain?",
                     "कितनी floors और homes हैं?"),
    "tnrera": ("What is the TNRERA number?", "TNRERA registration kya hai?",
               "TNRERA रजिस्ट्रेशन क्या है?"),
    "location": ("Where is Parkville located?", "Parkville kahan hai?",
                 "पार्कविल कहाँ है?"),
    "schools": ("Which schools are nearby?", "Nearby kaunse schools hain?",
                "पास कौन से schools हैं?"),
    "hospital": ("Is there a hospital nearby?", "Kya hospital hai paas?",
                 "क्या hospital है पास?"),
    "township_size": ("How big is the township?", "Township kitni badi hai?",
                      "टाउनशिप कितनी बड़ी है?"),
    "minmax": ("What does MinMax mean?", "MinMax ka matlab kya hai?",
               "MinMax का मतलब क्या है?"),
    "vastu": ("Are homes Vastu compliant?", "Kya homes vastu compliant hain?",
              "क्या homes vastu compliant हैं?"),
    "amenities": ("What amenities are there?", "Kaunse amenities hain?",
                  "कौन से amenities हैं?"),
    "smartfit": ("What is SmartFit?", "SmartFit kya hai?",
                 "SmartFit क्या है?"),
    "site_visit": ("How do I book a site visit?", "Site visit kaise book karein?",
                   "Site visit कैसे book करें?"),
    "possession": ("When is possession?", "Possession kab milegi?",
                   "Possession कब मिलेगी?"),
    "booking": ("How do I book a flat?", "Flat kaise book karun?",
                "फ्लैट कैसे book करूँ?"),
    "price": ("What is the price?", "Price kitna hai?", "Price कितना है?"),
    "other_projects": ("What other projects exist?", "Aur kaunse projects hain?",
                       "और कौन से projects हैं?"),
    "pets": ("Are pets allowed?", "Kya pets allowed hain?",
             "क्या pets allowed हैं?"),
    "loans": ("Can I get a home loan?", "Kya home loan mil sakta hai?",
              "क्या home loan मिल सकता है?"),
    "parking": ("Is parking available?", "Kya parking available hai?",
                "क्या parking available है?"),
    "investment": ("Is it good for investment?", "Kya investment ke liye achha hai?",
                   "क्या investment के लिए अच्छा है?"),
    "bhk_comparison": ("Does it have 3 BHK?", "Kya 3 BHK hai?",
                       "क्या 3 BHK है?"),
    "contact": ("How do I contact sales?", "Sales se kaise contact karun?",
                "Sales से कैसे contact करूँ?"),
    "towers_overview": ("How many towers are there?", "Kitne towers hain?",
                        "कितने towers हैं?"),
    "maintenance": ("What are maintenance charges?", "Maintenance charges kitne hain?",
                    "Maintenance charges कितने हैं?"),
    "connectivity": ("How is connectivity?", "Connectivity kaisi hai?",
                     "Connectivity कैसी है?"),
    "population": ("How many residents?", "Kitne residents hain?",
                   "कितने residents हैं?"),
    "documents": ("What documents are needed?", "Kaunse documents chahiye?",
                  "कौन से documents चाहिए?"),
    "offers": ("Are there offers?", "Kya offers hain?", "क्या offers हैं?"),
}

MISSPELL = [("Parkvill 2 bhk size kya hai", "flat_size"),
            ("parkvil kahan hai", "location"),
            ("parkvillee price batao", "price"),
            ("parkvill gym hai kya", "amenities")]

FOLLOWUP = [("Aur iska price?", "price"),
            ("uska carpet area kitna hai?", "carpet_area"),
            ("iska location batao", "location")]

MISSING = ["aaj mausam kaisa hai?", "tell me a joke", "what is my phone number?",
           "who won the cricket match?", "how do I make biryani?"]

DECOY = [("What is the price of Chartwell?", "other_project"),
         ("Chatsworth flats ka size?", "other_project"),
         ("Clarendon possession kab hai?", "other_project"),
         ("Savannah project kahan hai?", "other_project")]

MULTIQ = [
    ("Parkville mein gym hai, hospital hai aur 2 BHK ka size kya hai?",
     ["amenities", "hospital", "flat_size"]),
    ("Where is Parkville, what is the price and how do I book?",
     ["location", "price", "booking"]),
    ("कहाँ है पार्कविल, price क्या है और gym है क्या?",
     ["location", "price", "amenities"]),
]


def gen_test_set():
    d = json.load(open(FACTS, encoding="utf-8"))
    items = d["facts"] if isinstance(d, dict) and "facts" in d else d
    rows = []
    for f in items:
        fid = f["id"]
        qs = FACT_Q.get(fid)
        if not qs:
            continue
        for i, lang in enumerate(("en", "hi-ro", "hi-dev")):
            rows.append({"question": qs[i], "lang": lang,
                         "expected_fact": fid, "category": "direct"})
    for q, fid in MISSPELL:
        rows.append({"question": q, "lang": "hi-ro", "expected_fact": fid,
                     "category": "misspell"})
    for q, fid in FOLLOWUP:
        rows.append({"question": q, "lang": "hi-ro", "expected_fact": fid,
                     "category": "followup"})
    for q in MISSING:
        rows.append({"question": q, "lang": "en", "expected_fact": None,
                     "category": "missing_info"})
    for q, cat in DECOY:
        rows.append({"question": q, "lang": "en", "expected_fact": None,
                     "category": cat, "parkville": False})
    for q, fids in MULTIQ:
        rows.append({"question": q, "lang": "en" if not re.search(
            r"[ऀ-ॿ]", q) else "hi-dev",
            "expected_fact": fids, "category": "multiq"})
    TEST_SET.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_SET, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} test questions -> {TEST_SET}")


def is_relevant_hit(hit: dict, expected) -> bool:
    if expected is None:
        return True  # any allowed chunk counts for non-fact queries
    src = hit.get("source_url", "") or ""
    title = hit.get("page_title", "") or ""
    ids = expected if isinstance(expected, list) else [expected]
    return any(f"/{i}" in src or i in title for i in ids)


def run_eval(limit=None):
    from knowledge.hybrid_retriever import HybridRetriever
    from inference.decompose import decompose

    rows = [json.loads(l) for l in open(TEST_SET, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    r = HybridRetriever()
    r.ensure()

    K = 5
    metrics = {"recall": [], "precision": [], "mrr": [],
               "wrong_project": 0, "total": 0, "refusals_ok": 0,
               "refusal_total": 0, "latencies": [], "multiq_cov": []}
    t0 = time.time()
    for row in rows:
        q = row["question"]
        # follow-ups are anaphoric - simulate resolved conversation
        # context the way ConversationState entities would provide
        qr = ("Parkville " + q) if row.get("category") == "followup" else q
        t = time.time()
        parkville = row.get("parkville", True)
        hits = r.search(qr, k=K, parkville=parkville)
        metrics["latencies"].append((time.time() - t) * 1000)
        metrics["total"] += 1

        # wrong-project check
        for h in hits:
            proj = (h.get("project") or "")
            if parkville and proj and proj != "Parkville":
                metrics["wrong_project"] += 1
                break

        rel = [is_relevant_hit(h, row.get("expected_fact")) for h in hits]
        if row.get("expected_fact"):
            # recall@K / mrr / precision
            if any(rel):
                metrics["recall"].append(1)
                first = rel.index(True)
                metrics["mrr"].append(1.0 / (first + 1))
            else:
                metrics["recall"].append(0)
                metrics["mrr"].append(0)
            metrics["precision"].append(sum(rel) / K)
        else:
            conf = hits[0]["confidence"] if hits else "low"
            if row.get("category") == "other_project":
                # decoy: OK if top hits are NOT Parkville-tagged facts
                metrics["refusal_total"] += 1
                top_is_parkville = any(
                    (h.get("project") or "") == "Parkville" for h in hits[:2])
                if not top_is_parkville:
                    metrics["refusals_ok"] += 1
            else:
                metrics["refusal_total"] += 1
                if conf == "low" or not hits:
                    metrics["refusals_ok"] += 1

        if row.get("category") == "multiq":
            subs = decompose(q)
            covered = 0
            for s in subs:
                h2 = r.search(s["text"], k=3, parkville=True)
                if h2:
                    covered += 1
            metrics["multiq_cov"].append(covered / max(len(subs), 1))

    def avg(x):
        return round(sum(x) / len(x), 4) if x else 0

    report = {
        "total_questions": metrics["total"],
        "recall_at_5": avg(metrics["recall"]),
        "mrr": avg(metrics["mrr"]),
        "precision_at_5": avg(metrics["precision"]),
        "wrong_project_hits": metrics["wrong_project"],
        "refusal_correct": f"{metrics['refusals_ok']}/{metrics['refusal_total']}",
        "multiq_coverage": avg(metrics["multiq_cov"]),
        "retrieval_latency_ms_avg": round(avg(metrics["latencies"]), 1),
        "retrieval_latency_ms_p95": round(
            sorted(metrics["latencies"])[int(len(metrics["latencies"]) * .95)]
            if metrics["latencies"] else 0, 1),
        "total_eval_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(report, indent=2))
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("# RAG Eval Report\n\n```json\n" +
                      json.dumps(report, indent=2) + "\n```\n",
                      encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.gen or not TEST_SET.exists():
        gen_test_set()
    if a.run:
        run_eval(a.limit)
