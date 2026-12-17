"""Build/verify the knowledge base from scraped site data.

For every fact in kb/facts.json, extracts anchor tokens (numbers, proper
nouns, ALLCAPS codes like TNRERA) from its answers and checks whether they
still appear in scraped_facts.json. Facts with weak evidence are flagged
so a human can update them - no retraining needed, KB is just JSON.

Usage:
    python build_kb.py                 # verify against existing scraped_facts.json
    python build_kb.py --url URL       # scrape first, then verify
    python build_kb.py --report        # print report only, do not write
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
FACTS = HERE / "kb" / "facts.json"
SCRAPED = HERE / "scraped_facts.json"

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# tokens that count as evidence anchors: numbers, ALLCAPS codes, Capitalized words
ANCHOR = re.compile(r"\b(?:\d[\d.,]*|[A-Z]{2,}[A-Z0-9/]*|[A-Z][a-z]{2,})\b")


def anchors_for(fact):
    text = " ".join(fact["answers"].values())
    return {a.lower() for a in ANCHOR.findall(text)
            if a.lower() not in {"yes", "the", "and", "for", "with", "our"}}


def load_corpus():
    if not SCRAPED.exists():
        return ""
    data = json.loads(SCRAPED.read_text(encoding="utf-8"))
    return " ".join(d["text"] for d in data).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SITE_URL"),
                    help="scrape this URL first (defaults to $SITE_URL)")
    ap.add_argument("--report", action="store_true", help="do not write facts.json")
    args = ap.parse_args()

    url_explicit = "--url" in sys.argv
    if args.url and (url_explicit or not SCRAPED.exists()):
        r = subprocess.run([sys.executable, str(HERE / "scrape.py"),
                            "--url", args.url], cwd=HERE)
        if r.returncode != 0:
            return r.returncode

    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    corpus = load_corpus()
    today = date.today().isoformat()

    print(f"KB verify: {len(facts)} facts | corpus {'loaded' if corpus else 'MISSING (run scrape.py)'}")
    weak = []
    for f in facts:
        anchors = anchors_for(f)
        if not anchors or not corpus:
            f["verified"] = None
            f["checked"] = today
            continue
        found = {a for a in anchors if a in corpus}
        score = len(found) / len(anchors)
        f["verified"] = score >= 0.5
        f["checked"] = today
        status = "OK " if f["verified"] else "WEAK"
        print(f"  [{status}] {f['id']}: {len(found)}/{len(anchors)} anchors "
              f"({', '.join(sorted(anchors - found)) or 'all found'})")
        if not f["verified"]:
            weak.append(f["id"])

    if not args.report:
        FACTS.write_text(json.dumps(facts, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        print(f"  wrote {FACTS} ({len(facts)} facts, {len(weak)} weak)")
    else:
        print("  report only - facts.json unchanged")

    if weak:
        print("Weak facts need manual review (site content may have changed):")
        for w in weak:
            print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
