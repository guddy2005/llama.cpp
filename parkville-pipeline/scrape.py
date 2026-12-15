"""Scrape houseofhiranandani.com pages related to Parkville / Oragadam / Hiranandani Parks.

Saves raw page text to scraped_text/ and keyword-matched fact sentences to scraped_facts.json.
Only text is saved - no facts are trusted until build_dataset.py whitelists them.
"""
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import lxml.html

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "https://www.hiranandanicommunities.com"
ALLOWED_HOSTS = ("hiranandanicommunities.com", "houseofhiranandani.com")
OUT = Path(__file__).parent / "scraped_text"
OUT.mkdir(exist_ok=True)

KEYWORDS = re.compile(
    r"parkville|oragadam|hiranandani parks|smartfit|minmax|vastu|"
    r"orchids|thriveni|parvathy|golf|club de royale|amenit|possession|"
    r"2\s?bhk|3\s?bhk|plot|school|hospital",
    re.IGNORECASE,
)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
})
TIMEOUT = 20
MAX_PAGES = 25


def fetch(url):
    try:
        r = SESSION.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        return r.text
    except Exception as e:
        print(f"  [skip] {url} -> {e}")
        return None


def page_text(html):
    try:
        doc = lxml.html.fromstring(html)
    except Exception:
        return ""
    for bad in doc.xpath("//script|//style|//noscript|//svg"):
        bad.drop_tree()
    # one line per block element so sentences stay short enough to filter
    lines = []
    for el in doc.xpath("//p|//li|//h1|//h2|//h3|//h4|//h5|//h6|//td|//th|//figcaption|//div[not(*)]"):
        t = " ".join(el.text_content().split())
        if t:
            lines.append(t)
    if not lines:
        lines = [" ".join(x.split()) for x in doc.text_content().splitlines()]
    return "\n".join(ln for ln in lines if ln)


def same_site(url):
    return any(urlparse(url).netloc.endswith(h) for h in ALLOWED_HOSTS)


def main():
    print("STEP 1/4: scrape houseofhiranandani.com")
    seen, queue, pages = set(), [BASE + "/"], []

    # Parkville / Hiranandani Parks / Oragadam seeds on hiranandanicommunities.com
    for seed in [
        "/projects/chennai-oragadam/hiranandani-parks/parkville-2-bhk-apartments",
        "/projects/chennai-oragadam/hiranandani-parks",
        "/projects/chennai-oragadam",
    ]:
        queue.append(BASE + seed)

    # seed with homepage, then discover keyword-matching links breadth-first
    while queue and len(pages) < MAX_PAGES:
        url = queue.pop(0)
        if url in seen or not same_site(url):
            continue
        seen.add(url)
        html = fetch(url)
        if not html:
            continue
        pages.append(url)
        name = re.sub(r"[^a-z0-9]+", "_", urlparse(url).path.strip("/") or "home")[:80]
        (OUT / f"{name}.txt").write_text(page_text(html), encoding="utf-8")
        print(f"  fetched {url} -> {name}.txt")

        # discover more Parkville/Parks/Oragadam links on every page
        try:
            doc = lxml.html.fromstring(html)
        except Exception:
            doc = None
        if doc is not None:
            for a in doc.xpath("//a[@href]"):
                href = urljoin(url, a.get("href")).split("#")[0]
                if (same_site(href) and href not in seen
                        and re.search(r"parkville|oragadam|hiranandani-parks|parks", href, re.I)):
                    queue.append(href)
        time.sleep(0.4)

    # collect keyword-matched sentences as candidate facts
    facts = []
    for f in OUT.glob("*.txt"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if 20 < len(ln) < 400 and KEYWORDS.search(ln):
                facts.append({"source": f.name, "text": ln})

    # dedupe identical sentences
    uniq, seen_txt = [], set()
    for f_ in facts:
        if f_["text"] not in seen_txt:
            seen_txt.add(f_["text"])
            uniq.append(f_)

    (Path(__file__).parent / "scraped_facts.json").write_text(
        json.dumps(uniq, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  pages fetched: {len(pages)}")
    print(f"  candidate fact sentences: {len(uniq)} -> scraped_facts.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
