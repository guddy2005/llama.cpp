"""Scrape a website and collect keyword-matched fact sentences.

Saves raw page text to scraped_text/ and candidate fact sentences to
scraped_facts.json. Facts are NOT trusted until build_dataset.py whitelists
them into the training dataset.

Usage:
    python scrape.py                          # default Parkville/Hiranandani seeds
    python scrape.py --url https://example.com/page
    python scrape.py --url URL --max-pages 40 --keywords "parkville|oragadam"
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import lxml.html

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUT = Path(__file__).parent / "scraped_text"
OUT.mkdir(exist_ok=True)

DEFAULT_BASE = "https://www.hiranandanicommunities.com"
DEFAULT_SEEDS = [
    "/projects/chennai-oragadam/hiranandani-parks/parkville-2-bhk-apartments",
    "/projects/chennai-oragadam/hiranandani-parks",
    "/projects/chennai-oragadam",
]

DEFAULT_KEYWORDS = (
    r"parkville|oragadam|hiranandani parks|smartfit|minmax|vastu|"
    r"orchids|thriveni|parvathy|golf|club de royale|amenit|possession|"
    r"2\s?bhk|3\s?bhk|plot|school|hospital"
)

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
})
TIMEOUT = 20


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("SITE_URL"),
                    help="seed URL to crawl (same-domain links followed); "
                         "defaults to $SITE_URL")
    ap.add_argument("--max-pages", type=int,
                    default=int(os.environ.get("MAX_PAGES", "25")))
    ap.add_argument("--keywords", default=DEFAULT_KEYWORDS,
                    help="regex for fact sentences and link priority")
    args = ap.parse_args()

    kw = re.compile(args.keywords, re.IGNORECASE)
    link_kw = re.compile(args.keywords, re.IGNORECASE)

    if args.url:
        seed = args.url
        host = urlparse(seed).netloc
        base = f"{urlparse(seed).scheme}://{host}"
        queue = [seed]
    else:
        host = "hiranandanicommunities.com"
        base = DEFAULT_BASE
        queue = [base + "/"] + [base + s for s in DEFAULT_SEEDS]

    def same_site(url):
        return urlparse(url).netloc == host or urlparse(url).netloc.endswith("." + host)

    print(f"STEP 1/5: scrape {base}")
    seen, pages = set(), []
    extra_links = []

    while (queue or extra_links) and len(pages) < args.max_pages:
        url = queue.pop(0) if queue else extra_links.pop(0)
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

        try:
            doc = lxml.html.fromstring(html)
        except Exception:
            doc = None
        if doc is not None:
            for a in doc.xpath("//a[@href]"):
                href = urljoin(url, a.get("href")).split("#")[0]
                if href in seen or not same_site(href):
                    continue
                # keyword-matching links go first, others are fallback
                (queue if link_kw.search(href) else extra_links).append(href)
        time.sleep(0.4)

    # collect keyword-matched sentences as candidate facts
    facts = []
    for f in OUT.glob("*.txt"):
        for ln in f.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if 20 < len(ln) < 400 and kw.search(ln):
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
