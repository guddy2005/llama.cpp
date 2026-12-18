"""Same-domain BFS crawler. Respects robots.txt and crawl-delay.
Saves KnowledgeRecord JSONL to data/raw/.

Usage:
    python -m ingestion.crawler --base https://www.houseofhiranandani.com \
        --out ../data/raw/hoh_pages.jsonl --max-pages 500
"""
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

from .cleaner import clean_html
from .extractor import to_record
from .metadata import utcnow

UA = "parkville-kb-bot/1.0 (+research; respects robots.txt)"
SKIP_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".css", ".js", ".zip",
            ".pdf")  # pdf handled later via separate extractor


def allowed(robots: urllib.robotparser.RobotFileParser, url: str) -> bool:
    try:
        return robots.can_fetch(UA, url)
    except Exception:
        return True


def crawl_delay(robots) -> float:
    try:
        d = robots.crawl_delay(UA)
        return float(d) if d else 1.0
    except Exception:
        return 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=500)
    ap.add_argument("--from-sitemap", action="store_true")
    args = ap.parse_args()

    base = args.base.rstrip("/")
    host = urllib.parse.urlparse(base).netloc
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # seed URLs
    if args.from_sitemap:
        from .sitemap import discover
        seeds = discover(base)
        print(f"[sitemap] {len(seeds)} urls discovered", file=sys.stderr)
    else:
        seeds = [base + "/"]

    robots = urllib.robotparser.RobotFileParser()
    try:
        req = urllib.request.Request(base + "/robots.txt",
                                     headers={"User-Agent": UA})
        robots_txt = urllib.request.urlopen(req, timeout=20).read().decode(
            "utf-8", "replace")
        robots.parse(robots_txt.splitlines())
    except Exception:
        pass  # no robots.txt -> allow all
    delay = max(crawl_delay(robots), 0.5)

    visited: set[str] = set()
    queue = list(seeds)
    n = 0
    t0 = time.time()

    with open(out, "w", encoding="utf-8") as f:
        while queue and n < args.max_pages:
            url = queue.pop(0)
            url = urllib.parse.urldefrag(url)[0]
            p = urllib.parse.urlparse(url)
            if p.netloc != host or url in visited:
                continue
            if p.path.lower().endswith(SKIP_EXT):
                continue
            if not allowed(robots, url):
                continue
            visited.add(url)

            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=25) as r:
                    ctype = r.headers.get("Content-Type", "")
                    if "html" not in ctype and "text" not in ctype:
                        continue
                    html = r.read().decode("utf-8", "replace")
            except Exception as e:
                print(f"[skip] {url}: {e}", file=sys.stderr)
                time.sleep(delay)
                continue

            cleaned = clean_html(html)
            if cleaned["text_len"] < 200:
                time.sleep(delay)
                continue

            rec = to_record(url, cleaned)
            f.write(rec.to_json() + "\n")
            f.flush()
            n += 1
            print(f"[{n}] {rec.category:10s} {rec.project or '-':20s} "
                  f"{url}", file=sys.stderr)

            # enqueue same-domain links
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "lxml")
            for a in soup.find_all("a", href=True):
                link = urllib.parse.urljoin(url, a["href"])
                link = urllib.parse.urldefrag(link)[0]
                lp = urllib.parse.urlparse(link)
                if lp.netloc == host and link not in visited \
                        and not lp.path.lower().endswith(SKIP_EXT):
                    queue.append(link)

            time.sleep(delay)

    meta = {"fetched_at": utcnow(), "pages": n,
            "elapsed_s": round(time.time() - t0, 1), "source": base}
    with open(out.with_suffix(".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {n} pages -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
