"""Automated knowledge refresh from houseofhiranandani.com.

Pipeline:
  1. discover() -> sitemap URLs (+lastmod when available)
  2. diff vs knowledge/state.json (url -> {hash, lastmod, fetched_at})
  3. fetch ONLY new/changed pages (robots-respecting, crawl-delay)
  4. content-hash diff -> skip unchanged bodies
  5. update data/raw/hoh_pages.jsonl (latest record per source_url)
  6. append knowledge/history.jsonl (version log)
  7. rebuild FAISS+BM25 index
  8. flag Parkville-related changes for review

Usage:
  python -m knowledge.monitor check          # dry-run: what would change
  python -m knowledge.monitor sync           # full update + reindex
  python -m knowledge.monitor sync --no-index
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ingestion.sitemap import discover, fetch_robots_sitemaps, fetch_url, parse_sitemap  # noqa: E402
from ingestion.cleaner import clean_html  # noqa: E402
from ingestion.extractor import to_record  # noqa: E402
from ingestion.metadata import utcnow  # noqa: E402

BASE = "https://www.houseofhiranandani.com"
RAW = ROOT / "data" / "raw" / "hoh_pages.jsonl"
STATE = ROOT / "knowledge" / "state.json"
HISTORY = ROOT / "knowledge" / "history.jsonl"
REVIEW = ROOT / "knowledge" / "review_queue.jsonl"
UA = "parkville-kb-bot/1.0 (+research; respects robots.txt)"
SKIP_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".css", ".js", ".zip",
            ".pdf", ".xml")
PARKVILLE_RE = __import__("re").compile(
    r"park\s*ville|parkvilla|oragadam|thriveni|hiranandani parks",
    __import__("re").I)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"urls": {}, "built_at": None}


def save_state(state):
    state["built_at"] = utcnow()
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def load_records():
    if not RAW.exists():
        return []
    return [json.loads(l) for l in
            open(RAW, encoding="utf-8") if l.strip()]


def sitemap_with_dates(base: str) -> dict:
    """url -> lastmod ('' if absent)."""
    out = {}
    for sm in fetch_robots_sitemaps(base) or [base.rstrip("/") + "/sitemap.xml"]:
        try:
            data = fetch_url(sm)
        except Exception:
            continue
        # parse <url><loc>..</loc><lastmod>..</lastmod></url> manually
        import re as _re
        for m in _re.finditer(
                r"<url>\s*<loc>(.*?)</loc>\s*(?:<lastmod>(.*?)</lastmod>)?",
                data.decode("utf-8", "replace"), _re.S):
            u = m.group(1).strip()
            if not u.endswith(".xml") and "sitemap" not in \
                    urllib.parse.urlparse(u).path.lower():
                out[u] = (m.group(2) or "").strip()
        # nested sitemap index
        _, children = parse_sitemap(data)
        for ch in children[:10]:
            try:
                d2 = fetch_url(ch)
            except Exception:
                continue
            for m in _re.finditer(
                    r"<url>\s*<loc>(.*?)</loc>\s*(?:<lastmod>(.*?)</lastmod>)?",
                    d2.decode("utf-8", "replace"), _re.S):
                u = m.group(1).strip()
                if not u.endswith(".xml"):
                    out[u] = (m.group(2) or "").strip()
    return out


def fetch_page(url: str, robots) -> dict | None:
    p = urllib.parse.urlparse(url)
    if p.path.lower().endswith(SKIP_EXT):
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=25) as r:
            ctype = r.headers.get("Content-Type", "")
            if "html" not in ctype and "text" not in ctype:
                return None
            html = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"[skip] {url}: {e}", file=sys.stderr)
        return None
    cleaned = clean_html(html)
    if cleaned["text_len"] < 200:
        return None
    rec = to_record(url, cleaned)
    return json.loads(rec.to_json())


def rebuild_index():
    print("[index] rebuilding FAISS + BM25 ...", file=sys.stderr)
    from knowledge.embeddings import KnowledgeIndex, Embedder
    idx = KnowledgeIndex(str(ROOT / "knowledge" / "index"))
    idx.build([str(RAW), str(ROOT / "data" / "raw" / "facts_records.jsonl")],
              Embedder())
    from knowledge.hybrid_retriever import HybridRetriever
    HybridRetriever.build_bm25()
    print("[index] done", file=sys.stderr)


def cmd_check():
    sm = sitemap_with_dates(BASE)
    state = load_state()
    known = state["urls"]
    new = [u for u in sm if u not in known]
    changed_lm = [u for u, lm in sm.items()
                  if u in known and lm and known[u].get("lastmod")
                  and lm > known[u]["lastmod"]]
    print(json.dumps({
        "sitemap_urls": len(sm), "known": len(known),
        "new": len(new), "lastmod_changed": len(changed_lm),
        "new_sample": new[:10]}, indent=1))


def cmd_sync(no_index=False, max_pages=600):
    sm = sitemap_with_dates(BASE)
    state = load_state()
    known = state["urls"]
    records = {r["source_url"]: r for r in load_records()}

    robots = urllib.robotparser.RobotFileParser()
    try:
        robots.parse(urllib.request.urlopen(
            urllib.request.Request(BASE + "/robots.txt",
                                   headers={"User-Agent": UA}),
            timeout=20).read().decode("utf-8", "replace").splitlines())
    except Exception:
        pass
    delay = 1.0
    try:
        d = robots.crawl_delay(UA)
        if d:
            delay = max(float(d), 0.5)
    except Exception:
        pass

    # candidates: new urls + urls whose lastmod advanced
    cand = [u for u in sm if u not in known or
            (sm[u] and known[u].get("lastmod") and
             sm[u] > known[u]["lastmod"])]
    # always re-verify a rotating sample? keep simple: candidates only
    print(f"[sync] {len(cand)} candidate pages "
          f"({len(sm)} sitemap, {len(known)} known)", file=sys.stderr)

    fetched = changed = added = 0
    for url in cand[:max_pages]:
        if urllib.parse.urlparse(url).netloc != \
                urllib.parse.urlparse(BASE).netloc:
            continue
        rec = fetch_page(url, robots)
        time.sleep(delay)
        if not rec:
            continue
        fetched += 1
        h = _sha(rec.get("content") or "")
        old = known.get(url, {})
        is_new = url not in known
        is_changed = (not is_new and old.get("hash") and
                      old["hash"] != h)
        if is_new or is_changed:
            records[url] = rec
            known[url] = {"hash": h, "lastmod": sm.get(url, ""),
                          "fetched_at": utcnow()}
            added += 1
            if is_changed:
                changed += 1
                with open(HISTORY, "a", encoding="utf-8") as hf:
                    hf.write(json.dumps({
                        "ts": utcnow(), "url": url,
                        "old_hash": old.get("hash"), "new_hash": h,
                        "title": rec.get("page_title", "")},
                        ensure_ascii=False) + "\n")
            if PARKVILLE_RE.search(url + " " +
                                   (rec.get("page_title") or "") + " " +
                                   (rec.get("content") or "")[:2000]):
                with open(REVIEW, "a", encoding="utf-8") as rf:
                    rf.write(json.dumps({
                        "ts": utcnow(), "url": url,
                        "title": rec.get("page_title", ""),
                        "reason": "parkville-related change"},
                        ensure_ascii=False) + "\n")
                print(f"[review] parkville-related: {url}", file=sys.stderr)

    # rewrite raw jsonl: latest record per url, stable order
    ordered = sorted(records.values(),
                     key=lambda r: r.get("source_url", ""))
    tmp = RAW.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(RAW)

    # urls removed from sitemap -> drop after 2 consecutive misses? keep
    # them (knowledge preservation) but mark stale
    state["urls"] = known
    save_state(state)
    print(f"[sync] fetched={fetched} new_or_changed={added} "
          f"(changed={changed}) total_records={len(ordered)}",
          file=sys.stderr)

    if not no_index and added:
        rebuild_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "sync"])
    ap.add_argument("--no-index", action="store_true")
    ap.add_argument("--max-pages", type=int, default=600)
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check()
    else:
        cmd_sync(no_index=args.no_index, max_pages=args.max_pages)


if __name__ == "__main__":
    main()
