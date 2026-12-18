"""Sitemap discovery for houseofhiranandani.com.

Fetches robots.txt -> sitemap URLs -> parses <urlset>/<sitemapindex>.
Stdlib only.
"""
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = {"User-Agent": "parkville-kb-bot/1.0 (+research; respects robots.txt)"}


def fetch_robots_sitemaps(base: str) -> list[str]:
    """Return sitemap URLs declared in robots.txt (empty list if none)."""
    try:
        robots = urllib.request.urlopen(
            urllib.request.Request(base.rstrip("/") + "/robots.txt", headers=UA),
            timeout=20).read().decode("utf-8", "replace")
    except Exception:
        return []
    return re.findall(r"(?im)^sitemap:\s*(\S+)", robots)


def fetch_url(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_sitemap(xml_bytes: bytes) -> tuple[list[str], list[str]]:
    """Return (page_urls, child_sitemaps)."""
    urls, sitemaps = [], []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return urls, sitemaps
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    for loc in root.iter("{http://www.sitemaps.org/schemas/sitemap/0.9}loc"):
        u = (loc.text or "").strip()
        if not u:
            continue
        if u.endswith(".xml") or "sitemap" in urllib.parse.urlparse(u).path.lower():
            sitemaps.append(u)
        else:
            urls.append(u)
    if not urls and not sitemaps:  # no namespace variant
        for loc in root.iter("loc"):
            u = (loc.text or "").strip()
            if u:
                urls.append(u)
    return urls, sitemaps


def discover(base: str, max_sitemaps: int = 20) -> list[str]:
    """Collect all page URLs from all reachable sitemaps."""
    seeds = fetch_robots_sitemaps(base) or [base.rstrip("/") + "/sitemap.xml"]
    all_urls: list[str] = []
    queue = list(seeds)
    seen_sm = set()
    while queue and len(seen_sm) < max_sitemaps:
        sm = queue.pop(0)
        if sm in seen_sm:
            continue
        seen_sm.add(sm)
        try:
            data = fetch_url(sm)
        except Exception:
            continue
        urls, children = parse_sitemap(data)
        all_urls.extend(urls)
        queue.extend(children)
    # de-dupe preserving order
    return list(dict.fromkeys(all_urls))
