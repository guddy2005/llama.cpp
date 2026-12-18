"""HTML -> clean structured content. Removes nav/boilerplate, keeps
meaningful text blocks. Uses BeautifulSoup.
"""
import re
from bs4 import BeautifulSoup

BOILERPLATE_TAGS = ["script", "style", "noscript", "svg", "iframe",
                    "header", "footer", "nav", "form", "button"]
BOILERPLATE_CLASSES = re.compile(
    r"(menu|nav|footer|header|cookie|popup|modal|slider|breadcrumb|"
    r"social|share|widget|banner|ticker|marquee)", re.I)


def clean_html(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()
    for el in soup.find_all(class_=BOILERPLATE_CLASSES):
        el.decompose()

    # main content preference
    main = (soup.find("main") or soup.find("article") or
            soup.find(attrs={"role": "main"}) or soup.body or soup)

    blocks: list[str] = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th"]):
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(text) < 25:          # drop crumbs/icons
            continue
        if el.name.startswith("h"):
            text = "# " * (int(el.name[1])) + text
        blocks.append(text)

    # de-dupe consecutive repeats (mega-menus often survive as <li>)
    out, prev = [], ""
    for b in blocks:
        if b != prev:
            out.append(b)
        prev = b
    content = "\n".join(out)
    return {"title": title, "content": content, "text_len": len(content)}
