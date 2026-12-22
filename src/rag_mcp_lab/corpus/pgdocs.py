"""Parse the PostgreSQL 19 HTML documentation into pages and heading sections.

Navigation, tables of contents and footnotes are removed; the text is split on h1–h4 headings so every
section keeps its heading path ("Page > Section"). Run ``rag-mcp-lab fetch-docs`` first.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TypedDict

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from rag_mcp_lab import config
from rag_mcp_lab.text import norm

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

MARK = "\u0000H\u0000"  # private marker that replaces headings before the text is split
NOTE_BOXES = "div.note, div.warning, div.tip, div.caution, div.important"


class Page(TypedDict):
    """One HTML page: file name, page title and its (heading, paragraphs) sections."""

    file: str
    title: str
    sections: list[tuple[str, list[str]]]


def head_text(s: str) -> str:
    """Clean heading text: normalise spaces and drop the trailing '#' anchor sign."""
    return norm(s).rstrip("#").strip()


def parse_page(path: Path, paragraphs: bool = False) -> Page:
    """Read one HTML page into sections.

    ``paragraphs=False`` (Part 1) splits on the line breaks of the HTML source, so a long paragraph becomes
    several lines. ``paragraphs=True`` (Part 2 onwards) joins the lines inside a paragraph, makes every
    paragraph, list item and table row one element, separates table cells with " | " and keeps each
    ``<pre>`` block as one element whose lines are joined with " ⏎ ".
    """
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    title = head_text(soup.title.get_text()) if soup.title else path.stem
    body = soup.body
    for sel in ("div.navheader", "div.navfooter", "div.toc", "div.footnotes"):
        for n in body.select(sel):
            n.decompose()
    if paragraphs:
        for t in body.find_all(string=True):
            if not t.find_parent("pre") and "\n" in t:
                t.replace_with(t.replace("\n", " "))
        for box in body.select(NOTE_BOXES):
            # A note box title is not a section heading: keep it as plain text.
            for h in box.find_all(["h1", "h2", "h3", "h4"]):
                h.replace_with(f"\n{head_text(h.get_text())}: ")
        for td in body.find_all(["td", "th"]):
            # Without a separator the text of two cells sticks together ("relation size32 TB").
            td.append(" | ")
        for pre in body.find_all("pre"):
            lines = (x.rstrip() for x in pre.get_text().split("\n") if x.strip())
            pre.replace_with("\n" + " ⏎ ".join(lines) + "\n")
    for h in body.find_all(["h1", "h2", "h3", "h4"]):
        h.replace_with(f"\n{MARK}{head_text(h.get_text())}\n")
    for t in body.find_all(["p", "pre", "li", "tr", "dt", "dd"]):
        t.append("\n")
    parts = body.get_text().split(MARK)
    sections: list[tuple[str, list[str]]] = []
    lead = [norm(x) for x in parts[0].split("\n") if norm(x)]
    if lead:
        sections.append((title, lead))
    for part in parts[1:]:
        lines = part.split("\n")
        paras = [norm(x) for x in lines[1:] if norm(x)]
        if paras:
            sections.append((norm(lines[0]) or title, paras))
    return {"file": path.name, "title": title, "sections": sections}


def load_pages(paragraphs: bool = False, html_dir: Path | None = None) -> list[Page]:
    """Parse every page in sorted file order, skipping cover and index pages that have no text."""
    html_dir = html_dir or config.DOCS_DIR
    files = sorted(html_dir.glob("*.html"))
    if not files:
        raise FileNotFoundError(f"No HTML files in {html_dir}. Run `rag-mcp-lab fetch-docs` first.")
    return [p for p in (parse_page(f, paragraphs) for f in files) if p["sections"]]


def page_text(pg: Page) -> str:
    """Full text of a page (title, then each heading and its paragraphs), used to count corpus tokens."""
    return pg["title"] + "\n" + "\n".join(h + "\n" + "\n".join(ps) for h, ps in pg["sections"])
