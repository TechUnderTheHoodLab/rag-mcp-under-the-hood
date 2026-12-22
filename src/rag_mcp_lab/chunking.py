"""Chunking strategies. Every chunk is a dict with at least ``file`` (or ``doc``) and ``text``.

PostgreSQL docs (Parts 1–6): section chunks, fixed windows, recursive split, structure-aware split,
semantic split and parent–child. Toy corpus: heading chunks vs naive fixed windows.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from rag_mcp_lab.config import EMBED_MODEL
from rag_mcp_lab.corpus.pgdocs import Page
from rag_mcp_lab.corpus.support_center import DOCS
from rag_mcp_lab.embedding import embed_cached

Chunk = dict[str, Any]


# ---------------------------------------------------------------------------------------------- PostgreSQL docs


def chunk_sections(pages: list[Page], max_chars: int = 1500) -> list[Chunk]:
    """Part 1 chunker: one chunk per section; long sections are cut on paragraph boundaries.

    Every chunk starts with its heading path ("Page > Section").
    """
    out: list[Chunk] = []
    for pg in pages:
        for head, paras in pg["sections"]:
            prefix = pg["title"] if head == pg["title"] else f"{pg['title']} > {head}"
            buf = ""
            for para in paras:
                if buf and len(buf) + len(para) + 1 > max_chars:
                    out.append({"file": pg["file"], "section": head, "text": f"{prefix}\n{buf.strip()}"})
                    buf = ""
                buf += para + "\n"
            if buf.strip():
                out.append({"file": pg["file"], "section": head, "text": f"{prefix}\n{buf.strip()}"})
    return out


def page_units(pg: Page, heads: bool = True) -> list[str]:
    """Paragraphs of a page in order; with ``heads=True`` the page title and section headings are units too."""
    out = [pg["title"]] if heads else []
    for h, ps in pg["sections"]:
        if heads and h != pg["title"]:
            out.append(h)
        out += ps
    return out


def fixed(pages: list[Page], size: int, overlap: int = 0) -> list[Chunk]:
    """Fixed character windows over the whole page, step ``size - overlap`` (may cut in the middle of a word)."""
    out: list[Chunk] = []
    for pg in pages:
        t = "\n".join(page_units(pg))
        for i in range(0, max(1, len(t) - overlap), size - overlap):
            out.append({"file": pg["file"], "text": t[i : i + size]})
    return out


def split_text(t: str, size: int, seps: tuple[str, ...] = ("\n", ". ", " ")) -> list[str]:
    """Split text recursively, then greedily merge the pieces back up to ``size`` characters.

    The coarsest separator is tried first (paragraph), then finer ones (sentence, word).
    """
    if len(t) <= size:
        return [t]
    sep = next((s for s in seps if s in t), None)
    if sep is None:
        return [t[i : i + size] for i in range(0, len(t), size)]
    rest = seps[seps.index(sep) + 1 :]
    pieces: list[str] = []
    for p in t.split(sep):
        pieces += split_text(p, size, rest) if len(p) > size else [p]
    out: list[str] = []
    buf = ""
    for p in pieces:
        if buf and len(buf) + len(sep) + len(p) > size:
            out.append(buf)
            buf = p
        else:
            buf = buf + sep + p if buf else p
    if buf:
        out.append(buf)
    return out


def recursive(pages: list[Page], size: int) -> list[Chunk]:
    """RecursiveCharacterTextSplitter-style chunks: respects paragraph → sentence → word, ignores sections."""
    return [{"file": pg["file"], "text": c} for pg in pages for c in split_text("\n".join(page_units(pg)), size)]


def structure(pages: list[Page], size: int, prefix: bool = True) -> list[Chunk]:
    """Structure-aware chunks: never cross a section boundary; long sections are split recursively.

    With ``prefix=True`` each chunk starts with its "Page > Section" heading path.
    """
    out: list[Chunk] = []
    for pg in pages:
        for h, ps in pg["sections"]:
            pre = (pg["title"] if h == pg["title"] else f"{pg['title']} > {h}") + "\n"
            room = size - (len(pre) if prefix else 0)
            for c in split_text("\n".join(ps), max(200, room)):
                out.append({"file": pg["file"], "text": (pre if prefix else "") + c, "section": h})
    return out


def sentences(t: str) -> list[str]:
    """Simple sentence splitter: after . ! ? when the next word starts with a capital, digit or '('.

    Every line break is a boundary too.
    """
    out: list[str] = []
    for para in t.split("\n"):
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", para) if s.strip()]
    return out


def semantic(pages: list[Page], emb: Any, size: int, pct: float = 95) -> tuple[list[Chunk], float]:
    """Semantic chunks: cut where neighbouring sentences drift apart in meaning.

    Every sentence is embedded; a cut is made where the cosine distance between neighbours is above the page's
    ``pct`` percentile, and chunks longer than ``size`` are split recursively.

    Returns the chunks and the seconds spent embedding sentences (0 when cached).
    """
    per = [(pg, sentences("\n".join(page_units(pg)))) for pg in pages]
    all_sentences = [s for _, ss in per for s in ss]
    V, dt = embed_cached(emb, EMBED_MODEL, "p2_sent", all_sentences)
    out: list[Chunk] = []
    k = 0
    for pg, ss in per:
        v = V[k : k + len(ss)]
        k += len(ss)
        if len(ss) < 2:
            groups = [ss]
        else:
            d = 1 - np.sum(v[:-1] * v[1:], axis=1)
            cut = np.percentile(d, pct)
            groups, cur = [], [ss[0]]
            for i, s in enumerate(ss[1:]):
                if d[i] > cut:
                    groups.append(cur)
                    cur = []
                cur.append(s)
            groups.append(cur)
        for gr in groups:
            for c in split_text(" ".join(gr), size):
                out.append({"file": pg["file"], "text": c})
    return out, dt


def parent_child(pages: list[Page], child: int, parent: int) -> list[Chunk]:
    """Parent–child: search small child chunks, but put the large parent chunk that holds them into the prompt.

    Each child keeps its parent's text under ``parent``.
    """
    out: list[Chunk] = []
    for p in structure(pages, parent, True):
        pre, body = p["text"].split("\n", 1) if "\n" in p["text"] else (p["text"], "")
        for c in split_text(body, max(150, child - len(pre))):
            out.append({"file": p["file"], "text": pre + "\n" + c, "parent": p["text"]})
    return out


# ---------------------------------------------------------------------------------------------- toy corpus


def toy_structure() -> list[Chunk]:
    """Split every toy document on '## ' headings; each chunk starts with "Document title > Section"."""
    out: list[Chunk] = []
    for doc, (access, text) in DOCS.items():
        title = text.split("\n", 1)[0].lstrip("# ").strip()
        for sec in text.split("\n## ")[1:]:
            head, body = sec.split("\n", 1)
            out.append({"doc": doc, "access": access, "text": f"{title} > {head.strip()}\n{body.strip()}"})
    return out


def toy_fixed(size: int = 160) -> list[Chunk]:
    """Naive chunks: drop headings and cut every ``size`` characters with no overlap."""
    out: list[Chunk] = []
    for doc, (access, text) in DOCS.items():
        body = re.sub(r"^#+ .*$", "", text, flags=re.M)
        body = re.sub(r"\s+", " ", body).strip()
        for i in range(0, len(body), size):
            out.append({"doc": doc, "access": access, "text": body[i : i + size]})
    return out
