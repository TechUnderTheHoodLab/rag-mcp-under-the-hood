"""Part 2 · Ingestion and chunking: how the way you cut documents changes whether the answer is found.

Embedding runs on a fixed 260-page subset (every answer page, every runtime-config page, random pages with
seed 0) to keep a fanless laptop cool; hashing and change detection run on the whole corpus.

a. Parsing: by HTML source line vs by real paragraph; table cells that stick together.
b. 30 GOLD questions; metrics: recall@1, recall@5, MRR@10, questions whose evidence is split across chunks,
   tokens of the top 5 (the prompt budget).
c. Seven strategies at ~1000 characters: fixed, fixed + overlap, recursive, structure with / without
   heading path, semantic, parent–child.
d. Chunk size sweep (structure + heading path) and overlap sweep (fixed).
e. Insert one sentence at the top of a page: how many chunks change hash (must be re-embedded); hashing
   time for the corpus; duplicate chunks.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from rag_mcp_lab import config, thermal
from rag_mcp_lab.chunking import Chunk, fixed, page_units, parent_child, recursive, semantic, structure
from rag_mcp_lab.corpus import pgdocs
from rag_mcp_lab.corpus.gold import GOLD, subset_pages
from rag_mcp_lab.corpus.pgdocs import Page
from rag_mcp_lab.embedding import embed_cached
from rag_mcp_lab.text import flat, ntok

REST = 15  # seconds of rest between two embedding runs
SIZE = 1000


def evaluate(name: str, chunks: list[Chunk], emb: Any, Q: np.ndarray, extra_s: float = 0.0) -> dict[str, Any]:
    """Embed the chunks (cached), rank by cosine and score them against GOLD.

    For parent–child chunks the parent text is what goes into the prompt, so duplicates of the same parent
    are removed from the ranking and the evidence is looked up in the parent.
    """
    thermal.cool(REST)
    texts = [c["text"] for c in chunks]
    M, dt = embed_cached(emb, config.EMBED_MODEL, f"p2_{name}", texts)
    ctx = [c.get("parent", c["text"]) for c in chunks]  # the text that actually goes into the prompt
    has = [[c["file"] == f and flat(e) in flat(x) for c, x in zip(chunks, ctx)] for _, f, e in GOLD]
    split = sum(1 for h in has if not any(h))  # evidence not fully inside any chunk of the right page
    r1 = r5 = mrr = 0.0
    toks, rows = [], []
    for qi, (q, _f, _e) in enumerate(GOLD):
        order = np.argsort(-(M @ Q[qi]))
        seen: set[str] = set()
        ranked: list[int] = []
        for j in order:
            if ctx[j] not in seen:
                seen.add(ctx[j])
                ranked.append(j)
            if len(ranked) == 10:
                break
        rank = next((i + 1 for i, j in enumerate(ranked) if has[qi][j]), None)
        r1 += rank == 1
        r5 += bool(rank and rank <= 5)
        mrr += 1 / rank if rank else 0
        toks.append(sum(ntok(ctx[j]) for j in ranked[:5]))
        rows.append({"q": q, "rank": rank, "top1": chunks[ranked[0]]["file"]})
    n = len(GOLD)
    tk = [ntok(t) for t in texts[:4000]]
    res = {
        "name": name,
        "chunks": len(chunks),
        "median_tok": int(np.median(tk)),
        "embed_s": round(dt + extra_s, 1),
        "recall1": round(r1 / n, 3),
        "recall5": round(r5 / n, 3),
        "mrr10": round(mrr / n, 3),
        "evidence_split": split,
        "top5_tokens_median": int(np.median(toks)),
        "rows": rows,
    }
    print(
        f"  {name:28s} chunks {len(chunks):6d}  med {res['median_tok']:4d} tok  R@1 {res['recall1']:.2f}"
        f"  R@5 {res['recall5']:.2f}  MRR {res['mrr10']:.2f}  split {split:2d}"
        f"  top5 {res['top5_tokens_median']:5d} tok  ({res['embed_s']} s)",
        flush=True,
    )
    return res


def changed(chunker: Callable[[list[Page]], list[Chunk]], before: Page, after: Page) -> tuple[int, int]:
    """Chunks of the edited page whose hash is new (must be re-embedded), and the page's total chunks."""

    def hashes(cs: list[Chunk]) -> list[str]:
        """SHA-256 of every chunk text."""
        return [hashlib.sha256(c["text"].encode()).hexdigest() for c in cs]

    old, new = set(hashes(chunker([before]))), hashes(chunker([after]))
    return sum(1 for x in new if x not in old), len(new)


def run() -> dict[str, Any]:
    """Run a–e and return the result."""
    R: dict[str, Any] = {
        "env": {**config.env_info("fastembed", "onnxruntime", "tiktoken"), "model": config.EMBED_MODEL}
    }
    # a. parsing
    lines = pgdocs.load_pages(False)
    t = time.perf_counter()
    pages = pgdocs.load_pages(True)
    t_par = time.perf_counter() - t

    def units(ps: list[Page]) -> int:
        """Number of text units (lines or paragraphs) over all sections."""
        return sum(len(p) for pg in ps for _, p in pg["sections"])

    def limits_row(ps: list[Page]) -> str:
        """The row of limits.html that holds '32 TB'."""
        pg = next(pg for pg in ps if pg["file"] == "limits.html")
        return next(p for _, sec in pg["sections"] for p in sec if "32 TB" in p)

    R["parse"] = {
        "pages": len(pages),
        "units_by_line": units(lines),
        "units_by_paragraph": units(pages),
        "parse_s": round(t_par, 1),
        "table_before": limits_row(lines),
        "table_after": limits_row(pages),
    }
    print("parse", R["parse"], flush=True)
    byfile = {pg["file"]: pg for pg in pages}
    for _, f, e in GOLD:  # every evidence phrase must really be on its page
        assert flat(e) in flat("\n".join(page_units(byfile[f]))), (f, e)
    sub = subset_pages(pages)
    R["subset"] = {
        "pages": len(sub),
        "gold_pages": len({f for _, f, _ in GOLD}),
        "questions": len(GOLD),
        "tokens": sum(ntok("\n".join(page_units(pg))) for pg in sub),
    }
    print("subset", R["subset"], flush=True)

    emb = TextEmbedding(config.EMBED_MODEL, threads=config.THREADS)
    Q = np.array(list(emb.query_embed([q for q, _, _ in GOLD])), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    # c. seven strategies, all around 1000 characters
    sem, t_sem = semantic(sub, emb, SIZE)
    R["strategies"] = [
        evaluate("fixed_1000", fixed(sub, SIZE), emb, Q),
        evaluate("fixed_1000_ov200", fixed(sub, SIZE, 200), emb, Q),
        evaluate("recursive_1000", recursive(sub, SIZE), emb, Q),
        evaluate("structure_1000_nohead", structure(sub, SIZE, False), emb, Q),
        evaluate("structure_1000", structure(sub, SIZE, True), emb, Q),
        evaluate("semantic_1000", sem, emb, Q, t_sem),
        evaluate("parent_child_300_2000", parent_child(sub, 300, 2000), emb, Q),
    ]
    # d. size sweep (structure + heading path) and overlap sweep (fixed)
    R["size_sweep"] = [
        evaluate(f"structure_{n}", structure(sub, n, True), emb, Q) for n in (250, 500, 1000, 2000, 4000)
    ]
    R["overlap_sweep"] = [evaluate(f"fixed_1000_ov{o}", fixed(sub, SIZE, o), emb, Q) for o in (0, 100, 200, 400)]

    # e. edit one page → chunks to re-embed; hash the corpus; duplicates
    pg = byfile["routine-vacuuming.html"]
    h0, ps0 = pg["sections"][0]
    edited: Page = {**pg, "sections": [(h0, ["Note: this page was revised.", *ps0]), *pg["sections"][1:]]}
    chunkers: dict[str, Callable[[list[Page]], list[Chunk]]] = {
        "fixed_1000": lambda p: fixed(p, SIZE),
        "recursive_1000": lambda p: recursive(p, SIZE),
        "structure_1000": lambda p: structure(p, SIZE, True),
    }
    inc = {name: changed(fn, pg, edited) for name, fn in chunkers.items()}
    allc = structure(pages, SIZE, True)
    t = time.perf_counter()
    hs = [hashlib.sha256(c["text"].encode()).hexdigest() for c in allc]
    t_hash = time.perf_counter() - t
    cnt = Counter(flat(c["text"].split("\n", 1)[-1]) for c in allc)
    R["incremental"] = {
        "edit": "insert one sentence at the top of routine-vacuuming.html",
        "changed": {k: {"changed": a, "total": b} for k, (a, b) in inc.items()},
        "corpus_chunks": len(allc),
        "hash_all_ms": round(t_hash * 1000, 1),
        "unique_hashes": len(set(hs)),
        "duplicate_bodies": sum(v - 1 for v in cnt.values() if v > 1),
        "top_duplicates": [[s[:90], v] for s, v in cnt.most_common(3)],
    }
    print("incremental", R["incremental"], flush=True)
    return R
