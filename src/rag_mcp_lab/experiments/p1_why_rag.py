"""Part 1 · Why RAG, measured on the PostgreSQL 19 docs.

a. Tokens in the whole corpus compared with 128k / 200k / 1M context windows.
b. Ingestion: parse HTML → chunk → embed → store, timed step by step.
c. Query: embed the question → brute-force search → rerank the top 20, timed step by step.
d. Tokens of a RAG prompt (instructions + top 5 chunks + question) vs pasting the whole corpus.
e. Update: one page changes → re-embed only its chunks vs the whole corpus.
"""

from __future__ import annotations

import statistics as st
import time
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from rag_mcp_lab import config
from rag_mcp_lab.chunking import chunk_sections
from rag_mcp_lab.corpus import pgdocs
from rag_mcp_lab.corpus.gold import P1_QUESTIONS
from rag_mcp_lab.embedding import embed_cached
from rag_mcp_lab.text import ntok

PROMPT = (
    "Answer using only the quoted documents. Cite them as [n]. If the answer is not in them, say you don't know.\n"
    "<documents>\n{docs}\n</documents>\nQuestion: {q}"
)


def run() -> dict[str, Any]:
    """Run measurements a–e, print a summary and return the result."""
    R: dict[str, Any] = {"env": config.env_info("fastembed", "onnxruntime")}
    # a + b: parse and chunk
    t = time.perf_counter()
    pages = pgdocs.load_pages()
    t_parse = time.perf_counter() - t
    t = time.perf_counter()
    chunks = chunk_sections(pages)
    t_chunk = time.perf_counter() - t
    corpus_tok = sum(ntok(pgdocs.page_text(p)) for p in pages)
    ctok = [ntok(c["text"]) for c in chunks]
    R["corpus"] = {
        "pages": len(pages),
        "chars": sum(len(pgdocs.page_text(p)) for p in pages),
        "tokens": corpus_tok,
        "windows": {w: round(corpus_tok / w, 1) for w in (128_000, 200_000, 1_000_000)},
    }
    print(
        f"a  {len(pages)} pages · {R['corpus']['chars']:,} chars · {corpus_tok:,} tokens"
        f" = {corpus_tok / 128_000:.1f}x a 128k context, {corpus_tok / 1e6:.2f}x a 1M context"
    )
    emb = TextEmbedding(config.EMBED_MODEL, threads=config.THREADS)
    rr = TextCrossEncoder(config.RERANK_MODEL, threads=config.THREADS)
    texts = [c["text"] for c in chunks]
    M, t_emb = embed_cached(emb, config.EMBED_MODEL, "p1_sections", texts)
    if t_emb == 0.0:  # cache hit: time the first 512 chunks to get a real speed
        t = time.perf_counter()
        list(emb.embed(texts[:512], batch_size=64))
        t_emb = (time.perf_counter() - t) * len(texts) / 512
    probe = config.CACHE_DIR / "p1_index_probe.npy"
    t = time.perf_counter()
    np.save(probe, M)
    t_store = time.perf_counter() - t
    probe.unlink(missing_ok=True)
    R["ingest"] = {
        "parse_s": round(t_parse, 2),
        "chunk_s": round(t_chunk, 3),
        "embed_s": round(t_emb, 1),
        "store_s": round(t_store, 3),
        "chunks": len(chunks),
        "chunk_tokens_median": st.median(ctok),
        "chunk_tokens_max": max(ctok),
        "vector_bytes": int(M.nbytes),
        "dim": M.shape[1],
        "chunks_per_s": round(len(chunks) / t_emb, 1),
    }
    print(
        f"b  parse {t_parse:.1f} s · chunk {t_chunk * 1000:.0f} ms → {len(chunks):,} chunks"
        f" (median {st.median(ctok)} tokens) · embed {t_emb:.1f} s ({len(chunks) / t_emb:.0f} chunks/s)"
        f" · vectors {M.nbytes / 2**20:.1f} MiB ({M.shape[1]} dims x float32)"
    )
    # c + d: query
    qs = []
    for q, gold in P1_QUESTIONS:
        list(emb.query_embed([q]))  # warm-up
        t = time.perf_counter()
        qv = np.array(list(emb.query_embed([q])))[0]
        t_q = time.perf_counter() - t
        qv /= np.linalg.norm(qv)
        t = time.perf_counter()
        s = M @ qv
        top = np.argpartition(-s, 20)[:20]
        top = top[np.argsort(-s[top])]
        t_s = time.perf_counter() - t
        t = time.perf_counter()
        r = np.array(list(rr.rerank(q, [texts[i] for i in top])))
        t_r = time.perf_counter() - t
        rtop = top[np.argsort(-r)]
        docs = "\n".join(f"[{k + 1}] {texts[i]}" for k, i in enumerate(rtop[:5]))

        def gold_rank(order: np.ndarray, gold: list[str] = gold) -> int | None:
            """1-based rank of the first chunk from a page that answers the question."""
            return next((k + 1 for k, i in enumerate(order) if chunks[i]["file"] in gold), None)

        qs.append(
            {
                "q": q,
                "embed_ms": round(t_q * 1000, 1),
                "search_ms": round(t_s * 1000, 2),
                "rerank_ms": round(t_r * 1000, 1),
                "vector_top3": [[chunks[i]["file"], chunks[i]["section"], round(float(s[i]), 3)] for i in top[:3]],
                "rerank_top3": [[chunks[i]["file"], chunks[i]["section"]] for i in rtop[:3]],
                "gold_rank_vector": gold_rank(top),
                "gold_rank_rerank": gold_rank(rtop),
                "prompt_tokens": ntok(PROMPT.format(docs=docs, q=q)),
            }
        )
        print(
            f"c  {q}\n   embed {t_q * 1000:.1f} ms · search {t_s * 1000:.2f} ms · rerank top 20 {t_r * 1000:.0f} ms"
            f" · answer at rank {qs[-1]['gold_rank_vector']} → {qs[-1]['gold_rank_rerank']}"
            f" · prompt {qs[-1]['prompt_tokens']} tokens"
        )
    R["queries"] = qs
    pt = st.median(x["prompt_tokens"] for x in qs)
    R["prompt"] = {"rag_median_tokens": pt, "whole_corpus_tokens": corpus_tok, "ratio": round(corpus_tok / pt)}
    print(
        f"d  RAG prompt median {pt:.0f} tokens vs whole corpus {corpus_tok:,} tokens → {corpus_tok / pt:,.0f}x smaller"
    )
    # e: update one page
    page = "routine-vacuuming.html"
    sub = [c["text"] for c in chunks if c["file"] == page]
    t = time.perf_counter()
    list(emb.embed(sub, batch_size=64))
    t_one = time.perf_counter() - t
    R["update"] = {
        "page": page,
        "chunks": len(sub),
        "reembed_page_s": round(t_one, 2),
        "reembed_all_s": round(t_emb, 1),
        "ratio": round(t_emb / t_one),
    }
    print(
        f"e  edit {page}: re-embed {len(sub)} chunks in {t_one:.2f} s vs {t_emb:.0f} s for the corpus"
        f" → {t_emb / t_one:.0f}x faster"
    )
    return R
