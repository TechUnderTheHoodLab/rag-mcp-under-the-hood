"""Part 5 · Retrieval quality: BM25 vs vector vs hybrid (RRF) vs rerank on the Part 2–3 corpus and questions.

Reuses the cached bge-small embeddings (``p2_structure_1000``).

a. recall@1/@5, MRR@10, nDCG@10 for each method; questions with an exact docs keyword vs paraphrases.
b. BM25 k1 and b sweeps; RRF k sweep.
c. Rerank top-N (10, 20, 50): recall and time per question.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from rag_mcp_lab import config, thermal
from rag_mcp_lab.chunking import structure
from rag_mcp_lab.config import EMBED_MODEL, RERANK_MODEL
from rag_mcp_lab.corpus import pgdocs
from rag_mcp_lab.corpus.gold import EXACT, GOLD, subset_pages
from rag_mcp_lab.embedding import embed_cached, l2
from rag_mcp_lab.metrics import hits, metrics, ranks_of
from rag_mcp_lab.retrieval import rrf, tokenize_docs


def run() -> dict[str, Any]:
    """Run a–c and return the result."""
    R: dict[str, Any] = {"env": {**config.env_info("fastembed", "rank_bm25", "numpy"), "reranker": RERANK_MODEL}}
    chunks = structure(subset_pages(pgdocs.load_pages(True)), 1000, True)
    texts = [c["text"] for c in chunks]
    H = hits(chunks)
    Q = [q for q, _, _ in GOLD]
    para = [i for i in range(len(GOLD)) if i not in EXACT]
    R["corpus"] = {"chunks": len(chunks), "questions": len(GOLD), "exact": len(EXACT), "paraphrase": len(para)}

    # vector (cached embeddings)
    emb = TextEmbedding(EMBED_MODEL, threads=config.THREADS)
    M, _ = embed_cached(emb, EMBED_MODEL, "p2_structure_1000", texts)
    Qv = l2(np.array(list(emb.query_embed(Q)), dtype=np.float32))
    vec = [np.argsort(-s)[:200] for s in Qv @ M.T]

    # BM25
    docs = [tokenize_docs(t) for t in texts]

    def bm25_order(k1: float, b: float) -> list[np.ndarray]:
        """BM25 order (top 200) for every question with parameters k1 and b."""
        bm = BM25Okapi(docs, k1=k1, b=b)
        return [np.argsort(-bm.get_scores(tokenize_docs(q)))[:200] for q in Q]

    t = time.perf_counter()
    bm = bm25_order(1.5, 0.75)
    t_bm = (time.perf_counter() - t) / len(Q)
    hy = rrf([bm, vec], 60)
    rk = {"bm25": ranks_of(bm, H), "vector": ranks_of(vec, H), "hybrid": ranks_of(hy, H)}

    # rerank the hybrid top N
    thermal.cool(10)
    rr = TextCrossEncoder(RERANK_MODEL, threads=config.THREADS)
    R["rerank"] = []
    for N in (10, 20, 50):
        order, ts = [], []
        for qi, q in enumerate(Q):
            cand = hy[qi][:N]
            t = time.perf_counter()
            s = np.array(list(rr.rerank(q, [texts[j] for j in cand])))
            ts.append(time.perf_counter() - t)
            order.append(cand[np.argsort(-s)])
        rk[f"rerank{N}"] = ranks_of(order, H)
        R["rerank"].append(
            {"top_n": N, "ms_median": round(float(np.median(ts)) * 1000, 1), **metrics(rk[f"rerank{N}"])}
        )
        print("  rerank", R["rerank"][-1], flush=True)

    R["methods"] = {
        m: {"all": metrics(r), "exact": metrics(r, sorted(EXACT)), "paraphrase": metrics(r, para), "ranks": r}
        for m, r in rk.items()
    }
    R["latency_ms"] = {"bm25_per_query": round(t_bm * 1000, 1)}
    for m, d in R["methods"].items():
        print(f"  {m:9s} all {d['all']}  exact R@1 {d['exact']['recall1']}  para R@1 {d['paraphrase']['recall1']}")

    # BM25 k1, b and RRF k sweeps
    R["k1_sweep"] = [{"k1": k1, **metrics(ranks_of(bm25_order(k1, 0.75), H))} for k1 in (0.5, 0.9, 1.2, 1.5, 2.0, 3.0)]
    R["b_sweep"] = [{"b": b, **metrics(ranks_of(bm25_order(1.5, b), H))} for b in (0.0, 0.25, 0.5, 0.75, 1.0)]
    R["rrf_k_sweep"] = [{"k": k, **metrics(ranks_of(rrf([bm, vec], k), H))} for k in (1, 10, 60, 100)]
    for key in ("k1_sweep", "b_sweep", "rrf_k_sweep"):
        print(key, [(next(iter(d.values())), d["recall5"], d["mrr10"]) for d in R[key]], flush=True)

    R["examples"] = [
        {
            "q": Q[i],
            "bm25": rk["bm25"][i],
            "vector": rk["vector"][i],
            "hybrid": rk["hybrid"][i],
            "rerank20": rk["rerank20"][i],
        }
        for i in range(len(Q))
    ]
    return R
