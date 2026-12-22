"""Retrievers: BM25 tokenisers, Reciprocal Rank Fusion and a small hybrid index for the toy corpus."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize_docs(s: str) -> list[str]:
    """BM25 tokeniser for the PostgreSQL docs: lower case, keep underscores (``shared_buffers`` is one word)."""
    return re.findall(r"[a-z0-9_]+", s.lower())


def tokenize_codes(s: str) -> list[str]:
    """BM25 tokeniser for the toy corpus: lower case, keep product codes with '-' or '.' (NX-4200, 3.8.2)."""
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", s.lower())


def rrf(orders: Sequence[Sequence[Sequence[int]]], k: int = 60, depth: int = 100) -> list[np.ndarray]:
    """Reciprocal Rank Fusion over several rankers.

    ``orders[r][q]`` is ranker r's order for question q. Score = Σ 1/(k + rank) over the first ``depth``
    items of each list. Returns the fused order for every question.
    """
    out = []
    for per_q in zip(*orders):
        sc: dict[int, float] = {}
        for o in per_q:
            for r, j in enumerate(o[:depth]):
                sc[j] = sc.get(j, 0) + 1 / (k + r + 1)
        out.append(np.array(sorted(sc, key=lambda j: -sc[j])))
    return out


class ToyIndex:
    """BM25 + vector index over toy-corpus chunks, with four ways to rank."""

    def __init__(self, chunks: list[dict[str, Any]], emb: Any, reranker: Any):
        """Build BM25 and embed every chunk (vectors from fastembed are already normalised)."""
        self.c, self.emb, self.rr = chunks, emb, reranker
        self.bm25 = BM25Okapi([tokenize_codes(x["text"]) for x in chunks])
        self.V = np.array(list(emb.passage_embed([x["text"] for x in chunks])))

    def bm25_rank(self, q: str) -> list[int]:
        """Chunk order by BM25 score."""
        return list(np.argsort(-self.bm25.get_scores(tokenize_codes(q))))

    def vec_rank(self, q: str) -> list[int]:
        """Chunk order by cosine similarity with the question."""
        qv = np.array(list(self.emb.query_embed([q])))[0]
        return list(np.argsort(-(self.V @ qv)))

    def hybrid_rank(self, q: str, k: int = 60) -> list[int]:
        """Reciprocal Rank Fusion of the BM25 and vector orders over all chunks."""
        sc: dict[int, float] = {}
        for r in (self.bm25_rank(q), self.vec_rank(q)):
            for pos, i in enumerate(r):
                sc[i] = sc.get(i, 0) + 1 / (k + pos + 1)
        return sorted(sc, key=lambda i: -sc[i])

    def rerank(self, q: str, top: int = 20) -> list[int]:
        """Re-order the hybrid top ``top`` with the cross-encoder; the rest keep their hybrid order."""
        hybrid = self.hybrid_rank(q)
        cand = hybrid[:top]
        s = list(self.rr.rerank(q, [self.c[i]["text"] for i in cand]))
        return [cand[j] for j in np.argsort(-np.array(s))] + hybrid[top:]
