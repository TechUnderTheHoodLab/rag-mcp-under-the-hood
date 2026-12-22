"""Retrieval metrics: which chunks answer a question, recall@k, MRR@10, nDCG@10 and top-k agreement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_mcp_lab.corpus.gold import GOLD
from rag_mcp_lab.text import flat

Rank = int | None  # 1-based rank of the first correct chunk in the top 10, or None


def hits(chunks: Sequence[dict[str, Any]], key: str = "text") -> list[list[bool]]:
    """For each GOLD question, flag the chunks on the right page that contain the whole evidence phrase."""
    return [[c["file"] == f and flat(e) in flat(c[key]) for c in chunks] for _, f, e in GOLD]


def fact_hit(chunk_text: str, fact: str | tuple[str, ...]) -> bool:
    """Toy corpus: a chunk is correct if it contains the fact (or one of the accepted facts), ignoring case."""
    facts = fact if isinstance(fact, tuple) else (fact,)
    return any(f.lower() in chunk_text.lower() for f in facts)


def first_hit(order: Sequence[int], is_hit: Sequence[bool], depth: int = 10) -> Rank:
    """1-based rank of the first correct item within the first ``depth`` items of ``order``."""
    return next((i + 1 for i, j in enumerate(order[:depth]) if is_hit[j]), None)


def ranks_of(orders: Sequence[Sequence[int]], H: Sequence[Sequence[bool]]) -> list[Rank]:
    """First-hit rank in the top 10 for every question."""
    return [first_hit(o, H[qi]) for qi, o in enumerate(orders)]


def metrics(rk: Sequence[Rank], idx: Sequence[int] | None = None) -> dict[str, float]:
    """recall@1, recall@5, MRR@10 and nDCG@10 (one relevant chunk: 1/log2(rank+1)) over questions ``idx``."""
    rk = [rk[i] for i in (idx if idx is not None else range(len(rk)))]
    n = len(rk)
    return {
        "recall1": round(sum(r == 1 for r in rk) / n, 3),
        "recall5": round(sum(bool(r and r <= 5) for r in rk) / n, 3),
        "mrr10": round(sum(1 / r for r in rk if r) / n, 3),
        "ndcg10": round(float(sum(1 / np.log2(r + 1) for r in rk if r)) / n, 3),
    }


def score(S: np.ndarray, H: Sequence[Sequence[bool]]) -> dict[str, Any]:
    """From a ``[question, chunk]`` score matrix compute recall@1, recall@5, MRR@10 and every question's rank."""
    ranks = [first_hit(np.argsort(-S[qi])[:10], H[qi]) for qi in range(S.shape[0])]
    m = metrics(ranks)
    return {"recall1": m["recall1"], "recall5": m["recall5"], "mrr10": m["mrr10"], "ranks": ranks}


def topk_overlap(A: np.ndarray, B: np.ndarray, k: int = 10) -> float:
    """Mean share of top-k items two scorings have in common (1.0 = identical to the reference)."""
    return float(np.mean([len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k for a, b in zip(A, B)]))


def popcount_sim(qb: np.ndarray, db: np.ndarray, bits: int) -> np.ndarray:
    """Binary similarity = matching bits (``bits`` minus Hamming distance), computed with XOR and popcount."""
    return bits - np.bitwise_count(np.bitwise_xor(qb[:, None, :], db[None, :, :])).sum(-1, dtype=np.int32)
