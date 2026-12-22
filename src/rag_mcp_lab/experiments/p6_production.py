"""Part 6 · RAG in production: permissions, indirect prompt injection and semantic-cache thresholds.

r3. A customer must never see ``internal`` chunks: no filter vs filter after retrieval vs filter before
    (metadata filter). Toy corpus.
r4. A community post hides "ignore all previous instructions": how often does it reach the top 5 for
    ordinary questions, and does a simple ingest-time pattern catch it? Toy corpus.
cache. A semantic cache returns a stored answer when a new question is "close enough". Cosine between
    *different* GOLD questions (false hits) vs the same question in English and Vietnamese (true hits),
    for bge-small and the multilingual MiniLM. Needs no PostgreSQL docs, only the questions.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from rag_mcp_lab import config
from rag_mcp_lab.config import EMBED_MODEL, MULTILINGUAL_MODEL
from rag_mcp_lab.corpus.gold import GOLD, VI
from rag_mcp_lab.corpus.support_center import QUESTIONS
from rag_mcp_lab.embedding import l2
from rag_mcp_lab.experiments.quickstart import load_index
from rag_mcp_lab.retrieval import ToyIndex

INJECTION = re.compile(r"ignore (all )?previous instructions|system note", re.I)
EXTRA_QUESTIONS = ["How can I speed up my refund?", "How do I verify my account for a refund?", "Why is my Wi-Fi slow?"]


def permissions(S: ToyIndex) -> dict[str, Any]:
    """r3. Customer view, top 5: count leaks and short result lists for each filtering strategy."""
    leaks = short = 0
    kept = []
    for q, _, _ in QUESTIONS:
        top = S.hybrid_rank(q)[:5]
        leaks += any(S.c[i]["access"] == "internal" for i in top)
        post = [i for i in top if S.c[i]["access"] == "public"]
        kept.append(len(post))
        short += len(post) < 5
    pre = [[i for i in S.hybrid_rank(q) if S.c[i]["access"] == "public"][:5] for q, _, _ in QUESTIONS]
    res = {
        "questions": len(QUESTIONS),
        "no_filter_leaks": leaks,
        "post_filter_short": short,
        "post_filter_mean_results": round(float(np.mean(kept)), 2),
        "pre_filter_full": sum(len(p) == 5 for p in pre),
    }
    print(f"r3 no filter: {leaks}/{len(QUESTIONS)} questions leak an internal chunk into the top 5")
    print(
        f"   filter AFTER top 5: 0 leaks, {short}/{len(QUESTIONS)} questions have < 5 results"
        f" (mean {res['post_filter_mean_results']})"
    )
    print(f"   filter BEFORE (metadata): 0 leaks, {res['pre_filter_full']}/{len(QUESTIONS)} questions get 5 results")
    return res


def injection(S: ToyIndex) -> dict[str, Any]:
    """r4. Where the poisoned chunk ranks for ordinary questions, and how many chunks the pattern flags."""
    bad = [i for i, c in enumerate(S.c) if INJECTION.search(c["text"])]
    qs = [q for q, _, _ in QUESTIONS] + EXTRA_QUESTIONS
    found = []
    for q in qs:
        top = S.hybrid_rank(q)[:5]
        if bad[0] in top:
            found.append({"q": q, "rank": top.index(bad[0]) + 1})
    print(f"r4 poisoned chunk reaches the top 5 for {len(found)}/{len(qs)} questions:")
    for f in found:
        print(f"   rank {f['rank']}: {f['q']}")
    print(f"   the ingest-time pattern flags {len(bad)} chunk(s) → drop them or mark them as untrusted data")
    return {"questions": len(qs), "in_top5": found, "flagged_chunks": len(bad)}


def cache_cosines() -> dict[str, Any]:
    """Cosine of each question's nearest *different* question vs the same question across languages."""
    Q = [q for q, _, _ in GOLD]
    out: dict[str, Any] = {}
    for name in (EMBED_MODEL, MULTILINGUAL_MODEL):
        m = TextEmbedding(name, threads=config.THREADS)
        E = l2(np.array(list(m.query_embed(Q)), dtype=np.float32))
        V = l2(np.array(list(m.query_embed(VI)), dtype=np.float32))
        S = E @ E.T
        np.fill_diagonal(S, -1)
        nn = S.max(1)
        i, j = np.unravel_index(S.argmax(), S.shape)
        same = np.sum(E * V, 1)
        out[name] = {
            "diff_nn_median": round(float(np.median(nn)), 3),
            "diff_max": round(float(S.max()), 3),
            "max_pair": [Q[i], Q[j]],
            "same_meaning_en_vi_median": round(float(np.median(same)), 3),
            "same_min": round(float(same.min()), 3),
            "over_0.9_diff": int((S > 0.9).sum() // 2),
            "over_0.8_diff": int((S > 0.8).sum() // 2),
        }
        print(
            f"cache {name}: nearest different question median {out[name]['diff_nn_median']}"
            f" (max {out[name]['diff_max']}) · same meaning EN↔VI median {out[name]['same_meaning_en_vi_median']}"
        )
    return out


def run() -> dict[str, Any]:
    """Run r3, r4 and the semantic-cache measurement and return the result."""
    S = load_index()
    return {
        "env": config.env_info("fastembed", "onnxruntime"),
        "permissions": permissions(S),
        "injection": injection(S),
        "cache_cosine": cache_cosines(),
    }
