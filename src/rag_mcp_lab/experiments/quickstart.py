"""Quickstart on the toy corpus (no PostgreSQL docs needed, about 30 seconds on a laptop CPU).

r1. Structure chunks (by heading) vs naive 160-character windows, scored with hybrid retrieval.
r2. BM25 vs vector (bge-small-en-v1.5) vs hybrid (RRF) vs hybrid + cross-encoder rerank, per question kind.
"""

from __future__ import annotations

import time
from typing import Any

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from rag_mcp_lab import config
from rag_mcp_lab.chunking import toy_fixed, toy_structure
from rag_mcp_lab.corpus.support_center import QUESTIONS
from rag_mcp_lab.metrics import fact_hit
from rag_mcp_lab.retrieval import ToyIndex

METHODS = ("bm25_rank", "vec_rank", "hybrid_rank", "rerank")


def evaluate(idx: ToyIndex, method: str, ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    """recall@k and MRR (top 10) of one ranking method, overall and per question kind."""
    res: dict[str, dict[str, Any]] = {}
    for q, fact, kind in QUESTIONS:
        r = getattr(idx, method)(q)
        pos = next((p for p, i in enumerate(r[:10]) if fact_hit(idx.c[i]["text"], fact)), None)
        for key in (kind, "all"):
            d = res.setdefault(key, {"n": 0, "mrr": 0.0, **{f"recall{k}": 0 for k in ks}})
            d["n"] += 1
            d["mrr"] += 0 if pos is None else 1 / (pos + 1)
            for k in ks:
                d[f"recall{k}"] += pos is not None and pos < k
    return {kind: {m: round(v / d["n"], 3) if m != "n" else v for m, v in d.items()} for kind, d in res.items()}


def load_index(chunks: list[dict[str, Any]] | None = None) -> ToyIndex:
    """Build a ToyIndex over structure chunks (or the given chunks) with the default models."""
    emb = TextEmbedding(config.EMBED_MODEL, threads=config.THREADS)
    rr = TextCrossEncoder(config.RERANK_MODEL, threads=config.THREADS)
    return ToyIndex(chunks or toy_structure(), emb, rr)


def run() -> dict[str, Any]:
    """Run r1 and r2 and return the result."""
    R: dict[str, Any] = {"env": config.env_info("fastembed", "onnxruntime", "rank_bm25")}
    s_chunks, f_chunks = toy_structure(), toy_fixed()
    t0 = time.perf_counter()
    S = load_index(s_chunks)
    F = ToyIndex(f_chunks, S.emb, S.rr)
    R["r1"] = {
        "chunks": {"structure": len(s_chunks), "fixed_160": len(f_chunks)},
        "embed_s": round(time.perf_counter() - t0, 2),
        "hybrid": {"structure": evaluate(S, "hybrid_rank")["all"], "fixed_160": evaluate(F, "hybrid_rank")["all"]},
    }
    for name, e in R["r1"]["hybrid"].items():
        print(
            f"r1 hybrid on {name:10s} chunks: R@1 {e['recall1']:.3f}  R@3 {e['recall3']:.3f}"
            f"  R@5 {e['recall5']:.3f}  MRR {e['mrr']:.3f}"
        )
    R["r2"] = {m: evaluate(S, m) for m in METHODS}
    for m, e in R["r2"].items():
        print(
            f"r2 {m:12s} R@1 {e['all']['recall1']:.3f}  MRR {e['all']['mrr']:.3f}"
            f" | exact {e['exact']['recall1']:.3f} · paraphrase {e['paraphrase']['recall1']:.3f}"
            f" · mixed {e['mixed']['recall1']:.3f}"
        )
    t0 = time.perf_counter()
    for q, _, _ in QUESTIONS:
        S.rerank(q)
    R["r2_rerank_ms_per_query"] = round(1000 * (time.perf_counter() - t0) / len(QUESTIONS))
    print(f"hybrid + rerank: {R['r2_rerank_ms_per_query']} ms per question (CPU)")
    return R
