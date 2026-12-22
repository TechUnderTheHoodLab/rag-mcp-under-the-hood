"""Part 3 · Embeddings inside out: open a real embedding model and measure choices when picking or shrinking one.

Corpus and questions as in Part 2: the 260-page subset, structure chunks with heading path (1000 chars),
30 GOLD questions.

a. Inside bge-small: tokens of a real chunk, embedding table size, parameter count, token vectors before /
   after 12 layers, the same word in two contexts.
b. Pooling: [CLS] vector (how BGE was trained) vs mean of token vectors → recall.
c. Length limits: chunks over 512 tokens (bge) / 128 tokens (multilingual MiniLM) lose their tail.
d. Vietnamese: the 30 questions translated; bge-small (English) vs paraphrase-multilingual-MiniLM-L12-v2.
e. Matryoshka-style truncation on bge-small: 384 → 32 dimensions.
f. Quantisation: float32 / float16 / int8 / binary / binary + float rescoring; bytes, recall, top-10
   agreement and time to scan 200,000 vectors.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from tokenizers import Tokenizer

from rag_mcp_lab import config, thermal
from rag_mcp_lab.chunking import Chunk, structure
from rag_mcp_lab.config import EMBED_MODEL, MULTILINGUAL_MODEL
from rag_mcp_lab.corpus import pgdocs
from rag_mcp_lab.corpus.gold import GOLD, VI, subset_pages
from rag_mcp_lab.embedding import Bert, embed_cached, l2, model_dir
from rag_mcp_lab.metrics import hits, popcount_sim, score, topk_overlap

REST = 15
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def no_ranks(d: dict[str, Any]) -> dict[str, Any]:
    """Copy of a score dict without the per-question ranks (for printing)."""
    return {k: v for k, v in d.items() if k != "ranks"}


def internals(bert: Bert, chunks: list[Chunk]) -> dict[str, Any]:
    """A. Open bge-small on one real chunk and one real question from the PostgreSQL corpus."""
    ch = next(
        c for c in chunks if c["file"] == "runtime-config-logging.html" and "log_min_duration_statement" in c["text"]
    )
    enc, _h, _ = bert.hidden([ch["text"]])
    toks = [t for t in enc[0].tokens if t != "[PAD]"]
    W = bert.W
    word = next(v for v in W.values() if v.ndim == 2 and v.shape[0] == bert.cfg["vocab_size"])
    params = int(sum(v.size for v in W.values()))
    q = GOLD[28][0]  # "How do I log only the slow queries?"
    e = bert.tok.encode(q)
    qtok = e.tokens
    before = l2(word[e.ids].astype(np.float32))  # table lookup, no context yet
    _, hq, _ = bert.hidden([q])
    after = l2(hq[0, : len(qtok)])
    s1, s2 = "The server holds a lock on the table.", "Please lock the door when you leave."
    vs = []
    for s in (s1, s2):  # the same word in two sentences with different meanings
        en, hs, _ = bert.hidden([s])
        vs.append(l2(hs[0, en[0].tokens.index("lock")]))
    cfg = bert.cfg
    return {
        "chunk": ch["text"][:400],
        "chunk_file": ch["file"],
        "chunk_tokens": len(toks),
        "tokens_head": toks[:40],
        "vocab": cfg["vocab_size"],
        "dim": cfg["hidden_size"],
        "layers": cfg["num_hidden_layers"],
        "heads": cfg["num_attention_heads"],
        "ffn": cfg["intermediate_size"],
        "params": params,
        "word_table_mb_fp32": round(word.size * 4 / 2**20, 1),
        "word_table_dtype": str(word.dtype),
        "question": q,
        "q_tokens": qtok,
        "sim_before": np.round(before @ before.T, 2).tolist(),
        "sim_after": np.round(after @ after.T, 2).tolist(),
        "lock_sentences": [s1, s2],
        "lock_cos_context": round(float(vs[0] @ vs[1]), 3),
        "cls_norm_raw": round(float(np.linalg.norm(hq[0, 0])), 2),
    }


def token_lengths(tok: Tokenizer, texts: list[str], limit: int) -> dict[str, Any]:
    """Token counts of ``texts`` without truncation: how many exceed ``limit`` and what share of tokens is lost."""
    t = Tokenizer.from_str(tok.to_str())  # copy, so the caller's tokenizer keeps its settings
    t.no_truncation()
    t.no_padding()
    n = np.array([len(e.ids) for e in t.encode_batch(texts)])
    return {
        "limit": limit,
        "over": int((n > limit).sum()),
        "median": int(np.median(n)),
        "p90": int(np.percentile(n, 90)),
        "max": int(n.max()),
        "lost_token_share": round(float(np.clip(n - limit, 0, None).sum() / n.sum()), 3),
    }


def median_ms(fn: Callable[[], Any], n: int = 20) -> float:
    """Median time in milliseconds of ``n`` calls after one warm-up call."""
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return round(float(np.median(ts)) * 1000, 2)


def run() -> dict[str, Any]:
    """Run a–f and return the result."""
    R: dict[str, Any] = {"env": config.env_info("fastembed", "onnxruntime", "numpy")}
    sub = subset_pages(pgdocs.load_pages(True))
    chunks = structure(sub, 1000, True)
    H = hits(chunks)
    texts = [c["text"] for c in chunks]
    questions = [q for q, _, _ in GOLD]
    R["corpus"] = {"pages": len(sub), "chunks": len(chunks), "questions": len(GOLD)}
    print("corpus", R["corpus"], flush=True)

    # a. inside bge-small
    bge = TextEmbedding(EMBED_MODEL, threads=config.THREADS)
    bert = Bert(bge, 512)
    R["internals"] = internals(bert, chunks)
    print("internals", {k: v for k, v in R["internals"].items() if not k.startswith("sim")}, flush=True)

    # b. pooling: [CLS] vs mean, running the ONNX model directly (cached)
    Mf, _ = embed_cached(bge, EMBED_MODEL, "p2_structure_1000", texts)  # fastembed output, shared with Part 2
    Qen = l2(np.array(list(bge.query_embed(questions)), dtype=np.float32))
    f_cls, f_mean = config.CACHE_DIR / "p3_bge_cls.npy", config.CACHE_DIR / "p3_bge_mean.npy"
    if not f_mean.exists():
        thermal.cool(REST)
        t = time.perf_counter()
        C, Mn = bert.pooled(texts)
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(f_cls, C)
        np.save(f_mean, Mn)
        print(f"  pooled {time.perf_counter() - t:.1f} s", flush=True)
    C, Mn = np.load(f_cls), np.load(f_mean)
    Qc, Qm = bert.pooled([BGE_QUERY_PREFIX + q for q in questions])
    R["pooling"] = {
        "cls_vs_fastembed_cos_min": round(float(np.min(np.sum(C * Mf, 1))), 6),
        "cls_vs_mean_cos_median": round(float(np.median(np.sum(C * Mn, 1))), 3),
        "cls": score(Qc @ C.T, H),
        "mean": score(Qm @ Mn.T, H),
    }
    print("pooling", {k: no_ranks(v) if isinstance(v, dict) else v for k, v in R["pooling"].items()}, flush=True)

    # c. length: tokens per chunk with truncation switched off (fastembed's tokenizer.json truncates by itself)
    multi = TextEmbedding(MULTILINGUAL_MODEL, threads=config.THREADS)
    mt = Tokenizer.from_file(f"{model_dir(multi)}/tokenizer.json")
    btok = Tokenizer.from_file(f"{model_dir(bge)}/tokenizer.json")
    R["length"] = {
        "bge": token_lengths(btok, texts, 512),
        "multi": token_lengths(mt, texts, 128),
        "chunks": len(texts),
        "note": "counted without truncation (fastembed's tokenizer.json has truncation built in)",
    }
    print("length", R["length"], flush=True)

    # d. Vietnamese: two models x two question languages
    thermal.cool(REST)
    Mm, dt_m = embed_cached(multi, MULTILINGUAL_MODEL, "p3_structure_1000", texts)
    small = structure(sub, 400, True)  # chunks that fit MiniLM's 128 tokens
    Ms, dt_s = embed_cached(multi, MULTILINGUAL_MODEL, "p3_structure_400", [c["text"] for c in small])
    Hs = hits(small)
    Qvi_b = l2(np.array(list(bge.query_embed(VI)), dtype=np.float32))
    Qen_m = l2(np.array(list(multi.query_embed(questions)), dtype=np.float32))
    Qvi_m = l2(np.array(list(multi.query_embed(VI)), dtype=np.float32))
    ex = VI[28]
    R["vietnamese"] = {
        "example_vi": ex,
        "example_en": GOLD[28][0],
        "bge_tokens_vi": btok.encode(ex).tokens,
        "multi_tokens_vi": mt.encode(ex).tokens,
        "tokens_per_question": {
            "bge_en": float(np.mean([len(btok.encode(q).ids) for q in questions])),
            "bge_vi": float(np.mean([len(btok.encode(q).ids) for q in VI])),
            "multi_en": float(np.mean([len(mt.encode(q).ids) for q in questions])),
            "multi_vi": float(np.mean([len(mt.encode(q).ids) for q in VI])),
        },
        "cos_en_vi_median": {
            "bge": round(float(np.median(np.sum(Qen * Qvi_b, 1))), 3),
            "multi": round(float(np.median(np.sum(Qen_m * Qvi_m, 1))), 3),
        },
        "embed_s_multi_1000": round(dt_m, 1),
        "embed_s_multi_400": round(dt_s, 1),
        "chunks_400": len(small),
        "bge_en": score(Qen @ Mf.T, H),
        "bge_vi": score(Qvi_b @ Mf.T, H),
        "multi_en": score(Qen_m @ Mm.T, H),
        "multi_vi": score(Qvi_m @ Mm.T, H),
        "multi400_en": score(Qen_m @ Ms.T, Hs),
        "multi400_vi": score(Qvi_m @ Ms.T, Hs),
    }
    print(
        "vietnamese",
        {
            k: no_ranks(v) if isinstance(v, dict) and "ranks" in v else v
            for k, v in R["vietnamese"].items()
            if "tokens_vi" not in k
        },
        flush=True,
    )

    # e. truncating dimensions (bge-small was not trained with Matryoshka loss)
    R["truncate"] = []
    for d in (384, 256, 192, 128, 64, 32):
        S = l2(Qen[:, :d]) @ l2(Mf[:, :d]).T
        R["truncate"].append(
            {"dim": d, "bytes": d * 4, **no_ranks(score(S, H)), "top10_overlap": round(topk_overlap(S, Qen @ Mf.T), 3)}
        )
        print("  dim", R["truncate"][-1], flush=True)

    # f. quantisation
    S32 = Qen @ Mf.T
    S16 = (Qen.astype(np.float16) @ Mf.astype(np.float16).T).astype(np.float32)
    lo, hi = Mf.min(0), Mf.max(0)  # int8: one [min, max] range per dimension → 256 levels
    scale = (hi - lo) / 255
    M8 = np.round((Mf - lo) / scale).astype(np.uint8)
    S8 = Qen @ (M8.astype(np.float32) * scale + lo).T
    Mb, Qb = np.packbits(Mf > 0, axis=1), np.packbits(Qen > 0, axis=1)  # binary: sign only, 384 bits = 48 bytes
    Sb = popcount_sim(Qb, Mb, 384).astype(np.float32)
    Sr = np.full_like(S32, -9.0)  # binary picks 40 candidates, float32 rescoring orders them
    for qi in range(len(GOLD)):
        cand = np.argsort(-Sb[qi], kind="stable")[:40]
        Sr[qi, cand] = S32[qi, cand]
    R["quant"] = []
    for name, S, b in (
        ("float32", S32, 1536),
        ("float16", S16, 768),
        ("int8", S8, 384),
        ("binary", Sb, 48),
        ("binary+rescore40", Sr, 48),
    ):
        R["quant"].append(
            {
                "name": name,
                "bytes": b,
                "gib_per_million": round(b * 1e6 / 2**30, 3),
                **no_ranks(score(S, H)),
                "top10_overlap": round(topk_overlap(S, S32), 3),
            }
        )
        print("  quant", R["quant"][-1], flush=True)

    # brute-force scan time over 200,000 vectors (corpus tiled + small noise; for speed only)
    thermal.cool(REST)
    rng = np.random.default_rng(0)
    N = 200_000
    noise = 0.01 * rng.standard_normal((N, Mf.shape[1]), dtype=np.float32)
    big = l2(np.tile(Mf, (N // len(Mf) + 1, 1))[:N] + noise).astype(np.float32)
    big16, bigb = big.astype(np.float16), np.packbits(big > 0, axis=1)
    big8 = np.round((big - lo) / scale).clip(0, 255).astype(np.uint8)
    q, qb = Qen[:1], Qb[:1]
    R["scan_200k_ms"] = {
        "float32": median_ms(lambda: np.argpartition(-(big @ q[0]), 10)[:10]),
        "float16": median_ms(lambda: np.argpartition(-(big16 @ q[0].astype(np.float16)), 10)[:10]),
        "int8": median_ms(lambda: np.argpartition(-(big8 @ (q[0] * scale)), 10)[:10]),
        "binary": median_ms(
            lambda: np.argpartition(np.bitwise_count(np.bitwise_xor(bigb, qb[0])).sum(1, dtype=np.int32), 10)[:10]
        ),
        "n": N,
        "note": "numpy, 1 query, top 10; int8 multiplies uint8 by query x scale (the constant lo term is dropped)",
    }
    print("scan", R["scan_200k_ms"], flush=True)

    # does the BGE query instruction help? fastembed's query_embed does NOT add it, so embed both ways
    R["query_prefix"] = {"fastembed_query_embed_adds_prefix": False}
    for name, qs in (("no_prefix", questions), ("prefix", [BGE_QUERY_PREFIX + q for q in questions])):
        Qp = l2(np.array(list(bge.embed(qs)), dtype=np.float32))
        R["query_prefix"][name] = no_ranks(score(Qp @ Mf.T, H))
    print("query_prefix", R["query_prefix"], flush=True)
    return R
