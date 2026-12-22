"""Part 3 · One chunk through BAAI/bge-small-en-v1.5 (fastembed's ONNX file), step by step. Toy corpus.

e1. Text → WordPiece tokens → token ids.
e2. Token id → first vector: word embedding row + position + token type, then LayerNorm.
e3. 12 transformer layers → ``last_hidden_state``: one context-dependent 384-dim vector per token.
e4. Whole chunk → ONE vector: [CLS] (how BGE is trained) vs mean pooling; L2 normalisation; matches fastembed.
e5. Storage: what a vector-DB record holds and costs; one million chunks; float16 / int8; ColBERT.
e6. Question → vector → cosine (dot product, vectors are normalised) with every chunk → top k.
e7. Top k into the LLM prompt (token count): the LLM never searches, the application or a tool call does.
e8. The 512-token limit: everything after it is cut and never reaches the vector.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from rag_mcp_lab import config
from rag_mcp_lab.chunking import toy_structure
from rag_mcp_lab.corpus.support_center import DOCS
from rag_mcp_lab.embedding import Bert, l2
from rag_mcp_lab.text import encoder

QUESTION = "I was billed twice this month, how do I get my money back?"


def head(v: np.ndarray, n: int = 6) -> str:
    """First ``n`` numbers of a vector, formatted for printing."""
    return "[" + ", ".join(f"{x:+.3f}" for x in v[:n]) + ", …]"


def encode(bert: Bert, text: str) -> tuple[list[str], list[int], np.ndarray]:
    """Tokenise one text and run the model; return (tokens, ids, last_hidden_state ``[n, 384]``)."""
    enc, h, _ = bert.hidden([text])
    return enc[0].tokens, enc[0].ids, h[0]


def run() -> dict[str, Any]:
    """Run e1–e8 on a real chunk of the toy corpus and return the numbers shown in the video."""
    fe = TextEmbedding(config.EMBED_MODEL, threads=config.THREADS)
    bert = Bert(fe, 512)
    W = bert.W
    chunks = toy_structure()
    text = next(c for c in chunks if c["text"].startswith("Billing and payments > Refunds"))["text"]
    print("chunk:", text.replace("\n", " ⏎ ")[:200])

    # e1
    toks, ids, H = encode(bert, text)
    print(f"\ne1 WordPiece vocabulary {bert.tok.get_vocab_size():,} tokens · this chunk → {len(ids)} tokens")
    print("  ", " ".join(toks[:24]), "…")
    print(
        f"   [CLS]={ids[0]} starts, [SEP]={ids[-1]} ends · words split into '##' pieces:"
        f" {[t for t in toks if t.startswith('##')][:6]}"
    )

    # e2
    we = W["embeddings.word_embeddings.weight"]
    pe = W["embeddings.position_embeddings.weight"]
    te = W["embeddings.token_type_embeddings.weight"]
    g, b = W["embeddings.LayerNorm.weight"].astype(np.float32), W["embeddings.LayerNorm.bias"].astype(np.float32)
    k = 1  # first token after [CLS]
    x = we[ids[k]].astype(np.float32) + pe[k].astype(np.float32) + te[0].astype(np.float32)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-12) * g + b
    print(
        f"\ne2 word table {we.shape[0]:,} x {we.shape[1]} ({we.dtype}) · positions {pe.shape[0]} x {pe.shape[1]}"
        f" · whole model {sum(a.size for a in W.values()):,} parameters"
    )
    print(f"   token '{toks[k]}' (id {ids[k]}) → row {ids[k]}: {head(we[ids[k]].astype(np.float32))}")
    print(f"   + position[{k}] + token_type[0] → LayerNorm → input to layer 1: {head(x)}")

    # e3
    print(f"\ne3 12 transformer layers → last_hidden_state {H.shape} = {len(ids)} tokens x 384")
    for j in (0, 1, 2, len(ids) - 1):
        print(f"   {toks[j]:>12}: {head(H[j])}  |v|={np.linalg.norm(H[j]):.2f}")
    s1, s2 = "Charge the router battery overnight before first use.", "There is no charge for a technician visit."
    t1, _, h1 = encode(bert, s1)
    t2, _, h2 = encode(bert, s2)
    charge_cos = float(l2(h1[t1.index("charge")]) @ l2(h2[t2.index("charge")]))
    print(f"   the same token 'charge' in two sentences: cosine {charge_cos:.3f} (a table lookup would give 1.000)")

    # e4
    cls, mean = l2(H[0]), l2(H.mean(0))
    fev = np.array(next(iter(fe.embed([text]))))
    print(f"\ne4 [CLS] + L2: {head(cls)} · mean pooling: {head(mean)} · cosine(CLS, mean) = {cls @ mean:.3f}")
    print(f"   fastembed output · cosine with [CLS] = {fev @ cls:.6f} → fastembed uses [CLS] for BGE")

    # e5
    n = 1_000_000
    print(f"\ne5 one record: id + float32[384] ({384 * 4:,} B) + text ({len(text.encode()):,} B) + metadata")
    print(
        f"   {n:,} chunks: float32 {n * 384 * 4 / 2**30:.2f} GiB · float16 {n * 384 * 2 / 2**30:.2f} GiB"
        f" · int8 {n * 384 / 2**30:.2f} GiB · 1-bit {n * 384 / 8 / 2**20:.0f} MiB (no HNSW index, no text)"
    )
    print(
        f"   ColBERT (one 128-dim vector per token): {len(ids) * 128 * 2:,} B float16,"
        f" {len(ids) * 128 * 2 / (384 * 4):.0f}x one float32 chunk vector"
    )

    # e6
    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    M = np.array(list(fe.embed(texts)))  # [27, 384], rows already normalised
    t_idx = time.perf_counter() - t0
    qt, qi, qH = encode(bert, QUESTION)
    qv = l2(qH[0])
    t0 = time.perf_counter()
    scores = M @ qv  # cosine = dot product because both have length 1
    t_search = time.perf_counter() - t0
    top = np.argsort(-scores)[:3]
    print(f"\ne6 '{QUESTION}' → {len(qi)} tokens → one 384-dim [CLS] vector")
    print(f"   embedding {len(texts)} chunks took {t_idx:.2f} s · brute-force search {1e6 * t_search:.0f} µs")
    for r, i in enumerate(top, 1):
        print(f"   top {r}: cosine {scores[i]:.3f} · {texts[i].splitlines()[0]}")
    rng = np.random.default_rng(0)
    big = rng.standard_normal((200_000, 384), dtype=np.float32)
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    big @ qv  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        np.argpartition(-(big @ qv), 5)[:5]
    t_big = (time.perf_counter() - t0) / 5
    print(
        f"   brute force over 200,000 vectors: {1000 * t_big:.1f} ms → 10 million ≈ {50 * t_big:.1f} s;"
        " that is why vector databases use ANN indexes (HNSW, IVF)"
    )

    # e7
    enc = encoder()
    ctx = "\n\n".join(f"[{r}] {texts[i]}" for r, i in enumerate(top, 1))
    prompt = (
        "Answer using only the quoted documents. Cite them as [n]. If they do not contain the answer, say so.\n\n"
        f"<documents>\n{ctx}\n</documents>\n\nQuestion: {QUESTION}"
    )
    whole = sum(len(enc.encode(t)) for t in texts)
    print(
        f"\ne7 prompt = instructions + 3 chunks + question = {len(enc.encode(prompt))} tokens (o200k_base);"
        f" the whole toy corpus is {whole:,} tokens. The LLM only ever sees the TEXT of the chosen chunks."
    )

    # e8
    long = " ".join(DOCS[d][1] for d in DOCS) * 2
    cut = len(bert.tok.encode(long).ids)
    print(f"\ne8 a {len(long):,}-character text is cut to {cut} tokens: nothing after token 512 reaches the vector")

    return {
        "tokens": toks,
        "ids": ids,
        "row": we[ids[1]].astype(float).round(3).tolist()[:6],
        "lnx": x.round(3).tolist()[:6],
        "H_shape": list(H.shape),
        "H_rows": {toks[j]: H[j].round(3).tolist()[:6] for j in (0, 1, 2)},
        "H_slice": H[:12, :24].round(3).tolist(),
        "cls24": cls.round(3).tolist()[:24],
        "cls": cls.round(3).tolist()[:6],
        "mean": mean.round(3).tolist()[:6],
        "cls_mean": round(float(cls @ mean), 3),
        "charge_cos": round(charge_cos, 3),
        "fe_cls": round(float(fev @ cls), 6),
        "q": QUESTION,
        "q_tokens": qt,
        "scores": {texts[i].splitlines()[0]: round(float(scores[i]), 3) for i in range(len(texts))},
        "prompt_tokens": len(enc.encode(prompt)),
        "corpus_tokens": whole,
        "brute_ms_200k": round(1000 * t_big, 1),
        "truncated_tokens": cut,
    }
