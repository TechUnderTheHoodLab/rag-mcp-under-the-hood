"""Embedding helpers: a disk cache for fastembed output and direct access to the ONNX model's hidden states."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from tokenizers import Encoding, Tokenizer

from rag_mcp_lab import config


def l2(M: np.ndarray) -> np.ndarray:
    """Scale every row (or a single vector) to length 1."""
    return M / np.linalg.norm(M, axis=-1, keepdims=True)


def cache_path(model_name: str, key: str, texts: list[str]):
    """Cache file for one (key, model, texts) triple; the text hash makes stale caches impossible to reuse."""
    h = hashlib.sha1(("\n\x1e".join(texts) + model_name).encode()).hexdigest()[:12]
    return config.CACHE_DIR / f"{key}_{model_name.replace('/', '_')}_{h}.npy"


def embed_cached(emb: Any, model_name: str, key: str, texts: list[str], batch: int = 64) -> tuple[np.ndarray, float]:
    """Embed passages with a disk cache.

    Returns an L2-normalised ``[n, d]`` float32 matrix and the seconds spent (0.0 on a cache hit).
    """
    f = cache_path(model_name, key, texts)
    if f.exists():
        return np.load(f), 0.0
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    M = np.array(list(emb.embed(texts, batch_size=batch)), dtype=np.float32)
    dt = time.perf_counter() - t
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    np.save(f, M)
    return M, dt


def model_dir(emb: Any) -> str:
    """Folder where fastembed stored the ONNX model and tokenizer of a ``TextEmbedding``."""
    return str(emb.model._model_dir)


class Bert:
    """Run fastembed's ONNX file directly to get ``last_hidden_state`` for every token, not just the final vector."""

    def __init__(self, emb: Any, max_len: int):
        """Load the tokenizer (truncating at ``max_len``), an ONNX session and the model's weight tables."""
        d = model_dir(emb)
        self.tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        self.tok.enable_truncation(max_len)
        so = ort.SessionOptions()
        so.intra_op_num_threads = config.THREADS
        self.sess = ort.InferenceSession(f"{d}/model_optimized.onnx", so)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.W = {t.name: numpy_helper.to_array(t) for t in onnx.load(f"{d}/model_optimized.onnx").graph.initializer}
        with open(f"{d}/config.json", encoding="utf-8") as f:
            self.cfg = json.load(f)

    def hidden(self, texts: list[str]) -> tuple[list[Encoding], np.ndarray, np.ndarray]:
        """Return (encodings, last_hidden_state ``[n, L, d]``, attention_mask ``[n, L]``) for a padded batch."""
        self.tok.enable_padding()
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        out = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return enc, out, mask

    def pooled(self, texts: list[str], batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Return two normalised matrices: the [CLS] vector and the mean of real (unpadded) token vectors."""
        cls, mean = [], []
        for i in range(0, len(texts), batch):
            _, h, m = self.hidden(texts[i : i + batch])
            cls.append(h[:, 0])
            mean.append((h * m[..., None]).sum(1) / m.sum(1, keepdims=True))
        return l2(np.concatenate(cls)), l2(np.concatenate(mean))
