"""One module per video part. Each module exposes ``run() -> dict`` and saves its result to ``runs/``.

``EXPERIMENTS`` maps a short name to (module, one-line summary, needs the PostgreSQL docs, rough run time).
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import NamedTuple


class Experiment(NamedTuple):
    """Registry entry for one experiment."""

    module: str
    summary: str
    needs_docs: bool
    runtime: str


EXPERIMENTS: dict[str, Experiment] = {
    "quickstart": Experiment("quickstart", "Toy corpus: chunking + BM25 / vector / hybrid / rerank", False, "~30 s"),
    "p1": Experiment("p1_why_rag", "Why RAG: corpus tokens, ingest and query timings", True, "~10 min first run"),
    "p2": Experiment(
        "p2_chunking", "Chunking: 7 strategies, size and overlap sweeps, re-embed cost", True, "~40 min first run"
    ),
    "p3": Experiment(
        "p3_embeddings", "Embeddings: internals, pooling, length, Vietnamese, quantisation", True, "~30 min first run"
    ),
    "p3-walkthrough": Experiment("p3_walkthrough", "One chunk through bge-small, step by step", False, "~20 s"),
    "p5": Experiment("p5_retrieval", "Retrieval: BM25 vs vector vs hybrid vs rerank, parameter sweeps", True, "~2 min"),
    "p6": Experiment(
        "p6_production", "Production: permission filters, prompt injection, semantic cache", False, "~30 s"
    ),
    "p7": Experiment(
        "p7_mcp_inside", "MCP on the wire: real JSON-RPC, stdio vs Streamable HTTP latency", False, "~20 s"
    ),
    "p8": Experiment("p8_mcp_production", "MCP in production: result size, tool poisoning, pinning", False, "~5 s"),
}


def load(name: str) -> ModuleType:
    """Import the module of experiment ``name``."""
    return import_module(f"rag_mcp_lab.experiments.{EXPERIMENTS[name].module}")
