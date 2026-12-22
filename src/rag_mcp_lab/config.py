"""Paths, model names and other settings shared by every experiment.

All paths can be overridden with environment variables so the lab runs the same on a laptop and in CI.
"""

from __future__ import annotations

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any


def load_dotenv(path: Path | None = None) -> None:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ`` without overriding existing variables.

    Blank lines and ``#`` comments are skipped; matching single or double quotes around a value are removed.
    Standard library only, so it behaves the same on Linux, macOS and Windows.
    """
    path = path or Path(os.environ.get("RAG_LAB_ENV_FILE", ".env"))
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (x.strip() for x in line.removeprefix("export ").split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv()

# --- models (all run on CPU through fastembed / ONNX Runtime) ---------------------------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
TOKEN_ENCODING = "o200k_base"
THREADS = int(os.environ.get("RAG_LAB_THREADS", "4"))

# --- PostgreSQL 19 documentation (PostgreSQL License) -----------------------------------------------------------
PG_VERSION = "19.0"
PG_DOCS_URL = f"https://ftp.postgresql.org/pub/source/v{PG_VERSION}/postgresql-{PG_VERSION}-docs.tar.gz"
PG_DOCS_SHA256 = "e0a4d43e73a3179bb69acd1d17f74cecf93703ad8796868a019ba8e0d400db0e"

# --- folders ----------------------------------------------------------------------------------------------------
ROOT = Path(os.environ.get("RAG_LAB_ROOT", Path.cwd()))
DOCS_DIR = Path(os.environ.get("RAG_LAB_DOCS", ROOT / "data" / f"postgresql-{PG_VERSION}" / "html"))
CACHE_DIR = Path(os.environ.get("RAG_LAB_CACHE", ROOT / ".cache" / "embeddings"))
RUNS_DIR = Path(os.environ.get("RAG_LAB_RUNS", ROOT / "runs"))


def env_info(*packages: str) -> dict[str, Any]:
    """Return the machine type and installed versions of the given packages, stored with every result."""
    info: dict[str, Any] = {"machine": platform.machine(), "python": platform.python_version(), "threads": THREADS}
    for p in packages:
        info[p] = version(p)
    return info


def save_result(name: str, data: dict[str, Any]) -> Path:
    """Write one experiment's result as pretty JSON to ``RUNS_DIR/<name>.json`` and return the path."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
