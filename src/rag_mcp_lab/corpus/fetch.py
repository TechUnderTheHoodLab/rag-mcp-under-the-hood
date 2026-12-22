"""Download the official PostgreSQL 19 HTML documentation and check its SHA-256.

The archive (about 4 MB) is the same HTML that ships with PostgreSQL packages, so results match the videos.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path

import httpx

from rag_mcp_lab import config


def fetch_docs(dest: Path | None = None, force: bool = False) -> Path:
    """Download, verify and unpack the HTML pages into ``dest`` (default ``config.DOCS_DIR``); return that folder."""
    dest = dest or config.DOCS_DIR
    if dest.exists() and any(dest.glob("*.html")) and not force:
        print(f"already present: {dest} ({len(list(dest.glob('*.html')))} pages)")
        return dest
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "docs.tar.gz"
        print(f"downloading {config.PG_DOCS_URL}")
        with httpx.stream("GET", config.PG_DOCS_URL, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with archive.open("wb") as f:
                for block in r.iter_bytes():
                    f.write(block)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != config.PG_DOCS_SHA256:
            raise RuntimeError(f"SHA-256 mismatch: got {digest}, expected {config.PG_DOCS_SHA256}")
        out = Path(tmp) / "x"
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and "/doc/src/sgml/html/" in m.name]
            tar.extractall(out, members=members, filter="data")
        src = next(out.rglob("limits.html")).parent
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest)
    print(f"saved {len(list(dest.glob('*.html')))} pages to {dest}")
    return dest
