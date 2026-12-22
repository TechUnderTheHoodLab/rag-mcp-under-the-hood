---
name: upgrade-dependencies
description: Upgrade Python dependencies of rag-mcp-lab with uv, verify the latest versions, and check that published numbers did not change.
---

# Upgrade dependencies

1. See what is outdated: `uv tree --outdated --depth 1`.
2. Upgrade one package at a time: `uv lock --upgrade-package <name>` then `uv sync`.
   Raise the lower bound in `pyproject.toml` with `uv add "<name>>=<new>"` when the code needs the new version.
3. `uv run ruff check . && uv run pytest -q`.
4. Run the fast experiments and compare (see the `reproduce-results` skill): `quickstart`, `p6`, `p7`, `p8`.
   For `fastembed`, `onnxruntime`, `tokenizers` or `numpy` upgrades also run `p5`.
5. If numbers move, do not commit silently: tell the user which values moved and by how much.
6. Commit `pyproject.toml` and `uv.lock` together.
