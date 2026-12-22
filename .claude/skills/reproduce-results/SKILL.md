---
name: reproduce-results
description: Rerun rag-mcp-lab experiments and verify that the numbers still match the published results in results/ (timings ignored). Use after refactors, dependency upgrades or on a new machine.
---

# Reproduce the published results

1. `uv sync` (exact versions from `uv.lock`).
2. If any chosen experiment has `docs = yes` in `uv run rag-mcp-lab list`, run `uv run rag-mcp-lab fetch-docs`.
3. Run experiments **one at a time** (they are CPU-heavy):
   `uv run rag-mcp-lab run quickstart p6 p7 p8` (seconds), then `p5`, then `p1`, `p2`, `p3` if needed.
   The first run of p2/p3 embeds tens of thousands of chunks; later runs hit `.cache/embeddings/`.
4. For each: `uv run rag-mcp-lab compare <name>`. Exit code 0 = identical apart from timings.
5. Report differences honestly. Expected sources of drift: a different `fastembed`, `onnxruntime`,
   `tokenizers` or `mcp` version (see each result's `env`), or a different CPU instruction set changing the
   last float digit. Never "fix" a difference by editing `results/`.
