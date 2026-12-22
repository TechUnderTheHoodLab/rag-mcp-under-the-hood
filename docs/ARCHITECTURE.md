# Architecture

`rag-mcp-lab` is a small, layered Python package. Every experiment is a pure function (`run() -> dict`)
built from shared, unit-tested pieces; only the CLI touches the file system for results.

## Layers

```mermaid
flowchart TD
    cli["cli.py<br/>list · fetch-docs · run · compare"]
    exp["experiments/<br/>quickstart · p1 · p2 · p3 · p3-walkthrough · p5 · p6 · p7 · p8"]
    chunk["chunking.py<br/>sections · fixed · recursive · structure · semantic · parent–child"]
    metr["metrics.py<br/>hits · recall@k · MRR · nDCG · top-k overlap"]
    retr["retrieval.py<br/>BM25 tokenisers · RRF · ToyIndex"]
    corpus["corpus/<br/>pgdocs · fetch · gold · support_center"]
    emb["embedding.py<br/>embed_cached · Bert (ONNX hidden states)"]
    mcpk["mcpkit/<br/>crm_server · wire · pinning"]
    text["text.py · thermal.py"]
    config["config.py<br/>models · paths · env vars"]

    cli --> exp
    exp --> chunk & metr & retr & mcpk
    chunk --> corpus & emb
    metr --> corpus
    retr --> text
    corpus --> text
    emb --> config
    mcpk --> config
    text --> config
```

A module may import only from its own layer or a lower one. `tests/test_architecture.py` parses every
import and fails on an upward dependency, so the rule cannot rot.

| Layer | Modules | Knows about |
|---|---|---|
| 5 | `cli.py` | everything |
| 4 | `experiments/*` | shared logic, never another experiment (except `quickstart.load_index`) |
| 3 | `chunking.py`, `metrics.py`, `retrieval.py` | corpora, embeddings |
| 2 | `corpus/`, `embedding.py`, `mcpkit/` | text helpers, config |
| 1 | `text.py`, `thermal.py` | config |
| 0 | `config.py` | nothing in the package |

## Data flow (RAG experiments)

```mermaid
flowchart LR
    html["PostgreSQL 19 HTML<br/>data/ (fetch-docs)"] --> parse["pgdocs.parse_page"]
    parse --> pages["pages → sections"]
    pages --> chunks["chunking.*"]
    chunks --> embc["embed_cached<br/>.cache/embeddings/*.npy"]
    gold["corpus/gold.py<br/>30 questions + evidence"] --> score
    embc --> rank["vector · BM25 · RRF · rerank"]
    rank --> score["metrics.*"]
    score --> result["dict → runs/&lt;name&gt;.json"]
    result --> cmp["compare vs results/"]
```

## Data flow (MCP experiments)

- **p7** starts `mcpkit.crm_server` as a child process (`stdio`) and as an HTTP server
  (`streamable-http` on a free localhost port), talks to it with the hand-written client in `mcpkit.wire`,
  and records the exact JSON-RPC lines and latency percentiles.
- **p8** connects in memory (`mcp.client.Client(server)`), measures schema and result tokens, then shows
  how `mcpkit.pinning` detects a changed (poisoned) tool definition.

## Caching and reproducibility

- `embed_cached(emb, model, key, texts)` stores vectors as
  `.cache/embeddings/<key>_<model>_<sha1(texts+model)[:12]>.npy`. Any change to the texts gives a new file,
  so a stale cache can never be reused by mistake.
- The 260-page subset is chosen with `random.Random(0)`; noise for scan timings uses `default_rng(0)`.
- `results/` holds the published runs. `rag-mcp-lab compare <name>` diffs a new run against them and ignores
  timings, environment and SDK versions.

## Cross-platform notes

- Paths use `pathlib`; every text file is read and written as UTF-8.
- Subprocesses use `sys.executable -m rag_mcp_lab.mcpkit.crm_server`, so no shell is needed.
- `thermal.py` reads `pmset` only on macOS; elsewhere it is a no-op (`RAG_LAB_REST=0` disables rests).
- Claude Code hooks are Python scripts started with `uv run`, so they work in PowerShell, cmd and bash.
