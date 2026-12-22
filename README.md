# RAG & MCP Under the Hood: the lab

[![CI](https://github.com/TechUnderTheHoodLab/rag-mcp-under-the-hood/actions/workflows/ci.yml/badge.svg)](https://github.com/TechUnderTheHoodLab/rag-mcp-under-the-hood/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![uv](https://img.shields.io/badge/packaging-uv-purple)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

This repo holds the code and measured results behind the 8-part video series **RAG & MCP Explained: From
Chunking to Production**, from the YouTube channel *Tech Under the Hood* (`@TechUnderTheHoodLab`).

You do not have to take a slide's word for it. Every number in the series was produced by the code in this
repo, on a laptop CPU, with open models and open data. Each run is stored in [`results/`](results/), and
`rag-mcp-lab compare` shows whether your run matches it.

- **RAG.** These experiments measure chunking, embeddings, BM25, hybrid search with Reciprocal Rank Fusion,
  and cross-encoder reranking. They also cover permission filters, prompt injection and semantic caching.
  The test data is the PostgreSQL 19 documentation (1,145 pages, 1.6 M tokens) with 30 questions whose answers
  are checked word for word.
- **MCP (Model Context Protocol).** These experiments capture the real JSON-RPC messages, compare stdio and
  Streamable HTTP latency, and measure what tool schemas and tool results cost in tokens. They also show tool
  poisoning, rug pulls, and how pinning tool definitions catches them.
- **No API keys, no GPU, no LLM calls.** Models run locally through ONNX Runtime on Linux, macOS and Windows.

## 📺 Watch the series

| Part | Video | Reproduce |
|---|---|---|
| 1 | [RAG Explained: Why Not Just Paste the Whole Manual?](https://youtu.be/odeGDUrbcoE) | `uv run rag-mcp-lab run p1` |
| 2 | [RAG Chunking Explained: Overlap Took Recall From 47% to 63%](https://youtu.be/G8elPkuPweQ) | `uv run rag-mcp-lab run p2` |
| 3 | [How Embeddings Work: The Limit That Cut 75% of Our Chunks](https://youtu.be/OcJMvIxB3to) | `uv run rag-mcp-lab run p3` · `p3-walkthrough` |
| 4 | [Vector Search Explained: HNSW, IVF and the Filter Trap](https://youtu.be/8vgkImAg9ws) | published benchmarks, cited in the video |
| 5 | [Hybrid Search for RAG: BM25 + Vectors + Re-ranking, Measured](https://youtu.be/3ZkUqzOgQ6o) | `uv run rag-mcp-lab run p5` |
| 6 | [RAG Security: Our Bot Leaked Internal Docs 22 of 30 Times](https://youtu.be/Usl5PxsUjCs) | `uv run rag-mcp-lab run p6` |
| 7 | [MCP Explained: Inside a Real Tool Call, Byte by Byte](https://youtu.be/LBB0XJ0CI_8) | `uv run rag-mcp-lab run p7` |
| 8 | [MCP in Production: 58 Tools Ate 55K Tokens Before Hello](https://youtu.be/u6q6NTLYZl0) | `uv run rag-mcp-lab run p8` |

New parts go live every few days until early January; a link shows "Video unavailable" until its release.

---

## Contents

- [Watch the series](#-watch-the-series)
- [Quick start](#quick-start)
- [Installation](#installation-linux-macos-windows)
- [Running the experiments](#running-the-experiments)
- [What each experiment measures](#what-each-experiment-measures)
- [Headline results](#headline-results)
- [Project layout](#project-layout)
- [How reproducibility works](#how-reproducibility-works)
- [Configuration](#configuration)
- [Development](#development)
- [Working with AI coding assistants](#working-with-ai-coding-assistants)
- [Troubleshooting](#troubleshooting)
- [Data and licences](#data-and-licences)
- [Glossary](#glossary)

---

## Quick start

```bash
git clone https://github.com/TechUnderTheHoodLab/rag-mcp-under-the-hood.git
cd rag-mcp-under-the-hood
uv sync                              # Python 3.14 + exact dependency versions from uv.lock
uv run rag-mcp-lab run p7 p8         # MCP experiments: ~20 s, no downloads
uv run rag-mcp-lab compare p7        # "identical to the published result"
uv run rag-mcp-lab run quickstart    # first RAG run: downloads ~150 MB of ONNX models once
```

## Installation (Linux, macOS, Windows)

The only tool you need is **[uv](https://docs.astral.sh/uv/)**. It installs the right Python (3.14) by
itself and builds a virtual environment from the lock file.

| OS | Install uv |
|---|---|
| Linux / macOS | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| macOS (Homebrew) | `brew install uv` |
| Windows (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Windows (winget) | `winget install --id=astral-sh.uv -e` |

Then, in the repo folder:

```bash
uv sync           # creates .venv/ with the exact versions in uv.lock
uv run rag-mcp-lab --version
```

`uv run` works the same in bash, zsh, PowerShell and cmd, and you never need to activate the environment.
If you prefer to activate it anyway, run `source .venv/bin/activate` on Linux and macOS, or
`.venv\Scripts\activate` on Windows, and then call `rag-mcp-lab` directly.

**Disk and memory.** Plan for about 1 GB in total:

| Item | Size |
|---|---|
| Environment | about 280 MB |
| ONNX models | about 390 MB (150 MB for the English models, 240 MB more for the multilingual model used in p3 and p6) |
| Docs | about 20 MB |
| Embedding cache after p2 and p3 | about 150 MB |

Any machine with 8 GB of RAM is enough.

## Running the experiments

```text
uv run rag-mcp-lab list                  # every experiment, whether it needs the docs, rough run time
uv run rag-mcp-lab fetch-docs            # download PostgreSQL 19 HTML docs (4 MB, SHA-256 checked)
uv run rag-mcp-lab run <name> [<name>…]  # run experiments one after another → runs/<name>.json
uv run rag-mcp-lab run all               # everything (about 1.5 h the first time, minutes after that)
uv run rag-mcp-lab compare <name>        # compare runs/<name>.json with results/<name>.json
```

| Name | Video part | Needs docs | First run | Later runs |
|---|---|---|---|---|
| `quickstart` | toy corpus warm-up | no | ~30 s | ~10 s |
| `p1` | 1 · Why RAG | yes | ~10 min | ~30 s |
| `p2` | 2 · Ingestion & chunking | yes | ~40 min | ~5 min |
| `p3` | 3 · Embeddings inside out | yes | ~30 min | ~3 min |
| `p3-walkthrough` | 3 · one chunk through the model | no | ~20 s | ~5 s |
| `p5` | 5 · Retrieval quality | yes | ~2 min | ~40 s |
| `p6` | 6 · RAG in production | no | ~30 s | ~5 s |
| `p7` | 7 · MCP inside out | no | ~20 s | ~20 s |
| `p8` | 8 · MCP in production | no | ~5 s | ~1 s |

The times above are from a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU). "Later runs" reuse the embedding cache. Part 4
(vector databases) used published benchmarks with sources cited in the video, so it has no experiment.

> **Laptop-friendly by design.** Run one experiment at a time. On macOS the lab pauses between embedding
> passes and waits while the CPU is throttled (`thermal.py`). Set `RAG_LAB_REST=0` to skip the pauses on a
> desktop or in CI.

## What each experiment measures

### `quickstart`: toy corpus

The toy corpus is the help centre of *Northwind*, a fictional internet provider: 10 articles and 30
questions. The experiment compares chunking by heading with fixed 160-character windows. It then compares
four retrievers, BM25, vector (`bge-small-en-v1.5`), hybrid (RRF) and hybrid with a rerank
(`ms-marco-MiniLM-L-6-v2`), split by question type: exact codes, paraphrases and mixed.

### `p1`: Why RAG

This experiment asks how many tokens the whole PostgreSQL manual has compared with 128k, 200k and 1M context
windows. It times each step of ingestion (parse, chunk, embed, store) and of a query (embed, brute-force
search, rerank). It also compares the size of a RAG prompt with pasting the whole manual, and the time to
re-embed one edited page with re-embedding the whole corpus.

### `p2`: Ingestion & chunking

This experiment compares seven strategies at about 1,000 characters each: fixed, fixed with overlap,
recursive, structure-aware with and without the heading path, semantic, and parent–child. It reports
recall@1, recall@5, MRR@10, how often the evidence is split across two chunks, and the prompt budget. It also
sweeps chunk size and overlap, and measures how many chunks must be re-embedded after a one-line edit.

### `p3`: Embeddings inside out

This experiment opens `bge-small-en-v1.5` through ONNX and looks at the tokens, the 30,522 × 384 embedding
table, and the hidden states before and after the 12 layers. It then measures:

- [CLS] pooling compared with mean pooling;
- 512-token and 128-token truncation;
- Vietnamese questions on an English model and on a multilingual model;
- Matryoshka-style truncation of dimensions;
- float16, int8 and binary quantisation, including the time to scan 200,000 vectors.

`p3-walkthrough` follows one chunk through every step, with real numbers.

### `p5`: Retrieval quality

This experiment compares BM25, vector, hybrid (RRF) and rerank over the top 10, 20 and 50 candidates. It
reports recall, MRR@10 and nDCG@10, split into questions with an exact keyword and paraphrased questions. It
also sweeps the BM25 parameters `k1` and `b` and the RRF constant `k`.

### `p6`: RAG in production

- **Permissions.** It counts how many answers leak `internal` chunks to a customer, and compares filtering
  after retrieval with filtering before retrieval.
- **Indirect prompt injection.** It counts how often a poisoned community post reaches the top 5, and whether
  a simple check at ingest time catches it.
- **Semantic cache.** It compares the cosine similarity between *different* questions with the similarity
  between the same question in English and Vietnamese. This shows why one fixed threshold is risky.

### `p7`: MCP inside out

This experiment writes its own client and sends `server/discover`, `tools/list` and `tools/call` to a small
CRM server over stdio and over Streamable HTTP (MCP protocol `2026-07-28`). It stores every byte, the error
replies (missing `_meta`, an unknown tool, bad arguments, missing HTTP headers) and the legacy `initialize`
handshake. It also records p50, p95 and p99 latency over 300 calls for each transport.

### `p8`: MCP in production

This experiment counts the tokens of tool schemas compared with tool results, for a full customer record
against a minimal one. It then plays a *rug pull*: after approval, a tool's description changes to hide an
instruction (tool poisoning). The client pins a SHA-256 hash of each tool definition and catches the change.

## Headline results

These numbers come from [`results/`](results/) and were measured on the 260-page subset with 30 questions.

| Finding | Number |
|---|---|
| PostgreSQL 19 manual | 1,145 pages, **1.63 M tokens**, about 13× a 128k context window |
| RAG prompt compared with pasting the manual | 1,202 tokens against 1.63 M, **1,355× smaller** |
| Chunking, recall@5 | fixed 0.47 · fixed with overlap 0.63 · structure 0.50 · parent–child 0.60 |
| Pooling, recall@5 | [CLS] 0.50 · mean 0.57; fastembed uses [CLS], the way BGE was trained |
| Vietnamese questions on an English model | recall@5 falls from 0.50 to **0.07**; a multilingual model gets 0.40 |
| int8 quantisation | top-10 agreement 0.997 at a quarter of the memory |
| Binary quantisation, then float rescoring of 40 candidates | top-10 agreement improves from 0.54 to 0.86 at 1/32 of the memory |
| Retrieval, recall@5 | BM25 0.43 · vector 0.50 · hybrid 0.50 · **rerank top 50: 0.60** |
| Customer questions that leak internal chunks with no filter (toy corpus) | **22 / 30** |
| MCP `tools/call` latency (p50) | stdio 0.44 ms, Streamable HTTP 0.59 ms |
| Full compared with minimal tool result (mcp 2.4.0) | 385 against 41 tokens, 9.4× smaller and free of personal data |

These are honest numbers for *this* corpus and *these* small CPU models, and they are the point of the
series. Recall on hard paraphrased questions is modest, so measure on your own data before you trust a
default.

## Project layout

```text
rag-mcp-under-the-hood/
├── pyproject.toml            # metadata, dependencies, ruff + pytest config (uv_build backend)
├── uv.lock                   # exact versions for every platform: commit it
├── .python-version           # 3.14
├── src/rag_mcp_lab/
│   ├── cli.py                # rag-mcp-lab list | fetch-docs | run | compare
│   ├── config.py             # model names, URLs, paths (env-overridable), result writer
│   ├── text.py               # whitespace helpers, token counting (tiktoken o200k_base)
│   ├── thermal.py            # pauses between heavy steps on fanless Macs (no-op elsewhere)
│   ├── corpus/
│   │   ├── pgdocs.py         # HTML → pages → heading sections
│   │   ├── fetch.py          # download + verify the PostgreSQL 19 docs
│   │   ├── gold.py           # 30 GOLD questions with evidence, Vietnamese twins, fixed subset
│   │   └── support_center.py # fictional toy corpus with access labels and a poisoned post
│   ├── chunking.py           # all chunking strategies
│   ├── embedding.py          # embed_cached (disk cache), Bert (raw ONNX hidden states)
│   ├── retrieval.py          # BM25 tokenisers, Reciprocal Rank Fusion, ToyIndex
│   ├── metrics.py            # hits, recall@k, MRR, nDCG, top-k overlap, popcount
│   ├── mcpkit/
│   │   ├── crm_server.py     # MCP server (stdio / Streamable HTTP), fake data
│   │   ├── wire.py           # hand-written JSON-RPC client
│   │   └── pinning.py        # tool fingerprints, change + poisoning detection
│   └── experiments/          # one module per video part, each exposing run() -> dict
├── tests/                    # fast unit tests + architecture test (no downloads)
├── results/                  # published runs (read-only)
├── docs/ARCHITECTURE.md      # layers, data flow, caching, cross-platform notes
├── CLAUDE.md / AGENTS.md     # rules for AI coding assistants
├── .claude/                  # Claude Code hooks + skills
├── .env.example              # optional settings template (copy to .env)
└── .github/workflows/ci.yml  # lint + tests on Linux, macOS, Windows
```

The folders created at run time are ignored by git: `data/` (the docs), `.cache/embeddings/` (vectors) and
`runs/` (your results).

The code is layered, and `tests/test_architecture.py` enforces the layering: `config` → `text`/`thermal` →
`corpus`/`embedding`/`mcpkit` → `chunking`/`metrics`/`retrieval` → `experiments` → `cli`. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How reproducibility works

- **Pinned environment.** `uv.lock` fixes every package version for Linux, macOS and Windows.
- **Pinned data.** `fetch-docs` downloads the official `postgresql-19.0-docs.tar.gz` and checks its SHA-256
  before unpacking. This is the same HTML that ships with PostgreSQL packages.
- **Deterministic choices.** The page subset uses `random.Random(0)` and the noise uses
  `numpy.random.default_rng(0)`. The questions and their evidence phrases are fixed in `corpus/gold.py`.
- **Safe caching.** Each embedding file name includes a hash of the exact texts and the model name, so a
  stale cache can never be reused.
- **Comparison.** `rag-mcp-lab compare <name>` walks both JSON files and ignores timings, environment and
  SDK versions. Exit code 0 means the run matches.

What may differ on your machine is timings (CPU and thread count) and, rarely, the last digit of a float
from a different ONNX Runtime kernel. Accuracy numbers should match exactly with the locked versions.

## Configuration

Every setting has a default, so you can skip this section. To change settings, copy the template and edit
it:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

`.env` is read at start-up using only the standard library, and variables already set in your shell take
priority. The file is git-ignored. The lab needs no API keys.

| Environment variable | Default | Meaning |
|---|---|---|
| `RAG_LAB_ROOT` | current folder | base for the folders below |
| `RAG_LAB_DOCS` | `data/postgresql-19.0/html` | PostgreSQL HTML folder |
| `RAG_LAB_CACHE` | `.cache/embeddings` | embedding cache |
| `RAG_LAB_RUNS` | `runs` | where `run` writes results |
| `RAG_LAB_THREADS` | `4` | ONNX Runtime threads |
| `RAG_LAB_REST` | `1` | `0` disables cooling pauses |
| `FASTEMBED_CACHE_PATH` | system temp folder | where fastembed stores downloaded models (e.g. `.cache/models`) |
| `RAG_LAB_ENV_FILE` | `.env` | read another env file |

Example in bash: `RAG_LAB_THREADS=8 RAG_LAB_REST=0 uv run rag-mcp-lab run p5`.
Example in PowerShell: `$env:RAG_LAB_THREADS=8; uv run rag-mcp-lab run p5`.

## Development

```bash
uv sync                                   # dev tools (ruff, pytest) are in the default "dev" group
uv run ruff format . && uv run ruff check .
uv run pytest -q                          # ~1 s, no network
uv add <package>                          # runtime dependency (updates pyproject.toml + uv.lock)
uv add --dev <package>                    # development-only dependency
uv lock --upgrade-package <package>       # upgrade one package
uv tree --outdated --depth 1              # what can be upgraded
uv build                                  # wheel + sdist with the uv_build backend
```

- **Packaging.** The project follows PEP 621 metadata in `pyproject.toml`, uses a `src/` layout and the
  `uv_build` backend, defines PEP 735 dependency groups, and installs a console script entry point
  `rag-mcp-lab`.
- **Code style.** ruff is the only formatter and linter (line length 120, with rules E, F, W, I, UP, B, SIM,
  RUF and D). Every module, class and function has an English docstring.
- **Adding an experiment.** Add a module in `experiments/` with `run() -> dict`, register it in
  `experiments/__init__.py`, and put reusable logic in a shared module with a test. The step-by-step guide is
  [`.claude/skills/add-experiment/SKILL.md`](.claude/skills/add-experiment/SKILL.md).
- **CI.** Lint runs on Linux. Tests and the MCP experiments run on Linux, macOS and Windows.

## Working with AI coding assistants

The repo ships rules and guard rails, so that an assistant such as Claude Code, Cursor or Codex keeps the
numbers reproducible:

- [`CLAUDE.md`](CLAUDE.md) holds the architecture, reproducibility, style and content rules.
  [`AGENTS.md`](AGENTS.md) points other agents to it.
- [`.claude/settings.json`](.claude/settings.json) defines hooks, written in Python so they run on every OS:

  | Hook | What it does |
  |---|---|
  | `guard_paths.py` (before edits) | blocks changes to `results/`, `data/`, `.cache/`, `.venv/`, `uv.lock`, secrets and media |
  | `guard_bash.py` (before shell commands) | blocks `pip install` (use `uv add`), other package managers, `git push`, deleting tracked folders |
  | `ruff_after_edit.py` (after edits) | formats and lints the edited file and reports anything left |
  | `check_on_stop.py` (end of turn) | runs `ruff check` and `pytest`, so a turn cannot end with failures |

- [`.claude/skills/`](.claude/skills/) holds four skills: `add-experiment`, `reproduce-results`,
  `upgrade-dependencies` and `public-safety-check` (scans for keys, local paths and personal data before
  every commit or push).
- **Optional code map with [graphify](https://github.com/safishamsi/graphify).** The architecture is
  already written down in `docs/ARCHITECTURE.md` and enforced by a test, so the repo does not depend on
  graphify. If you use it, run `/graphify .` in Claude Code and the graph is written to `graphify-out/`.
  That folder is git-ignored, so regenerate it on your own machine. Be aware that graphify sends documents
  (not code) to the Claude API.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No HTML files in data/...` | run `uv run rag-mcp-lab fetch-docs` |
| First RAG run looks stuck | it is downloading the models once; later runs start in seconds |
| `SHA-256 mismatch` | the download was cut off or replaced; run `fetch-docs --force` |
| Windows: `rag-mcp-lab` not found | use `uv run rag-mcp-lab ...`, or activate `.venv\Scripts\activate` |
| Corporate proxy blocks the model download | set `HTTPS_PROXY`, or pre-download the models and point `FASTEMBED_CACHE_PATH` at them |
| `compare` shows only `*_ms` or `*_s` keys | these are timings and are ignored; any other difference is real, so check `env` versions |
| Laptop gets hot | run one experiment at a time; keep `RAG_LAB_REST=1`; lower `RAG_LAB_THREADS` |

## Data and licences

- **Code.** [MIT](LICENSE).
- **PostgreSQL documentation.** © The PostgreSQL Global Development Group, under the
  [PostgreSQL License](https://www.postgresql.org/about/licence/). It is downloaded at run time and not
  redistributed here.
- **Northwind toy corpus.** This is fictional; any resemblance to a real company is coincidental.
- **Models.** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT),
  [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
  (Apache 2.0), and [`ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
  (Apache 2.0). All three come through fastembed's ONNX builds.

## Glossary

| Term | Meaning |
|---|---|
| RAG | Retrieval-Augmented Generation: find relevant text, then give it to an LLM |
| MCP | Model Context Protocol: an open protocol that connects AI apps to tools and data |
| LLM | Large Language Model |
| BM25 | Best Matching 25, a keyword ranking function |
| RRF | Reciprocal Rank Fusion: merges rankings by summing 1/(k + rank) |
| MRR@10 | Mean Reciprocal Rank: the average of 1/rank of the first correct result in the top 10 |
| nDCG@10 | normalised Discounted Cumulative Gain: a ranking score that rewards correct results near the top |
| recall@k | the share of questions whose answer appears in the top k results |
| [CLS] pooling | using the vector of the special first token as the vector for the whole text |
| ONNX | Open Neural Network Exchange, a portable model format run here by ONNX Runtime |
| JSON-RPC | a remote procedure call format in JSON, used on the MCP wire |
| PEP 621 / 735 | Python standards for project metadata and for dependency groups |
| CI | Continuous Integration: automatic checks on every push |
