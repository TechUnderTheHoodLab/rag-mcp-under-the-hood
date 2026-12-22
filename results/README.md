# Published results

These JSON files are the runs shown in the videos. They are read-only: new runs go to `runs/`, and
`uv run rag-mcp-lab compare <name>` checks a new run against the file here (timings, versions and
environment are ignored).

| File | Experiment | Notes |
|---|---|---|
| `quickstart.json` | toy corpus: chunking and retrievers | |
| `p1.json` | Part 1 · Why RAG | timings from a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU) |
| `p2.json` | Part 2 · Chunking | |
| `p3.json` | Part 3 · Embeddings | |
| `p3-walkthrough.json` | Part 3 · one chunk through bge-small | |
| `p5.json` | Part 5 · Retrieval quality | |
| `p6.json` | Part 6 · Production | |
| `p7.json` | Part 7 · MCP on the wire | mcp 2.4.0 |
| `p8.json` | Part 8 · MCP in production | see note below |

Part 4 (vector databases) used published benchmark numbers with sources cited in the video, so it has no
experiment here.

**Note on Part 8.** The video quotes 98 tokens per tool, a 672-token full record and a 12.2x size ratio.
Those were measured with an earlier mcp 2.x version, whose `tools/list` and results carried more fields; the lab environment was upgraded since. With
mcp 2.4.0 (pinned in `uv.lock`) the same server measures 75 tokens per tool, 385 vs 41 tokens (9.4x); that run is
stored under `full_vs_minimal`. The conclusion is the same: minimal results are about ten times smaller and
carry no personal data.
