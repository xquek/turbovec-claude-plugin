# turbovec-claude-plugin

Local hybrid search plugin for Claude Code. Combines turbovec (vector search) + SQLite FTS5 (BM25) via Reciprocal Rank Fusion.

## What it is NOT

This plugin is **not a replacement for your LSP**. Use it for concept/semantic discovery:
- "Find code that handles authentication"
- "Where is rate limiting discussed in the docs?"

Use your LSP (go-to-definition, find-references) for precise symbol navigation.

## Prerequisites

**`uv` must be installed.** The MCP server runs via `uvx`, which isolates Python dependencies without a manual `pip install`. Without `uv`, the MCP server will not start.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # macOS / Linux
# or: brew install uv
```

## Install as a Claude Code plugin

```bash
claude plugin install https://github.com/xiuchengquek/turbovec-claude-plugin
```

The MCP server starts automatically via `uvx` once `uv` is available.

## Install for development / benchmarking

```bash
pip install -e '.[benchmark]'
```

Embedding model (nomic-embed-text) downloads on first use via fastembed (~270MB).

## Skills (after plugin install)

- `/turbovec-search:hindex [path]` — index a directory (defaults to cwd)
- `/turbovec-search:hsearch <query>` — hybrid search across indexed sources

## Run the benchmark

```bash
# Compare TurboVec vs LanceDB on BEIR NFCorpus (~3.6k docs, 323 queries)
python benchmark/run_beir.py --dataset nfcorpus --k 10

# Quick smoke test (50 queries)
python benchmark/run_beir.py --dataset nfcorpus --limit 50

# TurboVec only
python benchmark/run_beir.py --skip-lancedb

# Larger datasets
python benchmark/run_beir.py --dataset scifact
python benchmark/run_beir.py --dataset trec-covid
```

Results saved to `benchmark_results.json`.

## Project layout

```
.claude-plugin/
  plugin.json              # Claude Code plugin manifest
skills/
  hindex/SKILL.md          # /turbovec-search:hindex
  hsearch/SKILL.md         # /turbovec-search:hsearch
.mcp.json                  # MCP server config (uvx-based)
turbovec_plugin/
  backends/
    base.py                # SearchBackend ABC + Chunk + SearchResult
    turbovec_backend.py    # primary: turbovec vectors + SQLite FTS5 + RRF
    lancedb_backend.py     # comparison: LanceDB + Tantivy + RRF
  chunker.py               # tree-sitter (code) + header-split (markdown)
  embedder.py              # fastembed adapter (nomic-embed-text, local only)
  mcp_server.py            # FastMCP (turbovec_index/search/status/reindex)
benchmark/
  run_beir.py              # BEIR NFCorpus/SciFact/TREC-COVID harness
```
