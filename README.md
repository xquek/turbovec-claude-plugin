# turbovec-claude-plugin

Local hybrid search for Claude Code — combines [turbovec](https://github.com/RyanCodrai/turbovec) (vector search) + SQLite FTS5 (BM25) merged via Reciprocal Rank Fusion.

Use it to find *where concepts are discussed* in a codebase or wiki. It is not a replacement for your LSP — use your LSP for go-to-definition, find-references, and type navigation.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** must be installed. The MCP server is launched via `uvx`, which handles Python dependency isolation automatically.

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **Claude Code** v2.1.143 or later (plugin system required).

## Install

```bash
claude plugin install https://github.com/xiuchengquek/turbovec-claude-plugin
```

On first search, fastembed will download the `nomic-embed-text` embedding model (~270 MB). This is a one-time download stored locally — no API calls are made.

## Usage

```
/turbovec-search:hindex [path]    Index a directory (defaults to cwd)
/turbovec-search:hsearch <query>  Hybrid search across indexed sources
```

### Example

```
/turbovec-search:hindex ~/projects/myapp
/turbovec-search:hsearch authentication flow
```

## What it indexes

| File types | Chunking strategy |
|---|---|
| `.py` `.js` `.ts` `.tsx` `.go` `.rs` | tree-sitter — splits at function/class boundaries |
| `.md` `.mdx` | Header-split (H1/H2/H3), one chunk per section |

Skips: `.git`, `node_modules`, `__pycache__`, `dist`, `build`, `.venv`

## MCP tools (available directly to Claude)

| Tool | Description |
|---|---|
| `turbovec_index` | Index a path |
| `turbovec_search` | Hybrid search, returns ranked chunks with source locations |
| `turbovec_status` | Show chunk count, index location, embedding model |
| `turbovec_reindex` | Clear and rebuild index for a path |

## Benchmarking

To compare against LanceDB + Tantivy on BEIR NFCorpus:

```bash
pip install -e '.[benchmark]'
python benchmark/run_beir.py --dataset nfcorpus --k 10
```

Measures Recall@5, Recall@10, NDCG@10, MRR@10, tokens per result, and query latency for both backends side by side.

## Architecture

```
turbovec (vector)  +  SQLite FTS5 (BM25)
          ↘                ↙
        RRF merge (hybrid results)
             ↓
         MCP server
             ↓
    Claude Code skills + tools
```

Indices are stored under `~/.turbovec/<workspace-hash>/` — one index per workspace.
