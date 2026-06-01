"""
MCP server exposing turbovec hybrid search to Claude Code.
Run via: turbovec-mcp  (stdio transport, add to ~/.claude/settings.json)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from turbovec_plugin.backends.turbovec_backend import TurboVecBackend
from turbovec_plugin.chunker import chunk_file
from turbovec_plugin.embedder import get_embedder

mcp = FastMCP("turbovec-search")

# One index per workspace root, stored under ~/.turbovec/<workspace_hash>/
_STORE_ROOT = Path.home() / ".turbovec"
_indices: dict[str, TurboVecBackend] = {}


def _index_dir(workspace: str) -> Path:
    key = hashlib.sha1(workspace.encode()).hexdigest()[:12]
    return _STORE_ROOT / key


def _get_backend(workspace: str) -> TurboVecBackend:
    if workspace not in _indices:
        _indices[workspace] = TurboVecBackend(_index_dir(workspace))
    return _indices[workspace]


def _current_workspace() -> str:
    return os.environ.get("TURBOVEC_WORKSPACE", os.getcwd())


# ------------------------------------------------------------------ #
# Tools
# ------------------------------------------------------------------ #

@mcp.tool()
def turbovec_index(path: str, workspace: str = "") -> dict[str, Any]:
    """
    Index a directory (codebase or wiki) for hybrid search.

    Args:
        path: Absolute or relative path to index. Recursively walks .py, .js,
              .ts, .go, .rs, .md files. Skips .git, node_modules, __pycache__.
        workspace: Optional workspace key (defaults to cwd). Use to keep
                   separate indices for different projects.
    """
    workspace = workspace or _current_workspace()
    backend = _get_backend(workspace)
    embedder = get_embedder()

    root = Path(path).expanduser().resolve()
    if not root.exists():
        return {"error": f"Path not found: {path}"}

    skip_dirs = {".git", "node_modules", "__pycache__", ".turbovec", "dist", "build", ".venv", "venv"}
    extensions = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".md", ".mdx"}

    files = [
        f for f in root.rglob("*")
        if f.is_file()
        and f.suffix in extensions
        and not any(part in skip_dirs for part in f.parts)
    ]

    total_chunks = 0
    indexed_files = 0
    errors = []

    for file in files:
        try:
            chunks = chunk_file(file)
            if not chunks:
                continue
            texts = [c.text for c in chunks]
            vectors = embedder.encode(texts)
            backend.add(chunks, vectors)
            total_chunks += len(chunks)
            indexed_files += 1
        except Exception as e:
            errors.append(f"{file}: {e}")

    return {
        "workspace": workspace,
        "path": str(root),
        "indexed_files": indexed_files,
        "total_chunks": total_chunks,
        "errors": errors[:10],
    }


@mcp.tool()
def turbovec_search(query: str, k: int = 8, workspace: str = "") -> dict[str, Any]:
    """
    Hybrid search (BM25 + vector) over the indexed codebase or wiki.
    Returns the top-k most relevant chunks with source locations.

    Args:
        query: Natural language or keyword query.
        k: Number of results (default 8).
        workspace: Optional workspace key (defaults to cwd).

    NOTE: Use this for concept/semantic discovery. For precise symbol
    navigation (go-to-definition, find-references) use your LSP instead.
    """
    workspace = workspace or _current_workspace()
    backend = _get_backend(workspace)

    if backend.count() == 0:
        return {"error": "Index is empty. Run turbovec_index first."}

    embedder = get_embedder()
    query_vec = embedder.encode_one(query)
    results = backend.search(query, query_vec, k=k)

    return {
        "query": query,
        "results": [
            {
                "rank": r.rank + 1,
                "score": round(r.score, 4),
                "source": r.chunk.source,
                "lines": f"{r.chunk.start_line}-{r.chunk.end_line}" if r.chunk.end_line else str(r.chunk.start_line),
                "symbol": r.chunk.symbol or None,
                "language": r.chunk.language or None,
                "text": r.chunk.text[:800],  # cap to keep tokens reasonable
            }
            for r in results
        ],
    }


@mcp.tool()
def turbovec_status(workspace: str = "") -> dict[str, Any]:
    """
    Show index stats: chunk count, index location, embedding model.

    Args:
        workspace: Optional workspace key (defaults to cwd).
    """
    workspace = workspace or _current_workspace()
    backend = _get_backend(workspace)
    embedder = get_embedder()

    return {
        "workspace": workspace,
        "index_dir": str(_index_dir(workspace)),
        "chunk_count": backend.count(),
        "embedding_model": embedder.model_name,
        "backend": "turbovec + SQLite FTS5 (RRF)",
    }


@mcp.tool()
def turbovec_reindex(path: str, workspace: str = "") -> dict[str, Any]:
    """
    Clear and rebuild the index for a path from scratch.

    Args:
        path: Path to re-index.
        workspace: Optional workspace key (defaults to cwd).
    """
    workspace = workspace or _current_workspace()
    backend = _get_backend(workspace)
    backend.clear()
    return turbovec_index(path=path, workspace=workspace)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
