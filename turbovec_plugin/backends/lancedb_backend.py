"""
Comparison backend: LanceDB (vector search) + Tantivy full-text (BM25) merged via RRF.
Used only for benchmarking recall against the turbovec backend.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from turbovec_plugin.backends.base import Chunk, SearchBackend, SearchResult

_SCHEMA_FIELDS = ["id", "source", "text", "start_line", "end_line", "symbol", "language", "metadata", "vector"]


class LanceDBBackend(SearchBackend):
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._db = None
        self._table = None

    def _connect(self, dim: int | None = None):
        import lancedb
        if self._db is None:
            self._db = lancedb.connect(str(self.index_dir / "lancedb"))
        if self._table is None:
            tables = self._db.table_names()
            if "chunks" in tables:
                self._table = self._db.open_table("chunks")
            elif dim is not None:
                import pyarrow as pa
                schema = pa.schema([
                    pa.field("id", pa.string()),
                    pa.field("source", pa.string()),
                    pa.field("text", pa.string()),
                    pa.field("start_line", pa.int32()),
                    pa.field("end_line", pa.int32()),
                    pa.field("symbol", pa.string()),
                    pa.field("language", pa.string()),
                    pa.field("metadata", pa.string()),
                    pa.field("vector", pa.list_(pa.float32(), dim)),
                ])
                self._table = self._db.create_table("chunks", schema=schema)
        return self._table

    def _ensure_fts(self):
        try:
            self._table.create_fts_index("text", replace=True)
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # SearchBackend API
    # ------------------------------------------------------------------ #

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        dim = len(vectors[0])
        table = self._connect(dim)

        rows = [
            {
                "id": c.id,
                "source": c.source,
                "text": c.text,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "symbol": c.symbol,
                "language": c.language,
                "metadata": json.dumps(c.metadata),
                "vector": v,
            }
            for c, v in zip(chunks, vectors)
        ]
        table.add(rows)
        self._ensure_fts()

    def search(self, query_text: str, query_vector: list[float], k: int = 10, alpha: float = 0.5) -> list[SearchResult]:
        fetch = min(k * 3, 100)
        bm25_hits = self._bm25_search(query_text, fetch)
        vec_hits = self._vector_search(query_vector, fetch)
        merged = self.rrf_merge(bm25_hits, vec_hits)[:k]

        # build id → row lookup
        ids = [cid for cid, _ in merged]
        id_set = set(ids)
        all_rows = {
            row["id"]: row
            for row in self._table.search().limit(self.count()).to_list()
            if row["id"] in id_set
        }

        results = []
        for rank, (chunk_id, score) in enumerate(merged):
            row = all_rows.get(chunk_id)
            if row is None:
                continue
            chunk = Chunk(
                id=row["id"], text=row["text"], source=row["source"],
                start_line=row["start_line"], end_line=row["end_line"],
                symbol=row["symbol"], language=row["language"],
                metadata=json.loads(row["metadata"]),
            )
            results.append(SearchResult(chunk=chunk, score=score, rank=rank))
        return results

    def _bm25_search(self, query: str, k: int) -> list[tuple[str, float]]:
        try:
            rows = (
                self._table.search(query, query_type="fts")
                .limit(k)
                .to_list()
            )
            return [(r["id"], float(r.get("_score", 1.0))) for r in rows]
        except Exception:
            return []

    def _vector_search(self, query_vector: list[float], k: int) -> list[tuple[str, float]]:
        try:
            rows = (
                self._table.search(query_vector, query_type="vector")
                .limit(k)
                .to_list()
            )
            return [(r["id"], float(1.0 - r.get("_distance", 0.0))) for r in rows]
        except Exception:
            return []

    def delete_source(self, source: str) -> None:
        if self._table:
            self._table.delete(f"source = '{source}'")
            self._ensure_fts()

    def clear(self) -> None:
        if self._db and "chunks" in self._db.table_names():
            self._db.drop_table("chunks")
        self._table = None

    def count(self) -> int:
        if self._table is None:
            return 0
        return self._table.count_rows()
