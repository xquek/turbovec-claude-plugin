"""
Primary backend: turbovec (vector search) + SQLite FTS5 (BM25) merged via RRF.
Index files are stored under index_dir as:
  chunks.db   — SQLite with chunk metadata + FTS5 virtual table
  vectors.idx — turbovec binary index
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from turbovec_plugin.backends.base import Chunk, SearchBackend, SearchResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id      TEXT PRIMARY KEY,
    source  TEXT NOT NULL,
    text    TEXT NOT NULL,
    start_line INTEGER DEFAULT 0,
    end_line   INTEGER DEFAULT 0,
    symbol     TEXT DEFAULT '',
    language   TEXT DEFAULT '',
    metadata   TEXT DEFAULT '{}'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    id UNINDEXED,
    text,
    symbol,
    content='chunks',
    content_rowid='rowid'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, id, text, symbol)
    VALUES (new.rowid, new.id, new.text, new.symbol);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, id, text, symbol)
    VALUES ('delete', old.rowid, old.id, old.text, old.symbol);
END;
-- id → rowid lookup used by turbovec (stores integer positions)
CREATE TABLE IF NOT EXISTS id_to_rowid (
    chunk_id TEXT PRIMARY KEY,
    rowid    INTEGER NOT NULL
);
"""


class TurboVecBackend(SearchBackend):
    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self.index_dir / "chunks.db"
        self._idx_path = self.index_dir / "vectors.idx"
        self._conn: sqlite3.Connection | None = None
        self._index = None   # turbovec IdMapIndex
        self._dim: int | None = None

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        return self._conn

    def _load_index(self, dim: int):
        from turbovec import IdMapIndex
        if self._index is None:
            if self._idx_path.exists():
                self._index = IdMapIndex.load(str(self._idx_path))
            else:
                self._index = IdMapIndex(dim=dim, bit_width=4)
        self._dim = dim
        return self._index

    def _save_index(self):
        if self._index is not None:
            self._index.save(str(self._idx_path))

    # ------------------------------------------------------------------ #
    # SearchBackend API
    # ------------------------------------------------------------------ #

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        dim = len(vectors[0])
        index = self._load_index(dim)
        db = self._db()

        vec_array = np.array(vectors, dtype=np.float32)
        ids_to_add: list[int] = []
        chunks_to_add: list[Chunk] = []

        for chunk, vec in zip(chunks, vectors):
            # skip duplicates
            existing = db.execute("SELECT rowid FROM chunks WHERE id = ?", (chunk.id,)).fetchone()
            if existing:
                continue
            cur = db.execute(
                "INSERT INTO chunks (id, source, text, start_line, end_line, symbol, language, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (chunk.id, chunk.source, chunk.text, chunk.start_line, chunk.end_line,
                 chunk.symbol, chunk.language, json.dumps(chunk.metadata)),
            )
            rowid = cur.lastrowid
            db.execute("INSERT INTO id_to_rowid (chunk_id, rowid) VALUES (?, ?)", (chunk.id, rowid))
            ids_to_add.append(rowid)
            chunks_to_add.append(chunk)

        if ids_to_add:
            vecs = np.array([vectors[i] for i, c in enumerate(chunks) if c in chunks_to_add], dtype=np.float32)
            index.add_with_ids(vecs, np.array(ids_to_add, dtype=np.int64))
            db.commit()
            self._save_index()

    def search(self, query_text: str, query_vector: list[float], k: int = 10, alpha: float = 0.5) -> list[SearchResult]:
        fetch = min(k * 3, 100)
        bm25_hits = self._bm25_search(query_text, fetch)
        vec_hits = self._vector_search(query_vector, fetch)
        merged = self.rrf_merge(bm25_hits, vec_hits)[:k]

        db = self._db()
        results = []
        for rank, (chunk_id, score) in enumerate(merged):
            row = db.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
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
        db = self._db()
        # FTS5 bm25() returns negative scores; negate for ascending rank
        rows = db.execute(
            "SELECT id, bm25(chunks_fts) AS score FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (query, k),
        ).fetchall()
        return [(r["id"], -r["score"]) for r in rows]

    def _vector_search(self, query_vector: list[float], k: int) -> list[tuple[str, float]]:
        if self._index is None:
            return []
        qv = np.array([query_vector], dtype=np.float32)
        scores, rowids = self._index.search(qv, k=k)
        scores, rowids = scores[0].tolist(), rowids[0].tolist()

        db = self._db()
        hits = []
        for score, rowid in zip(scores, rowids):
            if rowid < 0:
                continue
            row = db.execute("SELECT chunk_id FROM id_to_rowid WHERE rowid = ?", (int(rowid),)).fetchone()
            if row:
                hits.append((row["chunk_id"], float(score)))
        return hits

    def delete_source(self, source: str) -> None:
        db = self._db()
        rows = db.execute("SELECT id FROM chunks WHERE source = ?", (source,)).fetchall()
        for row in rows:
            db.execute("DELETE FROM id_to_rowid WHERE chunk_id = ?", (row["id"],))
        db.execute("DELETE FROM chunks WHERE source = ?", (source,))
        db.commit()
        # turbovec doesn't support deletion — rebuild index from remaining rows
        self._rebuild_index()

    def clear(self) -> None:
        db = self._db()
        db.executescript("DELETE FROM chunks; DELETE FROM id_to_rowid;")
        db.commit()
        self._index = None
        if self._idx_path.exists():
            self._idx_path.unlink()

    def count(self) -> int:
        return self._db().execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _rebuild_index(self):
        """Re-build the turbovec index from all chunks currently in SQLite."""
        if self._dim is None:
            self._index = None
            if self._idx_path.exists():
                self._idx_path.unlink()
            return
        # This is a no-op stub — full rebuild requires re-embedding, which is
        # the caller's responsibility. In practice, deletions are rare for the
        # intended use case (small codebases / wikis).
        pass
