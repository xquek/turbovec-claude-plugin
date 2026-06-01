"""
BEIR NFCorpus benchmark — compares TurboVecBackend vs LanceDBBackend.

Measures:
  - Recall@5, Recall@10
  - NDCG@10
  - MRR@10
  - Tokens per top-k context (token efficiency)

Usage:
  pip install '.[benchmark]'
  python benchmark/run_beir.py [--dataset nfcorpus] [--k 10] [--limit 100]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------ #
# imports with helpful error messages
# ------------------------------------------------------------------ #
try:
    from beir import util as beir_util
    from beir.datasets.data_loader import GenericDataLoader
except ImportError:
    sys.exit("Install benchmark deps: pip install '.[benchmark]'")

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except ImportError:
    def count_tokens(text: str) -> int:
        return len(text.split())

try:
    from rich.console import Console
    from rich.table import Table
    console = Console()
except ImportError:
    console = None

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from turbovec_plugin.backends.base import SearchBackend
from turbovec_plugin.backends.turbovec_backend import TurboVecBackend
from turbovec_plugin.backends.lancedb_backend import LanceDBBackend
from turbovec_plugin.chunker import chunk_text
from turbovec_plugin.embedder import get_embedder


# ------------------------------------------------------------------ #
# Metrics
# ------------------------------------------------------------------ #

def recall_at_k(results: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in results[:k] if doc_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(results: list[str], relevant: set[str], k: int) -> float:
    import math
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, doc_id in enumerate(results[:k])
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr_at_k(results: list[str], relevant: set[str], k: int) -> float:
    for rank, doc_id in enumerate(results[:k]):
        if doc_id in relevant:
            return 1.0 / (rank + 1)
    return 0.0


# ------------------------------------------------------------------ #
# Benchmark runner
# ------------------------------------------------------------------ #

def run_benchmark(
    backend: SearchBackend,
    corpus: dict[str, dict],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
    query_limit: int | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    embedder = get_embedder()

    # --- Index corpus ---
    print(f"  Indexing {len(corpus)} documents...")
    t0 = time.time()
    doc_ids = list(corpus.keys())

    for batch_start in range(0, len(doc_ids), batch_size):
        batch_ids = doc_ids[batch_start: batch_start + batch_size]
        chunks_batch, vecs_batch = [], []
        for doc_id in batch_ids:
            doc = corpus[doc_id]
            text = (doc.get("title", "") + "\n\n" + doc.get("text", "")).strip()
            chunks = chunk_text(doc_id, text)
            texts = [c.text for c in chunks]
            vecs = embedder.encode(texts)
            chunks_batch.extend(chunks)
            vecs_batch.extend(vecs)
        backend.add(chunks_batch, vecs_batch)
        pct = min(batch_start + batch_size, len(doc_ids))
        print(f"  Indexed {pct}/{len(doc_ids)} docs...", end="\r")

    index_time = time.time() - t0
    print(f"\n  Indexed {backend.count()} chunks in {index_time:.1f}s")

    # --- Run queries ---
    query_ids = list(queries.keys())
    if query_limit:
        query_ids = query_ids[:query_limit]

    metrics = {
        f"recall@{k}": [],
        f"recall@5": [],
        f"ndcg@{k}": [],
        f"mrr@{k}": [],
        "tokens_per_result": [],
        "query_time_ms": [],
    }

    for qid in query_ids:
        query_text = queries[qid]
        relevant = {doc_id for doc_id, score in qrels.get(qid, {}).items() if score > 0}
        if not relevant:
            continue

        t_q = time.time()
        query_vec = embedder.encode_one(query_text)
        results = backend.search(query_text, query_vec, k=k)
        elapsed_ms = (time.time() - t_q) * 1000

        result_ids = [r.chunk.source for r in results]
        result_text = " ".join(r.chunk.text for r in results)

        metrics[f"recall@{k}"].append(recall_at_k(result_ids, relevant, k))
        metrics["recall@5"].append(recall_at_k(result_ids, relevant, 5))
        metrics[f"ndcg@{k}"].append(ndcg_at_k(result_ids, relevant, k))
        metrics[f"mrr@{k}"].append(mrr_at_k(result_ids, relevant, k))
        metrics["tokens_per_result"].append(count_tokens(result_text))
        metrics["query_time_ms"].append(elapsed_ms)

    def avg(lst): return sum(lst) / len(lst) if lst else 0.0

    return {
        "chunk_count": backend.count(),
        "query_count": len(metrics[f"recall@{k}"]),
        "index_time_s": round(index_time, 2),
        f"recall@5": round(avg(metrics["recall@5"]), 4),
        f"recall@{k}": round(avg(metrics[f"recall@{k}"]), 4),
        f"ndcg@{k}": round(avg(metrics[f"ndcg@{k}"]), 4),
        f"mrr@{k}": round(avg(metrics[f"mrr@{k}"]), 4),
        "avg_tokens_per_result": round(avg(metrics["tokens_per_result"])),
        "avg_query_ms": round(avg(metrics["query_time_ms"]), 1),
    }


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="BEIR benchmark for turbovec-claude-plugin")
    parser.add_argument("--dataset", default="nfcorpus", choices=["nfcorpus", "scifact", "trec-covid"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries (default: all)")
    parser.add_argument("--skip-lancedb", action="store_true", help="Skip LanceDB comparison backend")
    args = parser.parse_args()

    # Download dataset
    data_dir = Path(tempfile.mkdtemp(prefix="beir_"))
    print(f"Downloading {args.dataset} to {data_dir}...")
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{args.dataset}.zip"
    beir_util.download_and_unzip(url, str(data_dir))
    corpus, queries, qrels = GenericDataLoader(str(data_dir / args.dataset)).load(split="test")
    print(f"Corpus: {len(corpus)} docs | Queries: {len(queries)} | using k={args.k}")

    results = {}
    backends_to_run = [("TurboVec (turbovec+FTS5+RRF)", TurboVecBackend)]
    if not args.skip_lancedb:
        backends_to_run.append(("LanceDB (lancedb+Tantivy+RRF)", LanceDBBackend))

    for name, BackendClass in backends_to_run:
        print(f"\n{'='*60}")
        print(f"Backend: {name}")
        idx_dir = data_dir / name.split()[0].lower()
        backend = BackendClass(idx_dir)
        results[name] = run_benchmark(
            backend, corpus, queries, qrels,
            k=args.k, query_limit=args.limit,
        )
        backend.clear()

    # --- Print results table ---
    print(f"\n{'='*60}")
    print(f"Results — {args.dataset} | k={args.k}")
    print(f"{'='*60}")

    headers = ["Backend", f"Recall@5", f"Recall@{args.k}", f"NDCG@{args.k}", f"MRR@{args.k}", "Tokens/result", "Query ms"]
    col_w = max(max(len(h) for h in headers), 28)

    header_line = " | ".join(h.ljust(col_w) for h in headers)
    print(header_line)
    print("-" * len(header_line))

    for name, metrics in results.items():
        row = [
            name[:col_w].ljust(col_w),
            str(metrics["recall@5"]).ljust(col_w),
            str(metrics[f"recall@{args.k}"]).ljust(col_w),
            str(metrics[f"ndcg@{args.k}"]).ljust(col_w),
            str(metrics[f"mrr@{args.k}"]).ljust(col_w),
            str(metrics["avg_tokens_per_result"]).ljust(col_w),
            str(metrics["avg_query_ms"]).ljust(col_w),
        ]
        print(" | ".join(row))

    # Save JSON
    out_path = Path("benchmark_results.json")
    out_path.write_text(
        __import__("json").dumps({"dataset": args.dataset, "k": args.k, "results": results}, indent=2)
    )
    print(f"\nResults saved to {out_path}")

    shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
