from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    text: str
    source: str        # file path or URL
    start_line: int = 0
    end_line: int = 0
    symbol: str = ""   # function/class name if code chunk
    language: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    rank: int


class SearchBackend(ABC):
    @abstractmethod
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_text: str, query_vector: list[float], k: int = 10, alpha: float = 0.5) -> list[SearchResult]: ...

    @abstractmethod
    def delete_source(self, source: str) -> None: ...

    @abstractmethod
    def clear(self) -> None: ...

    @abstractmethod
    def count(self) -> int: ...

    def rrf_merge(
        self,
        bm25_hits: list[tuple[str, float]],
        vector_hits: list[tuple[str, float]],
        k: int = 60,
    ) -> list[tuple[str, float]]:
        """Reciprocal Rank Fusion — combines two ranked lists into one score."""
        scores: dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(bm25_hits):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        for rank, (doc_id, _) in enumerate(vector_hits):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)
