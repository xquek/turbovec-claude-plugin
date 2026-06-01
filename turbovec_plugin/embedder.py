from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

DEFAULT_MODEL = "nomic-ai/nomic-embed-text-v1.5"
_instance: "Embedder | None" = None


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        self._load()
        embeddings = list(self._model.embed(texts))
        return [e.tolist() for e in embeddings]

    def encode_one(self, text: str) -> list[float]:
        return self.encode([text])[0]

    @property
    def dim(self) -> int:
        self._load()
        import numpy as np
        probe = list(self._model.embed(["probe"]))[0]
        return len(probe)


def get_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Return a shared embedder instance (lazy init)."""
    global _instance
    if _instance is None or _instance.model_name != model_name:
        _instance = Embedder(model_name)
    return _instance
