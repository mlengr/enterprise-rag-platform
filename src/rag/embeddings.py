"""Embedding providers.

`HashingEmbedder` is a dependency-free, deterministic embedder (word + character
n-gram feature hashing, L2-normalised). It is not as strong as a neural model,
but it lets the whole system run and be tested offline. Swap in
`OpenAIEmbedder` for production-quality semantic similarity.
"""

from __future__ import annotations

from typing import Protocol

import httpx
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self._word = HashingVectorizer(
            n_features=dim, ngram_range=(1, 2), alternate_sign=False, norm=None,
            stop_words="english", lowercase=True,
        )
        self._char = HashingVectorizer(
            n_features=dim, analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False,
            norm=None, lowercase=True,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        word = self._word.transform(texts).toarray()
        char = self._char.transform(texts).toarray()
        vectors = np.log1p(word) * 2.0 + np.log1p(char) * 0.5
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)


class OpenAIEmbedder:
    """Calls the OpenAI embeddings endpoint directly over HTTP."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        self.api_key = api_key
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=60) as client:
            for start in range(0, len(texts), 256):
                batch = texts[start:start + 256]
                resp = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                vectors.extend(item["embedding"] for item in resp.json()["data"])
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def build_embedder(provider: str, dim: int, openai_api_key: str | None = None) -> Embedder:
    if provider == "openai":
        if not openai_api_key:
            raise ValueError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
        return OpenAIEmbedder(openai_api_key)
    return HashingEmbedder(dim)
