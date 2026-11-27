"""Dense, sparse and hybrid retrieval.

Hybrid search fuses the dense (vector) ranking and the sparse (BM25) ranking with
Reciprocal Rank Fusion. RRF only uses ranks, so the two scorers do not need to be
on comparable scales.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .models import Chunk, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "was", "be",
    "what", "how", "which", "who", "when", "does", "do", "can", "with", "by", "at", "it", "our",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _matches(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        value = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if value not in expected:
                return False
        elif value != expected:
            return False
    return True


class InMemoryVectorStore:
    """Cosine-similarity search over normalised vectors held in a numpy matrix."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, embedder.dim), dtype=np.float32)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        self.chunks.extend(chunks)
        self.matrix = np.vstack([self.matrix, vectors])

    def search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        order = np.argsort(-scores)
        results: list[ScoredChunk] = []
        for idx in order:
            chunk = self.chunks[idx]
            if _matches(chunk.metadata, filters):
                results.append(ScoredChunk(chunk, float(scores[idx]), {"dense": float(scores[idx])}))
            if len(results) >= k:
                break
        return results


class BM25Index:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def search(self, query: str, k: int, filters: dict[str, Any] | None = None) -> list[ScoredChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        results: list[ScoredChunk] = []
        for idx in order:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[idx]
            if _matches(chunk.metadata, filters):
                results.append(ScoredChunk(chunk, float(scores[idx]), {"bm25": float(scores[idx])}))
            if len(results) >= k:
                break
        return results


def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    fused: dict[str, ScoredChunk] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            entry = fused.setdefault(
                item.chunk.chunk_id, ScoredChunk(item.chunk, 0.0, {})
            )
            entry.score += 1.0 / (k + rank)
            entry.sources.update(item.sources)
    return sorted(fused.values(), key=lambda s: s.score, reverse=True)


class HybridRetriever:
    def __init__(self, embedder: Embedder, rrf_k: int = 60) -> None:
        self.dense = InMemoryVectorStore(embedder)
        self.sparse = BM25Index()
        self.rrf_k = rrf_k

    @property
    def size(self) -> int:
        return len(self.dense.chunks)

    def add(self, chunks: list[Chunk]) -> None:
        self.dense.add(chunks)
        self.sparse.add(chunks)

    def search(self, query: str, k: int, filters: dict[str, Any] | None = None,
               mode: str = "hybrid") -> list[ScoredChunk]:
        if mode == "dense":
            return self.dense.search(query, k, filters)
        if mode == "sparse":
            return self.sparse.search(query, k, filters)
        dense = self.dense.search(query, k, filters)
        sparse = self.sparse.search(query, k, filters)
        return reciprocal_rank_fusion([dense, sparse], self.rrf_k)[:k]
