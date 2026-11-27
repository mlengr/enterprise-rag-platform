"""Second-stage re-ranking.

The default `LexicalReranker` scores each candidate on query-term coverage,
term proximity and phrase matches, and blends that with the first-stage score.
It is a cheap stand-in for a cross-encoder; the interface is the same, so a
model-based reranker (e.g. a Hugging Face cross-encoder or Cohere Rerank) can be
dropped in without touching the pipeline.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Protocol

from .models import ScoredChunk
from .retrieval import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]: ...


class LexicalReranker:
    def __init__(self, first_stage_weight: float = 0.3) -> None:
        self.first_stage_weight = first_stage_weight

    @staticmethod
    def _coverage(q_terms: set[str], c_terms: list[str]) -> float:
        if not q_terms:
            return 0.0
        return len(q_terms & set(c_terms)) / len(q_terms)

    @staticmethod
    def _proximity(q_terms: set[str], c_terms: list[str]) -> float:
        """1.0 when all matched query terms appear within a tight window."""
        positions = [i for i, t in enumerate(c_terms) if t in q_terms]
        if len(positions) < 2:
            return 0.0
        best = len(c_terms)
        seen: dict[str, int] = {}
        matched = {c_terms[i] for i in positions}
        for i in positions:
            seen[c_terms[i]] = i
            if len(seen) == len(matched):
                best = min(best, max(seen.values()) - min(seen.values()) + 1)
        return len(matched) / best if best else 0.0

    @staticmethod
    def _bigram_hits(q_tokens: list[str], c_tokens: list[str]) -> float:
        q_bigrams = set(pairwise(q_tokens))
        if not q_bigrams:
            return 0.0
        c_bigrams = set(pairwise(c_tokens))
        return len(q_bigrams & c_bigrams) / len(q_bigrams)

    def score(self, query: str, text: str) -> float:
        q_tokens = tokenize(query)
        c_tokens = tokenize(text)
        q_terms = set(q_tokens)
        return (
            0.6 * self._coverage(q_terms, c_tokens)
            + 0.25 * self._proximity(q_terms, c_tokens)
            + 0.15 * self._bigram_hits(q_tokens, c_tokens)
        )

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        max_first = max(c.score for c in candidates) or 1.0
        rescored: list[ScoredChunk] = []
        for cand in candidates:
            lexical = self.score(query, cand.chunk.text)
            blended = (1 - self.first_stage_weight) * lexical + self.first_stage_weight * (
                cand.score / max_first
            )
            sources = dict(cand.sources, rerank=lexical)
            rescored.append(ScoredChunk(cand.chunk, blended, sources))
        rescored.sort(key=lambda s: s.score, reverse=True)
        return rescored[:top_k]
