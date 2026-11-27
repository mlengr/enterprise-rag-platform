"""Core data structures shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    sources: dict[str, float] = field(default_factory=dict)


@dataclass
class Citation:
    chunk_id: str
    doc_id: str
    title: str
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    grounded: bool
    refused: bool = False
    debug: dict[str, Any] = field(default_factory=dict)
