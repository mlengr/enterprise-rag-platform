"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    """All tunables for the pipeline in one place.

    LLM_PROVIDER controls generation:
      - "extractive" (default): no API key needed, answers are built from retrieved sentences
      - "openai": uses OPENAI_API_KEY and OPENAI_MODEL
      - "anthropic": uses ANTHROPIC_API_KEY and ANTHROPIC_MODEL
    """

    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive"))
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    )

    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "hashing"))
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 1024))

    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 120))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 30))

    top_k_retrieve: int = field(default_factory=lambda: _env_int("TOP_K_RETRIEVE", 20))
    top_k_final: int = field(default_factory=lambda: _env_int("TOP_K_FINAL", 4))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    min_relevance: float = field(default_factory=lambda: _env_float("MIN_RELEVANCE", 0.05))

    data_dir: str = field(default_factory=lambda: os.getenv("DATA_DIR", "data/docs"))


def get_settings() -> Settings:
    return Settings()
