"""End-to-end RAG pipeline: guardrails -> hybrid retrieval -> rerank -> generate -> verify."""

from __future__ import annotations

import logging
import time
from typing import Any

from .config import Settings, get_settings
from .embeddings import build_embedder
from .guardrails import check_input, is_grounded, redact_pii
from .ingestion import chunk_documents, load_documents
from .llm import NO_ANSWER, Generator, build_generator, cited_indices
from .models import Answer, Citation, Document
from .reranker import LexicalReranker, Reranker
from .retrieval import HybridRetriever

logger = logging.getLogger("rag")


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, generator: Generator | None = None,
                 reranker: Reranker | None = None) -> None:
        self.settings = settings or get_settings()
        s = self.settings
        self.embedder = build_embedder(s.embedding_provider, s.embedding_dim, s.openai_api_key)
        self.retriever = HybridRetriever(self.embedder, rrf_k=s.rrf_k)
        self.reranker = reranker or LexicalReranker()
        self.generator = generator or build_generator(
            s.llm_provider, s.openai_api_key, s.openai_model, s.anthropic_api_key, s.anthropic_model
        )

    # ---------- ingestion ----------
    def ingest_documents(self, docs: list[Document]) -> int:
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        self.retriever.add(chunks)
        logger.info("ingested %d docs -> %d chunks", len(docs), len(chunks))
        return len(chunks)

    def ingest_directory(self, directory: str | None = None) -> int:
        return self.ingest_documents(load_documents(directory or self.settings.data_dir))

    # ---------- query ----------
    def retrieve(self, question: str, filters: dict[str, Any] | None = None, mode: str = "hybrid"):
        s = self.settings
        candidates = self.retriever.search(question, s.top_k_retrieve, filters, mode=mode)
        return self.reranker.rerank(question, candidates, s.top_k_final)

    def query(self, question: str, filters: dict[str, Any] | None = None) -> Answer:
        started = time.perf_counter()
        verdict = check_input(question)
        if not verdict.allowed:
            return Answer(question, f"Request blocked: {verdict.reason}.", [], grounded=False,
                          refused=True, debug={"guardrail": verdict.reason})

        clean_question = redact_pii(question)
        ranked = self.retrieve(clean_question, filters)
        relevant = [r for r in ranked if r.sources.get("rerank", 1.0) >= self.settings.min_relevance]

        if not relevant:
            return Answer(question, NO_ANSWER, [], grounded=True, refused=True,
                          debug={"reason": "no relevant context"})

        answer_text = self.generator.generate(clean_question, relevant)
        refused = answer_text.strip() == NO_ANSWER

        citations: list[Citation] = []
        for idx in cited_indices(answer_text):
            if 1 <= idx <= len(relevant):
                chunk = relevant[idx - 1].chunk
                citations.append(Citation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.metadata.get("title", chunk.doc_id),
                    snippet=chunk.text[:200],
                ))

        grounded, support = (True, 1.0) if refused else is_grounded(
            answer_text, [r.chunk.text for r in relevant]
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        logger.info("query answered in %sms grounded=%s support=%.2f", latency_ms, grounded, support)

        return Answer(
            question=question,
            answer=answer_text,
            citations=citations,
            grounded=grounded,
            refused=refused,
            debug={
                "latency_ms": latency_ms,
                "support": round(support, 3),
                "generator": self.generator.name,
                "retrieved": [
                    {"chunk_id": r.chunk.chunk_id, "score": round(r.score, 4),
                     "sources": {k: round(v, 4) for k, v in r.sources.items()}}
                    for r in relevant
                ],
            },
        )
