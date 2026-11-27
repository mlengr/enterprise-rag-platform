"""FastAPI service exposing ingestion and question answering."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .models import Document
from .pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

state: dict[str, RAGPipeline] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline = RAGPipeline()
    try:
        pipeline.ingest_directory()
    except FileNotFoundError:
        logging.getLogger("rag").warning("data directory not found; starting with empty index")
    state["pipeline"] = pipeline
    yield
    state.clear()


app = FastAPI(title="Enterprise RAG Platform", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    filters: dict[str, Any] | None = None


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    grounded: bool
    refused: bool
    debug: dict[str, Any]


class IngestRequest(BaseModel):
    documents: list[dict[str, Any]] = Field(
        ..., description="Each item: {doc_id, text, metadata?}"
    )


def _pipeline() -> RAGPipeline:
    if "pipeline" not in state:
        raise HTTPException(503, "pipeline not ready")
    return state["pipeline"]


@app.get("/health")
def health() -> dict[str, Any]:
    p = _pipeline()
    return {"status": "ok", "chunks_indexed": p.retriever.size, "generator": p.generator.name}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, int]:
    docs = []
    for d in req.documents:
        if "doc_id" not in d or "text" not in d:
            raise HTTPException(422, "each document needs doc_id and text")
        docs.append(Document(d["doc_id"], d["text"], d.get("metadata", {})))
    return {"chunks_added": _pipeline().ingest_documents(docs)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    ans = _pipeline().query(req.question, req.filters)
    return QueryResponse(
        answer=ans.answer,
        citations=[CitationOut(**c.__dict__) for c in ans.citations],
        grounded=ans.grounded,
        refused=ans.refused,
        debug=ans.debug,
    )
