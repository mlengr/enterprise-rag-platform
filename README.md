# Enterprise RAG Platform

A retrieval-augmented generation (RAG) service for answering questions over internal company documents. It uses hybrid search, a second-stage re-ranker, cited answers, input and output guardrails, and an offline evaluation suite that gates CI.

![CI](https://github.com/mlengr/enterprise-rag-platform/actions/workflows/ci.yml/badge.svg)

## Architecture

```mermaid
flowchart LR
    Q[Question] --> G1[Input guardrails<br/>injection screen + PII redaction]
    G1 --> H{Hybrid retrieval}
    H --> D[Dense search<br/>embeddings + cosine]
    H --> S[Sparse search<br/>BM25]
    D --> F[Reciprocal Rank Fusion]
    S --> F
    F --> R[Re-ranker]
    R --> T{Relevance threshold}
    T -- below --> X[Refuse: not in knowledge base]
    T -- above --> L[Generator<br/>OpenAI / Anthropic / extractive]
    L --> G2[Groundedness check + citations]
    G2 --> A[Answer]

    subgraph Ingestion
      DOC[Markdown / text docs] --> FM[Front-matter metadata]
      FM --> CH[Sentence-aware chunking<br/>with overlap]
      CH --> D
      CH --> S
    end
```

| Stage | Implementation | Why |
|---|---|---|
| Chunking | Sentence-aware windows (default 120 words, 30-word overlap) | Never splits a sentence, and overlap keeps facts that cross a boundary intact |
| Dense retrieval | Pluggable `Embedder`: offline hashing embedder, or OpenAI `text-embedding-3-small` | Runs and tests with no API key; production uses a neural model |
| Sparse retrieval | BM25 (Okapi) | Catches exact terms such as error codes, numbers and policy names that embeddings blur |
| Fusion | Reciprocal Rank Fusion (k=60) | Rank-based, so no score calibration is needed between BM25 and cosine |
| Re-ranking | Lexical cross-scorer (coverage, proximity, bigrams) behind a `Reranker` protocol | Can be swapped for a cross-encoder or Cohere Rerank without pipeline changes |
| Generation | OpenAI, Anthropic, or an extractive fallback | Every answer must cite numbered passages `[n]` |
| Guardrails | Prompt-injection patterns, PII redaction, sentence-level groundedness | Blocks jailbreak attempts and flags unsupported answers |
| Access control | Metadata filters (`department`, `access`, …) applied inside retrieval | Restricted docs never reach the prompt for users who can't see them |

## Quickstart

```bash
git clone https://github.com/mlengr/enterprise-rag-platform.git
cd enterprise-rag-platform
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Ask from the CLI (works offline, no API key needed)
python scripts/ask.py "How long are audit logs retained?"

# Start the API
uvicorn rag.api:app --reload
```

Or with Docker:

```bash
cp .env.example .env        # optionally set LLM_PROVIDER=openai and OPENAI_API_KEY
docker compose up --build
```

### Using a hosted LLM

```bash
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...
# or
export LLM_PROVIDER=openai OPENAI_API_KEY=sk-... EMBEDDING_PROVIDER=openai
```

## API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "What is the hotel limit in high-cost cities?"}' | jq
```

```json
{
  "answer": "The nightly hotel limit is 250 dollars in standard cities and 350 dollars in high-cost cities such as New York, San Francisco, and London. [1]",
  "citations": [{"doc_id": "expense_policy", "title": "Travel and Expense Policy", "...": "..."}],
  "grounded": true,
  "refused": false,
  "debug": {"latency_ms": 0.9, "generator": "extractive", "retrieved": ["..."]}
}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Index size and active generator |
| `POST /ingest` | Add documents: `{"documents": [{"doc_id", "text", "metadata"}]}` |
| `POST /query` | `{"question": "...", "filters": {"department": "finance"}}` |

## Evaluation

`eval/golden.jsonl` holds 20 questions: 18 answerable ones, each labelled with its source document and expected keywords, plus 2 out-of-scope questions the system should refuse.

```bash
python scripts/evaluate.py --min-recall 0.9
```

Results on the bundled corpus with the offline embedder and extractive generator:

| Mode | Recall@4 | MRR | Keyword hit | Grounded | Refusal acc. |
|---|---|---|---|---|---|
| Dense | 1.000 | 1.000 | 0.944 | 0.944 | 1.000 |
| Sparse | 1.000 | 1.000 | 0.944 | 0.944 | 1.000 |
| Hybrid | 1.000 | 1.000 | 0.944 | 0.944 | 1.000 |

The one miss is useful to look at. *"What is the minimum password length?"* retrieves the right document, but the source says *"at least 14 characters"*. That has too little word overlap for the extractive generator, so it refuses rather than guess. An LLM generator answers it correctly. The bundled corpus is small, so the three retrieval modes tie. On larger corpora hybrid search pulls ahead, because BM25 and dense search fail on different queries.

The CI job fails if hybrid recall drops below 0.9, which catches retrieval regressions before they ship.

## Project layout

```
src/rag/
  ingestion.py    # loading, front-matter metadata, sentence-aware chunking
  embeddings.py   # hashing + OpenAI embedders
  retrieval.py    # vector store, BM25 index, RRF, HybridRetriever
  reranker.py     # second-stage re-ranking
  llm.py          # prompt construction, OpenAI / Anthropic / extractive generators
  guardrails.py   # injection screen, PII redaction, groundedness
  pipeline.py     # orchestration
  evaluation.py   # recall@k, MRR, keyword hit-rate, groundedness, refusal accuracy
  api.py          # FastAPI service
scripts/          # ask.py (CLI), evaluate.py (quality gate)
eval/             # golden question set
data/docs/        # sample knowledge base (fictional company policies)
```

## Roadmap

- [ ] pgvector / Pinecone backends behind the same store interface
- [ ] Cross-encoder re-ranker (`BAAI/bge-reranker-base`)
- [ ] LLM-as-judge faithfulness scoring alongside the lexical groundedness check
- [ ] Streaming responses over SSE
- [ ] OpenTelemetry traces for each pipeline stage

## License

MIT
