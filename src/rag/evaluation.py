"""Offline evaluation for retrieval and answer quality.

The golden set is JSONL with one object per line:
    {"question": "...", "relevant_docs": ["doc_id", ...], "expected_keywords": ["..."]}
An empty `relevant_docs` list marks an out-of-scope question the system should refuse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import RAGPipeline


@dataclass
class EvalReport:
    n_questions: int
    recall_at_k: float
    mrr: float
    keyword_hit_rate: float
    groundedness_rate: float
    refusal_accuracy: float
    per_question: list[dict] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        return {
            "n_questions": self.n_questions,
            "recall_at_k": round(self.recall_at_k, 3),
            "mrr": round(self.mrr, 3),
            "keyword_hit_rate": round(self.keyword_hit_rate, 3),
            "groundedness_rate": round(self.groundedness_rate, 3),
            "refusal_accuracy": round(self.refusal_accuracy, 3),
        }


def load_golden(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def evaluate(pipeline: RAGPipeline, golden: list[dict], mode: str = "hybrid") -> EvalReport:
    recalls, rrs, keyword_hits, grounded, refusal_ok = [], [], [], [], []
    rows = []
    for item in golden:
        question = item["question"]
        relevant = set(item.get("relevant_docs", []))
        retrieved = pipeline.retrieve(question, mode=mode)
        doc_ids = [r.chunk.doc_id for r in retrieved]
        answer = pipeline.query(question)

        if relevant:
            recalls.append(1.0 if relevant & set(doc_ids) else 0.0)
            rr = 0.0
            for rank, d in enumerate(doc_ids, start=1):
                if d in relevant:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
            keywords = [k.lower() for k in item.get("expected_keywords", [])]
            if keywords:
                hits = sum(k in answer.answer.lower() for k in keywords) / len(keywords)
                keyword_hits.append(hits)
            grounded.append(1.0 if answer.grounded and not answer.refused else 0.0)
        else:
            refusal_ok.append(1.0 if answer.refused else 0.0)

        rows.append({
            "question": question,
            "retrieved_docs": doc_ids,
            "answer": answer.answer,
            "grounded": answer.grounded,
            "refused": answer.refused,
        })

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return EvalReport(
        n_questions=len(golden),
        recall_at_k=mean(recalls),
        mrr=mean(rrs),
        keyword_hit_rate=mean(keyword_hits),
        groundedness_rate=mean(grounded),
        refusal_accuracy=mean(refusal_ok) if refusal_ok else 1.0,
        per_question=rows,
    )
