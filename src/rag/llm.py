"""Answer generation.

`ExtractiveGenerator` runs with no API key: it selects the context sentences that
best answer the question and cites them. `OpenAIGenerator` and
`AnthropicGenerator` send a grounded prompt to a hosted model and ask for inline
[n] citations that map back to the numbered context passages.
"""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from .ingestion import split_sentences
from .models import ScoredChunk
from .retrieval import tokenize

SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. Answer ONLY from the numbered context "
    "passages. Cite every claim with the passage number in square brackets, e.g. [1]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't have enough information in the knowledge base to answer that.\" "
    "Keep answers under 120 words."
)

NO_ANSWER = "I don't have enough information in the knowledge base to answer that."


def build_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(chunks, start=1):
        title = sc.chunk.metadata.get("title", sc.chunk.doc_id)
        blocks.append(f"[{i}] ({title})\n{sc.chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    return f"Context:\n{build_context(chunks)}\n\nQuestion: {question}\nAnswer:"


class Generator(Protocol):
    name: str

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str: ...


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 2, min_overlap: float = 0.34) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        q_terms = set(tokenize(question))
        if not q_terms or not chunks:
            return NO_ANSWER
        candidates: list[tuple[float, int, int, str]] = []
        for ci, sc in enumerate(chunks, start=1):
            for si, sentence in enumerate(split_sentences(sc.chunk.text)):
                s_terms = set(tokenize(sentence))
                if not s_terms:
                    continue
                overlap = len(q_terms & s_terms) / len(q_terms)
                # small boost for higher-ranked chunks, so ties go to the best passage
                candidates.append((overlap + 0.02 * (len(chunks) - ci), ci, si, sentence))
        candidates.sort(key=lambda c: c[0], reverse=True)
        picked = [c for c in candidates if c[0] >= self.min_overlap][: self.max_sentences]
        if not picked:
            return NO_ANSWER
        picked.sort(key=lambda c: (c[1], c[2]))  # keep reading order
        return " ".join(f"{s.rstrip()} [{ci}]" for _, ci, _, s in picked)


class OpenAIGenerator:
    name = "openai"

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(question, chunks)},
                ],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class AnthropicGenerator:
    name = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def generate(self, question: str, chunks: list[ScoredChunk]) -> str:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 400,
                "temperature": 0,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": build_user_prompt(question, chunks)}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        return "".join(b.get("text", "") for b in resp.json()["content"]).strip()


def build_generator(provider: str, openai_key: str | None, openai_model: str,
                    anthropic_key: str | None, anthropic_model: str) -> Generator:
    if provider == "openai" and openai_key:
        return OpenAIGenerator(openai_key, openai_model)
    if provider == "anthropic" and anthropic_key:
        return AnthropicGenerator(anthropic_key, anthropic_model)
    return ExtractiveGenerator()


def cited_indices(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
