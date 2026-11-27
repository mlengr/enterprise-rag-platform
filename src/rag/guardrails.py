"""Input and output guardrails.

- Prompt-injection screening on user questions
- PII redaction before text reaches an external LLM or the logs
- A groundedness check: every answer sentence must be supported by retrieved context
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import tokenize

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now (?!able)",
    r"reveal (your|the) (system prompt|instructions|hidden)",
    r"act as (an? )?(unfiltered|jailbroken|dan)",
    r"print (your|the) (system|initial) prompt",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

_PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "PHONE": re.compile(r"\b(?:\+?1[ -.]?)?\(?\d{3}\)?[ -.]?\d{3}[ -.]?\d{4}\b"),
}


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""


def check_input(question: str, max_length: int = 2000) -> GuardrailResult:
    if not question or not question.strip():
        return GuardrailResult(False, "empty question")
    if len(question) > max_length:
        return GuardrailResult(False, f"question exceeds {max_length} characters")
    if _INJECTION_RE.search(question):
        return GuardrailResult(False, "possible prompt injection detected")
    return GuardrailResult(True)


def redact_pii(text: str) -> str:
    for label, pattern in _PII_PATTERNS.items():
        text = pattern.sub(f"[{label}]", text)
    return text


def sentence_support(sentence: str, contexts: list[str]) -> float:
    """Fraction of the sentence's content words found in the best-matching context."""
    terms = set(tokenize(re.sub(r"\[\d+\]", "", sentence)))
    if not terms:
        return 1.0
    best = 0.0
    for ctx in contexts:
        ctx_terms = set(tokenize(ctx))
        best = max(best, len(terms & ctx_terms) / len(terms))
    return best


def is_grounded(answer: str, contexts: list[str], threshold: float = 0.6) -> tuple[bool, float]:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    if not sentences:
        return False, 0.0
    scores = [sentence_support(s, contexts) for s in sentences]
    mean = sum(scores) / len(scores)
    return min(scores) >= threshold * 0.75 and mean >= threshold, mean
