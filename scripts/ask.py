"""Ask questions from the command line.

    python scripts/ask.py "How long are audit logs retained?"
    python scripts/ask.py            # interactive mode
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.pipeline import RAGPipeline


def show(pipeline: RAGPipeline, question: str) -> None:
    ans = pipeline.query(question)
    print(f"\nQ: {question}\nA: {ans.answer}")
    for i, c in enumerate(ans.citations, start=1):
        print(f"   [{i}] {c.title} ({c.chunk_id})")
    print(f"   grounded={ans.grounded} refused={ans.refused} latency={ans.debug.get('latency_ms')}ms")


def main() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest_directory()
    if len(sys.argv) > 1:
        show(pipeline, " ".join(sys.argv[1:]))
        return
    print("Enterprise RAG — type a question, or 'quit'")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            show(pipeline, q)


if __name__ == "__main__":
    main()
