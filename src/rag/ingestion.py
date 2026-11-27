"""Document loading and chunking.

Chunking is sentence-aware: we pack whole sentences into windows of roughly
`chunk_size` words and carry `overlap` words into the next chunk so that facts
spanning a boundary still land in at least one chunk intact.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import Chunk, Document

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, raw[match.end():]


def load_documents(directory: str | Path) -> list[Document]:
    """Load every .md / .txt file in a directory. Optional YAML-style front matter
    (title, department, access) becomes metadata used for filtering."""
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("**/*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        meta.setdefault("title", path.stem.replace("_", " ").title())
        meta["source"] = str(path.name)
        docs.append(Document(doc_id=path.stem, text=body.strip(), metadata=meta))
    return docs


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)  # drop markdown heading markers
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        para = " ".join(para.split())
        sentences.extend(s.strip() for s in _SENTENCE_SPLIT.split(para) if s.strip())
    return sentences


def chunk_document(doc: Document, chunk_size: int = 120, overlap: int = 30) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    window: list[str] = []
    window_words = 0

    def flush() -> None:
        text = " ".join(window)
        digest = hashlib.sha1(f"{doc.doc_id}:{len(chunks)}:{text}".encode()).hexdigest()[:10]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::{len(chunks)}::{digest}",
                doc_id=doc.doc_id,
                text=text,
                position=len(chunks),
                metadata=dict(doc.metadata),
            )
        )

    for sentence in sentences:
        n_words = len(sentence.split())
        if window and window_words + n_words > chunk_size:
            flush()
            # keep trailing sentences up to `overlap` words as context for the next chunk
            carried: list[str] = []
            carried_words = 0
            for prev in reversed(window):
                w = len(prev.split())
                if carried_words + w > overlap:
                    break
                carried.insert(0, prev)
                carried_words += w
            window, window_words = carried, carried_words
        window.append(sentence)
        window_words += n_words

    if window:
        flush()
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 120, overlap: int = 30) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, chunk_size, overlap))
    return out
