from rag.ingestion import chunk_document, load_documents, split_sentences
from rag.models import Document


def test_load_documents_parses_front_matter(tmp_path):
    (tmp_path / "policy.md").write_text(
        "---\ntitle: Test Policy\ndepartment: finance\n---\n# Heading\nBody text here."
    )
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].metadata["title"] == "Test Policy"
    assert docs[0].metadata["department"] == "finance"
    assert "---" not in docs[0].text


def test_split_sentences_strips_headings():
    sentences = split_sentences("# Title\n\nFirst sentence. Second one!\n\nThird?")
    assert sentences == ["Title", "First sentence.", "Second one!", "Third?"]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has five words." for i in range(60))
    chunks = chunk_document(Document("d", text), chunk_size=30, overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 30
    # overlap: the last sentence of chunk i appears at the start of chunk i+1
    last_sentence = chunks[0].text.split(". ")[-1]
    assert last_sentence.rstrip(".") in chunks[1].text


def test_chunk_ids_are_unique():
    text = " ".join("Repeat this exact sentence." for _ in range(50))
    chunks = chunk_document(Document("d", text), chunk_size=20, overlap=5)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
