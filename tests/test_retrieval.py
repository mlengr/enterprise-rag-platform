import numpy as np

from rag.embeddings import HashingEmbedder
from rag.models import Chunk, ScoredChunk
from rag.reranker import LexicalReranker
from rag.retrieval import HybridRetriever, reciprocal_rank_fusion


def _chunk(cid: str, text: str, **meta) -> Chunk:
    return Chunk(chunk_id=cid, doc_id=cid, text=text, position=0, metadata=meta)


CORPUS = [
    _chunk("hotel", "The nightly hotel limit is 350 dollars in high-cost cities.", department="finance"),
    _chunk("mfa", "Multi-factor authentication is mandatory for all systems.", department="security"),
    _chunk("sev1", "A SEV1 page must be acknowledged within 5 minutes.", department="engineering"),
]


def test_embeddings_are_normalised_and_deterministic():
    emb = HashingEmbedder(256)
    a = emb.embed(["hello world"])
    b = emb.embed(["hello world"])
    assert np.allclose(a, b)
    assert np.isclose(np.linalg.norm(a[0]), 1.0, atol=1e-5)


def test_hybrid_search_finds_relevant_chunk():
    r = HybridRetriever(HashingEmbedder(512))
    r.add(CORPUS)
    for mode in ("dense", "sparse", "hybrid"):
        top = r.search("hotel limit for expensive cities", k=3, mode=mode)
        assert top[0].chunk.chunk_id == "hotel", mode


def test_metadata_filter_excludes_other_departments():
    r = HybridRetriever(HashingEmbedder(512))
    r.add(CORPUS)
    results = r.search("hotel limit", k=3, filters={"department": "security"})
    assert all(res.chunk.metadata["department"] == "security" for res in results)


def test_rrf_rewards_agreement_between_rankers():
    a, b, c = (ScoredChunk(_chunk(x, x), 1.0) for x in "abc")
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c]])
    assert {fused[0].chunk.chunk_id, fused[1].chunk.chunk_id} == {"a", "b"}
    assert fused[-1].chunk.chunk_id == "c"


def test_reranker_prefers_full_term_coverage():
    candidates = [
        ScoredChunk(_chunk("partial", "The hotel is nice."), 1.0),
        ScoredChunk(_chunk("full", "The hotel limit in high-cost cities is 350 dollars."), 0.5),
    ]
    out = LexicalReranker().rerank("hotel limit high-cost cities", candidates, top_k=2)
    assert out[0].chunk.chunk_id == "full"
