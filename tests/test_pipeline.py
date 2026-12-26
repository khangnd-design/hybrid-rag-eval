from pathlib import Path

import pytest

from rag.chunker import MarkdownChunker, load_markdown_documents
from rag.generator import sanitize_citations
from rag.pipeline import RAGPipeline
from rag.retrievers import BM25Retriever, VectorRetriever
from rag.schemas import RAGResponse, SearchResult
from tests.test_retrievers import MockEmbedder


class MockReranker:
    """Reverses score order by prioritizing chunks containing query tokens."""

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        q_words = set(query.lower().split())
        scored = [
            SearchResult(
                chunk=c.chunk,
                score=float(sum(1 for w in q_words if w in c.chunk.text.lower())),
                retriever="rerank",
            )
            for c in candidates
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


class MockGenerator:
    def generate(self, query: str, contexts: list[SearchResult]) -> RAGResponse:
        return RAGResponse(
            answer=f"Grounded answer for: {query}",
            citations=[contexts[0].chunk.chunk_id],
            has_enough_context=True,
        )


def _build_pipeline(with_reranker: bool = True) -> RAGPipeline:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    chunks = MarkdownChunker(120, 25).chunk_documents(load_markdown_documents(docs_dir))
    vec = VectorRetriever(embedder=MockEmbedder(), collection_name="test_pipeline_vec")
    vec.index(chunks)
    bm25 = BM25Retriever(chunks)
    return RAGPipeline(
        vector_retriever=vec,
        bm25_retriever=bm25,
        generator=MockGenerator(),
        reranker=MockReranker() if with_reranker else None,
    )


def test_sanitize_citations_removes_hallucinated_and_duplicate_ids() -> None:
    valid = {"doc.md::0", "doc.md::1"}
    raw = ["doc.md::1", "fake.md::99", "doc.md::1", "doc.md::0"]
    assert sanitize_citations(raw, valid) == ["doc.md::1", "doc.md::0"]


def test_pipeline_supports_all_modes() -> None:
    pipeline = _build_pipeline(with_reranker=True)
    for mode in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        result = pipeline.query("What causes ERR_DB_POOL_EXHAUSTED?", mode=mode, top_k=3)
        assert result.mode == mode
        assert result.response.has_enough_context is True
        assert len(result.retrieved_chunks) >= 1
        assert result.latency_ms >= 0.0


def test_pipeline_requires_reranker_for_hybrid_rerank() -> None:
    pipeline = _build_pipeline(with_reranker=False)
    with pytest.raises(ValueError, match="Reranker must be provided"):
        pipeline.query("pool_size", mode="hybrid_rerank")


def test_pipeline_returns_not_found_on_empty_query() -> None:
    pipeline = _build_pipeline(with_reranker=True)
    result = pipeline.query("   ", mode="hybrid_rerank")
    assert result.response.has_enough_context is False
    assert result.response.citations == []
    assert result.retrieved_chunks == []
