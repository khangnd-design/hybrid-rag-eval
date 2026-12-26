from pathlib import Path

from rag.chunker import MarkdownChunker, load_markdown_documents
from rag.retrievers import (
    BM25Retriever,
    HybridRetriever,
    VectorRetriever,
    reciprocal_rank_fusion,
    tokenize_technical_text,
)
from rag.schemas import Chunk, SearchResult


class MockEmbedder:
    """Deterministic bag-of-keywords embedder for offline unit tests."""

    VOCAB = (
        "fastapi",
        "uvicorn",
        "postgres",
        "pool",
        "deadlock",
        "docker",
        "health",
        "timeout",
        "jwt",
        "alert",
    )

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(lowered.count(term)) for term in self.VOCAB]
        # Avoid zero vector for cosine distance
        return vec if any(vec) else [1.0] + [0.0] * (len(self.VOCAB) - 1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def _sample_chunks() -> list[Chunk]:
    docs_dir = Path(__file__).resolve().parents[1] / "data" / "docs"
    docs = load_markdown_documents(docs_dir)
    return MarkdownChunker(chunk_size_words=120, chunk_overlap_words=25).chunk_documents(docs)


def test_technical_tokenizer_preserves_codes() -> None:
    tokens = tokenize_technical_text("Error ERR_DB_POOL_EXHAUSTED and PG 40P01!")
    assert "err_db_pool_exhausted" in tokens
    assert "40p01" in tokens


def test_bm25_finds_exact_error_code() -> None:
    chunks = _sample_chunks()
    retriever = BM25Retriever(chunks)
    results = retriever.search("What causes ERR_DB_POOL_EXHAUSTED?", top_k=3)

    assert len(results) >= 1
    assert "ERR_DB_POOL_EXHAUSTED" in results[0].chunk.text
    assert results[0].retriever == "bm25"


def test_vector_retriever_indexes_and_searches() -> None:
    chunks = _sample_chunks()
    retriever = VectorRetriever(embedder=MockEmbedder(), collection_name="test_vec_search")
    retriever.index(chunks)

    assert retriever.count() == len(chunks)
    results = retriever.search("postgres deadlock pool", top_k=3)
    assert len(results) == 3
    assert results[0].retriever == "vector"
    assert results[0].chunk.source == "postgres_performance.md"


def test_rrf_boosts_documents_in_both_lists() -> None:
    c1 = Chunk(chunk_id="a::0", source="a.md", section="A", text="alpha", word_count=1)
    c2 = Chunk(chunk_id="b::0", source="b.md", section="B", text="beta", word_count=1)
    c3 = Chunk(chunk_id="c::0", source="c.md", section="C", text="gamma", word_count=1)

    list_vec = [
        SearchResult(chunk=c1, score=0.9, retriever="vector"),
        SearchResult(chunk=c2, score=0.8, retriever="vector"),
    ]
    list_bm25 = [
        SearchResult(chunk=c2, score=5.0, retriever="bm25"),
        SearchResult(chunk=c3, score=4.0, retriever="bm25"),
    ]

    merged = reciprocal_rank_fusion([list_vec, list_bm25], k=60, top_k=3)
    assert merged[0].chunk.chunk_id == "b::0"
    assert merged[0].retriever == "hybrid"


def test_hybrid_retriever_handles_empty_query() -> None:
    chunks = _sample_chunks()
    vec = VectorRetriever(embedder=MockEmbedder(), collection_name="test_hybrid_empty")
    vec.index(chunks)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(vec, bm25)

    assert hybrid.search("   ", top_k=5) == []
    results = hybrid.search("ERR_DB_POOL_EXHAUSTED postgres pool", top_k=3)
    assert len(results) == 3
    assert results[0].retriever == "hybrid"
