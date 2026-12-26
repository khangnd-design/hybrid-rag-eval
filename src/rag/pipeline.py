import time
from typing import Literal

from pydantic import BaseModel

from rag.generator import Generator
from rag.reranker import Reranker
from rag.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from rag.schemas import RAGResponse, SearchResult

RetrievalMode = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]


class RAGRunResult(BaseModel):
    """Full trace of a single RAG query for debugging and evaluation."""

    query: str
    mode: RetrievalMode
    response: RAGResponse
    retrieved_chunks: list[SearchResult]
    latency_ms: float


class RAGPipeline:
    """Configurable RAG pipeline supporting ablation across retrieval and rerank strategies."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        generator: Generator,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = HybridRetriever(vector_retriever, bm25_retriever, rrf_k=rrf_k)
        self.reranker = reranker
        self.generator = generator

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 12,
    ) -> list[SearchResult]:
        if mode == "vector":
            return self.vector_retriever.search(query, top_k=top_k)
        if mode == "bm25":
            return self.bm25_retriever.search(query, top_k=top_k)
        if mode == "hybrid":
            return self.hybrid_retriever.search(query, top_k=top_k, candidate_k=candidate_k)
        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise ValueError("Reranker must be provided when mode='hybrid_rerank'.")
            candidates = self.hybrid_retriever.search(
                query, top_k=candidate_k, candidate_k=candidate_k
            )
            return self.reranker.rerank(query, candidates, top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def query(
        self,
        question: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 12,
    ) -> RAGRunResult:
        start = time.perf_counter()
        contexts = self.retrieve(question, mode=mode, top_k=top_k, candidate_k=candidate_k)

        if not contexts:
            response = RAGResponse(
                answer="No relevant documentation was found to answer this question.",
                citations=[],
                has_enough_context=False,
            )
        else:
            response = self.generator.generate(question, contexts)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RAGRunResult(
            query=question,
            mode=mode,
            response=response,
            retrieved_chunks=contexts,
            latency_ms=round(elapsed_ms, 2),
        )
