from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.chunker import MarkdownChunker, load_markdown_documents
from rag.config import Settings, get_settings
from rag.embeddings import GeminiEmbedder
from rag.generator import GeminiGenerator
from rag.pipeline import RAGPipeline, RAGRunResult, RetrievalMode
from rag.reranker import GeminiReranker
from rag.retrievers import BM25Retriever, VectorRetriever


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = Field(default="hybrid_rerank")
    top_k: int = Field(default=3, ge=1, le=10)
    candidate_k: int = Field(default=8, ge=1, le=20)


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int


def build_default_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct the production RAGPipeline from environment settings."""
    cfg = settings or get_settings()
    docs = load_markdown_documents(cfg.docs_dir)
    chunks = MarkdownChunker(
        cfg.chunk_size_words, cfg.chunk_overlap_words
    ).chunk_documents(docs)

    embedder = GeminiEmbedder(cfg.gemini_api_key, cfg.gemini_embedding_model)
    vector_retriever = VectorRetriever(embedder, persist_dir=cfg.chroma_persist_dir)
    if vector_retriever.count() != len(chunks):
        vector_retriever.index(chunks)

    bm25_retriever = BM25Retriever(chunks)
    generator = GeminiGenerator(
        cfg.gemini_api_key, cfg.gemini_llm_model, cfg.gemini_fallback_model
    )
    reranker = GeminiReranker(
        cfg.gemini_api_key, cfg.gemini_llm_model, cfg.gemini_fallback_model
    )
    return RAGPipeline(vector_retriever, bm25_retriever, generator, reranker)


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create FastAPI application with injectable RAGPipeline for clean testing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = pipeline if pipeline is not None else build_default_pipeline()
        yield

    app = FastAPI(
        title="Hybrid RAG & Evaluation API",
        version="0.1.0",
        description="Hybrid RAG (Vector + BM25 + RRF + Gemini Rerank) with grounded citations.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        active_pipeline: RAGPipeline = request.app.state.pipeline
        return HealthResponse(
            status="ok",
            indexed_chunks=active_pipeline.vector_retriever.count(),
        )

    @app.post("/query", response_model=RAGRunResult)
    def query_docs(payload: QueryRequest, request: Request) -> RAGRunResult:
        if not payload.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be blank.")

        active_pipeline: RAGPipeline = request.app.state.pipeline
        try:
            return active_pipeline.query(
                question=payload.question,
                mode=payload.mode,
                top_k=payload.top_k,
                candidate_k=payload.candidate_k,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


app = create_app()
