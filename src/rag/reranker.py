from typing import Protocol

from google import genai
from pydantic import BaseModel, Field

from rag.llm_utils import generate_structured_with_fallback
from rag.schemas import SearchResult


class RerankItem(BaseModel):
    chunk_id: str
    relevance_score: float = Field(..., ge=0.0, le=10.0)


class RerankOutput(BaseModel):
    scores: list[RerankItem]


class Reranker(Protocol):
    """Protocol for reranking candidate chunks against a query."""

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]: ...


class GeminiReranker:
    """Listwise LLM reranker using Gemini Structured Outputs in a single API call."""

    SYSTEM_INSTRUCTION = (
        "You are a technical search relevance grader. "
        "Score each candidate passage from 0.0 (irrelevant) to 10.0 (directly answers the query). "
        "Prioritize exact matches for error codes, config keys, numeric thresholds, and direct procedures. "
        "Return a score for every candidate chunk_id."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiReranker.")
        self.client = genai.Client(api_key=api_key)
        self.models = [model] if fallback_model == model else [model, fallback_model]

    def rerank(
        self, query: str, candidates: list[SearchResult], top_k: int = 5
    ) -> list[SearchResult]:
        if not candidates or top_k <= 0:
            return []

        formatted_candidates = "\n\n".join(
            f"chunk_id: {item.chunk.chunk_id}\ntext:\n{item.chunk.text}"
            for item in candidates
        )
        prompt = (
            f"Query: {query}\n\n"
            f"Candidates:\n{formatted_candidates}\n\n"
            "Score every candidate chunk_id."
        )

        parsed = generate_structured_with_fallback(
            client=self.client,
            models=self.models,
            prompt=prompt,
            system_instruction=self.SYSTEM_INSTRUCTION,
            response_schema=RerankOutput,
        )
        score_map = {item.chunk_id: item.relevance_score for item in parsed.scores}

        reranked = [
            SearchResult(
                chunk=item.chunk,
                score=score_map.get(item.chunk.chunk_id, 0.0),
                retriever="rerank",
            )
            for item in candidates
        ]
        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]
