from typing import Protocol

from google import genai

from rag.llm_utils import generate_structured_with_fallback
from rag.schemas import RAGResponse, SearchResult


def sanitize_citations(
    citations: list[str], valid_chunk_ids: set[str]
) -> list[str]:
    """Remove hallucinated or duplicate chunk_ids not present in retrieved context."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for cid in citations:
        if cid in valid_chunk_ids and cid not in seen:
            cleaned.append(cid)
            seen.add(cid)
    return cleaned


class Generator(Protocol):
    """Protocol for grounded answer generation."""

    def generate(self, query: str, contexts: list[SearchResult]) -> RAGResponse: ...


class GeminiGenerator:
    """Grounded answer generator enforcing Pydantic RAGResponse via Gemini Structured Outputs."""

    SYSTEM_INSTRUCTION = (
        "You are a precise technical documentation assistant. "
        "Answer the user's question using ONLY the provided context passages. "
        "Rules:\n"
        "1. Never invent facts, numbers, error codes, or commands not present in the context.\n"
        "2. Cite every supporting passage using its exact chunk_id in the `citations` list.\n"
        "3. If the context does not contain enough information to answer the question, "
        "set `has_enough_context` to false, set `citations` to [], and state clearly that "
        "the documentation does not contain this information."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str = "gemini-3.5-flash-lite",
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiGenerator.")
        self.client = genai.Client(api_key=api_key)
        self.models = [model] if fallback_model == model else [model, fallback_model]

    def generate(self, query: str, contexts: list[SearchResult]) -> RAGResponse:
        if not contexts:
            return RAGResponse(
                answer="No relevant documentation was found to answer this question.",
                citations=[],
                has_enough_context=False,
            )

        context_block = "\n\n".join(
            f"[{item.chunk.chunk_id}] (source: {item.chunk.source})\n{item.chunk.text}"
            for item in contexts
        )
        prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

        parsed = generate_structured_with_fallback(
            client=self.client,
            models=self.models,
            prompt=prompt,
            system_instruction=self.SYSTEM_INSTRUCTION,
            response_schema=RAGResponse,
        )
        valid_ids = {item.chunk.chunk_id for item in contexts}
        cleaned_citations = sanitize_citations(parsed.citations, valid_ids)

        if not parsed.has_enough_context:
            cleaned_citations = []

        return RAGResponse(
            answer=parsed.answer,
            citations=cleaned_citations,
            has_enough_context=parsed.has_enough_context,
        )
