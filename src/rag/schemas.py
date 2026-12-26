from pydantic import BaseModel, Field


class Document(BaseModel):
    """Raw document loaded from disk before chunking."""

    source: str = Field(..., description="File name or relative path of the source document.")
    content: str = Field(..., description="Full raw text content of the document.")


class Chunk(BaseModel):
    """A single indexed text segment with provenance metadata."""

    chunk_id: str = Field(..., description="Deterministic unique ID, e.g. 'fastapi_architecture.md::0'.")
    source: str = Field(..., description="Source document filename.")
    section: str = Field(default="General", description="Nearest Markdown heading for context.")
    text: str = Field(..., description="Actual chunk content.")
    word_count: int = Field(..., ge=0)


class SearchResult(BaseModel):
    """A retrieved chunk with its relevance score and retrieval source."""

    chunk: Chunk
    score: float
    retriever: str = Field(..., description="Origin retriever: 'vector', 'bm25', 'hybrid', or 'rerank'.")


class RAGResponse(BaseModel):
    """Structured output contract enforced on the LLM."""

    answer: str = Field(..., description="Concise answer grounded strictly in the provided context.")
    citations: list[str] = Field(
        default_factory=list,
        description="List of chunk_ids used to support the answer.",
    )
    has_enough_context: bool = Field(
        ...,
        description="False if the retrieved chunks do not contain enough information to answer.",
    )
