from typing import Protocol

from google import genai
from google.genai import types


class Embedder(Protocol):
    """Protocol so VectorRetriever can use Gemini or a deterministic mock in tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


class GeminiEmbedder:
    """Wrapper around Google GenAI embedding API with separate document/query task types."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 32,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embedding API returned no embeddings for documents.")
            vectors.extend([list(item.values) for item in response.embeddings])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        response = self.client.models.embed_content(
            model=self.model,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        if not response.embeddings:
            raise RuntimeError("Gemini embedding API returned no embedding for query.")
        return list(response.embeddings[0].values)
