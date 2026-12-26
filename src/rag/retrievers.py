import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

from rag.embeddings import Embedder
from rag.schemas import Chunk, SearchResult

# Keep underscores and digits intact so technical identifiers like ERR_DB_POOL_EXHAUSTED
# or PostgreSQL code 40P01 remain exact tokens for BM25.
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize_technical_text(text: str) -> list[str]:
    """Lowercase tokenizer tailored for technical docs, config keys, and error codes."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """Lexical keyword retriever using Okapi BM25."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tokenized_corpus = [tokenize_technical_text(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        if not self._bm25 or not query.strip() or top_k <= 0:
            return []

        tokens = tokenize_technical_text(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)

        results: list[SearchResult] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            results.append(
                SearchResult(chunk=self.chunks[idx], score=score, retriever="bm25")
            )
        return results


class VectorRetriever:
    """Semantic retriever backed by ChromaDB and a pluggable Embedder."""

    def __init__(
        self,
        embedder: Embedder,
        persist_dir: Path | None = None,
        collection_name: str = "tech_docs",
    ) -> None:
        self.embedder = embedder
        if persist_dir is not None:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        else:
            self._client = chromadb.EphemeralClient()

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {"source": c.source, "section": c.section, "word_count": c.word_count}
                for c in chunks
            ],
        )

    def count(self) -> int:
        return self._collection.count()

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        if not query.strip() or top_k <= 0 or self.count() == 0:
            return []

        query_vector = self.embedder.embed_query(query)
        n_results = min(top_k, self.count())
        raw = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metadatas = raw["metadatas"][0]
        distances = raw["distances"][0]

        results: list[SearchResult] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metadatas, distances, strict=True):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            similarity = 1.0 - float(dist)
            chunk = Chunk(
                chunk_id=chunk_id,
                source=str(meta["source"]),
                section=str(meta["section"]),
                text=text,
                word_count=int(meta["word_count"]),
            )
            results.append(SearchResult(chunk=chunk, score=similarity, retriever="vector"))
        return results


def reciprocal_rank_fusion(
    ranked_lists: list[list[SearchResult]],
    k: int = 60,
    top_k: int = 10,
) -> list[SearchResult]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Score formula: sum(1 / (k + rank)) where rank is 1-indexed.
    """
    if top_k <= 0:
        return []

    rrf_scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            chunk_map[cid] = item.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    return [
        SearchResult(chunk=chunk_map[cid], score=rrf_scores[cid], retriever="hybrid")
        for cid in sorted_ids[:top_k]
    ]


class HybridRetriever:
    """Combines VectorRetriever and BM25Retriever using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 10, candidate_k: int = 20) -> list[SearchResult]:
        if not query.strip() or top_k <= 0:
            return []
        fetch_k = max(top_k, candidate_k)
        vector_results = self.vector_retriever.search(query, top_k=fetch_k)
        bm25_results = self.bm25_retriever.search(query, top_k=fetch_k)
        return reciprocal_rank_fusion(
            [vector_results, bm25_results],
            k=self.rrf_k,
            top_k=top_k,
        )
