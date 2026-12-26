import argparse
import json
from pathlib import Path

from rag.chunker import MarkdownChunker, load_markdown_documents
from rag.config import get_settings
from rag.embeddings import GeminiEmbedder
from rag.eval import evaluate_mode, format_benchmark_markdown, load_golden_dataset
from rag.generator import GeminiGenerator
from rag.pipeline import RAGPipeline, RetrievalMode
from rag.reranker import GeminiReranker
from rag.retrievers import BM25Retriever, VectorRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG ablation benchmark.")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["vector", "bm25", "hybrid", "hybrid_rerank"],
        choices=["vector", "bm25", "hybrid", "hybrid_rerank"],
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval metrics (Recall@K, MRR) without calling the answer generator.",
    )
    parser.add_argument(
        "--delay-sec",
        type=float,
        default=0.0,
        help="Optional sleep between queries (e.g. 4.5 for Gemini Free Tier RPM limits).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/golden_dataset.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
    )
    args = parser.parse_args()

    settings = get_settings()
    docs = load_markdown_documents(settings.docs_dir)
    chunks = MarkdownChunker(
        settings.chunk_size_words, settings.chunk_overlap_words
    ).chunk_documents(docs)

    embedder = GeminiEmbedder(settings.gemini_api_key, settings.gemini_embedding_model)
    vector_retriever = VectorRetriever(embedder, persist_dir=settings.chroma_persist_dir)
    if vector_retriever.count() != len(chunks):
        vector_retriever.index(chunks)

    bm25_retriever = BM25Retriever(chunks)
    generator = GeminiGenerator(
        settings.gemini_api_key, settings.gemini_llm_model, settings.gemini_fallback_model
    )
    reranker = GeminiReranker(
        settings.gemini_api_key, settings.gemini_llm_model, settings.gemini_fallback_model
    )
    pipeline = RAGPipeline(vector_retriever, bm25_retriever, generator, reranker)

    cases = load_golden_dataset(args.dataset)
    summaries = []
    for mode in args.modes:
        typed_mode: RetrievalMode = mode
        print(f"Evaluating mode={typed_mode} (retrieval_only={args.retrieval_only})...")
        summary = evaluate_mode(
            pipeline=pipeline,
            cases=cases,
            mode=typed_mode,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            retrieval_only=args.retrieval_only,
            delay_sec=args.delay_sec,
        )
        summaries.append(summary)

    markdown_report = format_benchmark_markdown(summaries)
    print("\n" + markdown_report)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark_results.md").write_text(markdown_report, encoding="utf-8")
    (args.output_dir / "benchmark_results.json").write_text(
        json.dumps([s.model_dump() for s in summaries], indent=2),
        encoding="utf-8",
    )
    print(f"Saved reports to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
