from pathlib import Path

import streamlit as st

from rag.api import build_default_pipeline
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Hybrid RAG & Eval", layout="wide")
st.title("Hybrid RAG & Evaluation Workbench")
st.caption("Vector Search + BM25 + Reciprocal Rank Fusion + Gemini Listwise Reranking")


@st.cache_resource
def load_pipeline() -> RAGPipeline:
    return build_default_pipeline()


tab_query, tab_benchmark = st.tabs(["Ask Documentation", "Benchmark Report"])

with tab_query:
    with st.sidebar:
        st.header("Retrieval Settings")
        mode = st.selectbox(
            "Retrieval Mode",
            options=["hybrid_rerank", "hybrid", "vector", "bm25"],
            index=0,
        )
        top_k = st.slider("Top-K Contexts", min_value=1, max_value=8, value=3)
        candidate_k = st.slider("Candidate Pool Size", min_value=4, max_value=14, value=8)

    question = st.text_input(
        "Ask a technical question about the indexed docs:",
        placeholder="e.g. What causes ERR_DB_POOL_EXHAUSTED and what HTTP status does it return?",
    )

    if st.button("Search & Answer", type="primary") and question.strip():
        try:
            pipeline = load_pipeline()
            with st.spinner(f"Running {mode} pipeline..."):
                result = pipeline.query(
                    question=question,
                    mode=mode,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )

            col_status, col_latency, col_cites = st.columns(3)
            col_status.metric(
                "Grounded Context",
                "Sufficient" if result.response.has_enough_context else "Insufficient",
            )
            col_latency.metric("Latency", f"{result.latency_ms:.1f} ms")
            col_cites.metric("Citations", len(result.response.citations))

            st.subheader("Answer")
            st.write(result.response.answer)

            if result.response.citations:
                st.subheader("Verified Citations")
                st.write(", ".join(f"`{cid}`" for cid in result.response.citations))

            st.subheader("Retrieved Chunks")
            for idx, item in enumerate(result.retrieved_chunks, start=1):
                label = (
                    f"#{idx} | {item.chunk.chunk_id} | {item.chunk.section} "
                    f"| score={item.score:.4f} ({item.retriever})"
                )
                with st.expander(label):
                    st.markdown(item.chunk.text)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Query failed: {exc}")

with tab_benchmark:
    report_path = Path("reports/benchmark_results.md")
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
    else:
        st.info(
            "No benchmark report found yet. Run `uv run python scripts/run_benchmark.py` to generate one."
        )
