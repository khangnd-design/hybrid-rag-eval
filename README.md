# Hybrid RAG & Evaluation Pipeline

> **Production-oriented Hybrid RAG and ablation benchmark suite** — combines ChromaDB semantic search, technical-aware BM25 lexical search, Reciprocal Rank Fusion (RRF), Gemini listwise reranking, and strict Pydantic citation grounding in a testable Python package.

## Why This Exists

Naive vector-only RAG struggles with exact technical identifiers (such as error codes `ERR_DB_POOL_EXHAUSTED` or PostgreSQL `40P01`), while lexical search alone misses paraphrased queries. This project implements a modular retrieval and generation pipeline with an offline/online evaluation harness so every retrieval strategy (`vector`, `bm25`, `hybrid`, `hybrid_rerank`) can be measured quantitatively before shipping.

## Architecture

```text
Markdown Docs ─▶ Structure-Aware Chunker (heading-first + word overlap)
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
   ChromaDB (Cosine)         Okapi BM25
 (gemini-embedding-001)   (technical tokenizer)
          └───────────┬───────────┘
                      ▼
        Reciprocal Rank Fusion (RRF, k=60)
                      │
                      ▼
       Gemini Listwise Reranker (JSON Schema)
                      │
                      ▼
     Gemini Grounded Generator (Pydantic RAGResponse)
     + Post-generation Citation Sanitizer & Refusal Gate
```

## Key Features

- **Structure-Aware Markdown Chunking (`src/rag/chunker.py`):** Splits by Markdown headings (`#`–`###`) first, applies configurable word-window overlap, and prepends `[Section Title]` to keep each chunk self-contained.
- **Hybrid Retrieval + RRF (`src/rag/retrievers.py`):** Runs ChromaDB cosine search (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types) alongside a custom technical tokenizer (`[a-z0-9_]+`) for BM25, fused via Reciprocal Rank Fusion.
- **Listwise Reranking & Grounded Generation (`src/rag/reranker.py`, `src/rag/generator.py`):** Uses Gemini Structured Outputs (`response_schema`) to score candidates in a single call, enforce `RAGResponse` (`answer`, `citations`, `has_enough_context`), sanitize hallucinated `chunk_id`s, and automatically retry/fallback across models on `429`/`503` errors (`src/rag/llm_utils.py`).
- **Evaluation & Ablation Harness (`src/rag/eval.py`, `scripts/run_benchmark.py`):** Evaluates retrieval and end-to-end RAG over a 16-query golden dataset (`data/eval/golden_dataset.json`: 12 answerable + 4 unanswerable refusal cases), reporting `Recall@K`, `MRR`, `Citation Hit`, `Refusal Accuracy`, and `Avg Latency (ms)`.
- **REST API, UI & Containerization:** Includes a FastAPI service (`src/rag/api.py`), Streamlit workbench (`app.py`), `Dockerfile`, and 19 offline unit tests (`pytest`) using protocol-based mocks.

## Verified Retrieval Benchmark

Measured via `uv run python scripts/run_benchmark.py --modes vector bm25 hybrid --retrieval-only --top-k 3 --candidate-k 8` on the 16-query golden dataset (`data/eval/golden_dataset.json`, `top_k=3`):

| Mode | Recall@3 | MRR | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `vector` (`gemini-embedding-001` + ChromaDB) | 100.0% | 1.000 | 396.4 |
| `bm25` (Okapi BM25 + technical tokenizer) | 100.0% | 0.875 | 0.4 |
| `hybrid` (Vector + BM25 via RRF `k=60`) | 100.0% | 1.000 | 377.7 |

To run the full end-to-end benchmark (including `hybrid_rerank`, citation hit rate, and refusal accuracy) while respecting Gemini Free Tier RPM limits, pass `--delay-sec`:

```bash
uv run python scripts/run_benchmark.py --top-k 3 --candidate-k 8 --delay-sec 4.5
```

## Tech Stack

- **Language & Tooling:** Python 3.11+, `uv`, `pytest`, `ruff`
- **LLM & Embeddings:** `google-genai` (`gemini-2.5-flash`, `gemini-3.5-flash-lite` fallback, `gemini-embedding-001`)
- **Retrieval:** `chromadb`, `rank-bm25`
- **Schemas & Serving:** `pydantic`, `pydantic-settings`, `fastapi`, `uvicorn`, `streamlit`, Docker

## Quick Start

### Prerequisites

- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Google Gemini API key

### Installation

```bash
git clone https://github.com/khangnd-design/hybrid-rag-eval.git
cd hybrid-rag-eval
uv sync --extra dev
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
```

### Run Tests & Linter (Offline — No API Key Required)

```bash
uv run ruff check src tests scripts app.py
uv run pytest -v
```

## Usage

### 1. FastAPI Service

```bash
uv run uvicorn rag.api:app --reload --port 8000
```

Query the API:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What causes ERR_DB_POOL_EXHAUSTED?", "mode": "hybrid_rerank", "top_k": 3}'
```

Endpoints:
- `GET /health` — returns service status and indexed chunk count.
- `POST /query` — executes `vector`, `bm25`, `hybrid`, or `hybrid_rerank` and returns `RAGRunResult`.

### 2. Streamlit Workbench

```bash
uv run streamlit run app.py
```

### 3. Docker

```bash
docker build -t hybrid-rag-eval .
docker run --rm -p 8000:8000 --env-file .env hybrid-rag-eval
```

## Configuration

| Variable | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key (loaded from `.env`) |
| `GEMINI_LLM_MODEL` | No | `gemini-2.5-flash` | Primary Gemini model for reranking & grounded generation |
| `GEMINI_FALLBACK_MODEL` | No | `gemini-3.5-flash-lite` | Fallback model used on retryable `429`/`503` errors |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Embedding model for ChromaDB indexing and queries |
| `CHROMA_PERSIST_DIR` | No | `./data/chroma_db` | Local persistence directory for ChromaDB |
| `DOCS_DIR` | No | `./data/docs` | Directory containing Markdown documents to index |

## Project Structure

```text
hybrid-rag-eval/
├── app.py                        # Streamlit interactive workbench
├── Dockerfile                    # Container image for FastAPI service
├── pyproject.toml                # Project dependencies and pytest config
├── .env.example                  # Environment variable template
├── data/
│   ├── docs/                     # Sample English technical documentation (.md)
│   └── eval/golden_dataset.json  # 16-query golden benchmark dataset
├── scripts/
│   └── run_benchmark.py          # CLI ablation benchmark runner
├── src/rag/
│   ├── api.py                    # FastAPI app (/health, /query)
│   ├── chunker.py                # Heading-aware Markdown chunker
│   ├── config.py                 # Pydantic Settings loader
│   ├── embeddings.py             # GeminiEmbedder + Embedder protocol
│   ├── eval.py                   # Recall@K, MRR, Citation & Refusal metrics
│   ├── generator.py              # Grounded generator + citation sanitizer
│   ├── llm_utils.py              # Structured output retry & model fallback
│   ├── pipeline.py               # Configurable 4-mode RAGPipeline
│   ├── reranker.py               # Gemini listwise LLM reranker
│   ├── retrievers.py             # ChromaDB Vector, BM25, and RRF Hybrid
│   └── schemas.py                # Pydantic data contracts
└── tests/                        # 19 offline unit tests (chunker, retrievers, pipeline, eval, API)
```
