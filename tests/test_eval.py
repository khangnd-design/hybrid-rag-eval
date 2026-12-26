from pathlib import Path

from rag.eval import (
    EvalCase,
    compute_recall_at_k,
    compute_reciprocal_rank,
    evaluate_mode,
    format_benchmark_markdown,
    load_golden_dataset,
)
from tests.test_pipeline import _build_pipeline


def test_recall_and_mrr_metrics() -> None:
    assert compute_recall_at_k(["a", "b", "c"], ["b"]) == 1.0
    assert compute_recall_at_k(["a", "b", "c"], ["b", "d"]) == 0.5
    assert compute_recall_at_k(["a", "b", "c"], ["z"]) == 0.0

    assert compute_reciprocal_rank(["a", "b", "c"], ["a"]) == 1.0
    assert compute_reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5
    assert compute_reciprocal_rank(["a", "b", "c"], ["z"]) == 0.0


def test_load_golden_dataset() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_dataset.json"
    cases = load_golden_dataset(path)
    assert len(cases) == 16
    assert sum(1 for c in cases if c.answerable) == 12
    assert sum(1 for c in cases if not c.answerable) == 4


def test_evaluate_mode_offline_and_markdown_output() -> None:
    pipeline = _build_pipeline(with_reranker=True)
    cases = [
        EvalCase(
            id="t1",
            category="exact_lookup",
            question="What causes ERR_DB_POOL_EXHAUSTED?",
            expected_chunk_ids=["observability_errors.md::1"],
            answerable=True,
        ),
        EvalCase(
            id="t2",
            category="unanswerable",
            question="What is the Kafka partition count?",
            expected_chunk_ids=[],
            answerable=False,
        ),
    ]
    summary = evaluate_mode(pipeline, cases, mode="hybrid", top_k=3, retrieval_only=True)
    assert summary.mode == "hybrid"
    assert summary.recall_at_k == 1.0
    md = format_benchmark_markdown([summary])
    assert "| `hybrid` |" in md
