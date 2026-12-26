import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline, RetrievalMode


class EvalCase(BaseModel):
    id: str
    category: str
    question: str
    expected_chunk_ids: list[str] = Field(default_factory=list)
    answerable: bool = True


class CaseEvalResult(BaseModel):
    case_id: str
    category: str
    answerable: bool
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    citation_hit: bool | None = None
    refusal_correct: bool | None = None
    latency_ms: float
    retrieved_ids: list[str]
    cited_ids: list[str]
    has_enough_context: bool


class ModeBenchmarkSummary(BaseModel):
    mode: RetrievalMode
    top_k: int
    total_cases: int
    recall_at_k: float
    mrr: float
    citation_hit_rate: float
    refusal_accuracy: float
    avg_latency_ms: float
    details: list[CaseEvalResult]


def load_golden_dataset(path: Path) -> list[EvalCase]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def compute_recall_at_k(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Fraction of expected chunks present in the retrieved top-K list."""
    if not expected_ids:
        return 1.0
    retrieved_set = set(retrieved_ids)
    hits = sum(1 for cid in expected_ids if cid in retrieved_set)
    return hits / len(expected_ids)


def compute_reciprocal_rank(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """1 / rank of the first relevant chunk (0.0 if none found)."""
    expected_set = set(expected_ids)
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected_set:
            return 1.0 / rank
    return 0.0


def evaluate_mode(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    mode: RetrievalMode,
    top_k: int = 3,
    candidate_k: int = 10,
    retrieval_only: bool = False,
    delay_sec: float = 0.0,
) -> ModeBenchmarkSummary:
    """Evaluate a single retrieval/RAG mode over all golden cases."""
    details: list[CaseEvalResult] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    citation_hits: list[float] = []
    refusal_scores: list[float] = []
    latencies: list[float] = []

    for idx, case in enumerate(cases):
        if idx > 0 and delay_sec > 0.0:
            time.sleep(delay_sec)
        if retrieval_only:
            t0 = time.perf_counter()
            retrieved = pipeline.retrieve(
                case.question, mode=mode, top_k=top_k, candidate_k=candidate_k
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            retrieved_ids = [r.chunk.chunk_id for r in retrieved]
            cited_ids: list[str] = []
            has_enough_context = False
        else:
            run = pipeline.query(
                case.question, mode=mode, top_k=top_k, candidate_k=candidate_k
            )
            latency_ms = run.latency_ms
            retrieved_ids = [r.chunk.chunk_id for r in run.retrieved_chunks]
            cited_ids = run.response.citations
            has_enough_context = run.response.has_enough_context

        latencies.append(latency_ms)

        if case.answerable:
            recall = compute_recall_at_k(retrieved_ids, case.expected_chunk_ids)
            rr = compute_reciprocal_rank(retrieved_ids, case.expected_chunk_ids)
            recalls.append(recall)
            mrrs.append(rr)

            cit_hit: bool | None = None
            if not retrieval_only:
                cit_hit = has_enough_context and any(
                    cid in set(case.expected_chunk_ids) for cid in cited_ids
                )
                citation_hits.append(1.0 if cit_hit else 0.0)

            details.append(
                CaseEvalResult(
                    case_id=case.id,
                    category=case.category,
                    answerable=True,
                    recall_at_k=recall,
                    reciprocal_rank=rr,
                    citation_hit=cit_hit,
                    refusal_correct=None,
                    latency_ms=latency_ms,
                    retrieved_ids=retrieved_ids,
                    cited_ids=cited_ids,
                    has_enough_context=has_enough_context,
                )
            )
        else:
            refusal_ok: bool | None = None
            if not retrieval_only:
                refusal_ok = (not has_enough_context) and (len(cited_ids) == 0)
                refusal_scores.append(1.0 if refusal_ok else 0.0)

            details.append(
                CaseEvalResult(
                    case_id=case.id,
                    category=case.category,
                    answerable=False,
                    recall_at_k=None,
                    reciprocal_rank=None,
                    citation_hit=None,
                    refusal_correct=refusal_ok,
                    latency_ms=latency_ms,
                    retrieved_ids=retrieved_ids,
                    cited_ids=cited_ids,
                    has_enough_context=has_enough_context,
                )
            )

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return ModeBenchmarkSummary(
        mode=mode,
        top_k=top_k,
        total_cases=len(cases),
        recall_at_k=_mean(recalls),
        mrr=_mean(mrrs),
        citation_hit_rate=_mean(citation_hits),
        refusal_accuracy=_mean(refusal_scores),
        avg_latency_ms=round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        details=details,
    )


def format_benchmark_markdown(summaries: list[ModeBenchmarkSummary]) -> str:
    """Render a portfolio-ready Markdown benchmark table."""
    lines = [
        "# Hybrid RAG Benchmark Results",
        "",
        (
            f"Evaluated on {summaries[0].total_cases if summaries else 0} golden queries "
            f"(top_k={summaries[0].top_k if summaries else 0})."
        ),
        "",
        "| Mode | Recall@K | MRR | Citation Hit | Refusal Acc | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.mode}` | {s.recall_at_k:.1%} | {s.mrr:.3f} | "
            f"{s.citation_hit_rate:.1%} | {s.refusal_accuracy:.1%} | {s.avg_latency_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)
