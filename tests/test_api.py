from fastapi.testclient import TestClient

from rag.api import create_app
from tests.test_pipeline import _build_pipeline


def test_health_endpoint() -> None:
    app = create_app(pipeline=_build_pipeline(with_reranker=True))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["indexed_chunks"] >= 10


def test_query_endpoint_returns_structured_response() -> None:
    app = create_app(pipeline=_build_pipeline(with_reranker=True))
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "question": "What causes ERR_DB_POOL_EXHAUSTED?",
                "mode": "hybrid_rerank",
                "top_k": 3,
                "candidate_k": 8,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "hybrid_rerank"
        assert body["response"]["has_enough_context"] is True
        assert len(body["retrieved_chunks"]) == 3


def test_query_endpoint_rejects_blank_question() -> None:
    app = create_app(pipeline=_build_pipeline(with_reranker=True))
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "   ", "mode": "hybrid"})
        assert resp.status_code == 422
