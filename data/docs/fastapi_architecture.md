# FastAPI Service Architecture & Configuration

## Worker Process Model
Our backend API runs on FastAPI served by Uvicorn workers behind Gunicorn in production.
The default production configuration sets `UVICORN_WORKERS=4` on 2-vCPU containers, with `--timeout-keep-alive 30` and `--limit-concurrency 200`.
Do not use `async def` endpoints for CPU-bound tasks or blocking database drivers; use standard `def` routes so FastAPI offloads them to its threadpool, or move heavy work to a background queue.

## Dependency Injection & Request Lifecycle
Database sessions are injected per request using `Depends(get_db_session)` with a `yield` generator.
Every request receives a unique `X-Request-ID` header via `RequestContextMiddleware`. If a client does not send one, the middleware generates a UUIDv4 and binds it to structured JSON logs.

## Rate Limiting & Timeouts
External HTTP calls must use a shared `httpx.AsyncClient` initialized during the FastAPI `lifespan` context manager.
The mandatory timeout policy is:
- `connect`: 3.0 seconds
- `read`: 10.0 seconds
- `write`: 5.0 seconds
- `pool`: 5.0 seconds

Public endpoints are rate-limited to 60 requests per minute per API key using a Redis sliding window (`RATE_LIMIT_WINDOW_SEC=60`). Exceeding the limit returns HTTP `429 Too Many Requests` with a `Retry-After` header.
